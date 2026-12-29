//! RNN-T decoder and joint head graphs.
//!
//! - Decoder (`RNNTDecoder`): `x, hi, ci -> dec, ho, co`. The embedding is
//!   `model.heads.<head>.decoder.embed.weight` (`blank` is the last class and
//!   its embedding row is zero); the single-layer LSTM is evaluated directly
//!   with MatMul/Sigmoid/Tanh using PyTorch gate order `i, f, g, o`, so no ONNX
//!   LSTM gate reordering is needed.
//! - Joint (`RNNTJoint`): `enc, dec -> joint` with `enc` `[B, enc_hidden, T]`,
//!   `dec` `[B, pred_hidden, 1]`; output `[B, T, 1, classes]` with log-softmax
//!   over classes.

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::config::{ModelSpec, RnntHeadConfig};
use crate::onnx::{Dim, ElemType, GraphBuilder, int_attr, ints_attr};
use crate::weights::{Weights, transpose_2d};

fn head_config<'a>(spec: &'a ModelSpec, head: &str) -> Result<(&'a RnntHeadConfig, &'static str)> {
    match head {
        "e2e" => Ok((
            spec.heads
                .e2e
                .as_ref()
                .context("snapshot has no e2e RNN-T head")?,
            "e2e",
        )),
        "raw" => Ok((
            spec.heads
                .raw
                .as_ref()
                .context("snapshot has no raw RNN-T head")?,
            "raw",
        )),
        other => bail!("unknown head {other:?} (expected e2e or raw)"),
    }
}

fn add_matrix_t(
    g: &mut GraphBuilder,
    weights: &Weights,
    key: &str,
    init_name: &str,
) -> Result<&'static str> {
    let tensor = weights.get(key)?;
    if tensor.shape.len() != 2 {
        bail!("{key}: expected a 2-D weight, got {:?}", tensor.shape);
    }
    let (out, inn) = (tensor.shape[0], tensor.shape[1]);
    let transposed = transpose_2d(&tensor.data, out, inn);
    Ok(g.add_f32_initializer(init_name, &[inn as i64, out as i64], &transposed))
}

fn add_vector(
    g: &mut GraphBuilder,
    weights: &Weights,
    key: &str,
    init_name: &str,
) -> Result<&'static str> {
    let tensor = weights.get(key)?;
    Ok(g.add_f32_initializer(
        init_name,
        &tensor.shape.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        &tensor.data,
    ))
}

pub fn build_decoder(
    spec: &ModelSpec,
    head: &str,
    weights: &Weights,
    onnx_path: &Path,
) -> Result<()> {
    let (config, head_tag) = head_config(spec, head)?;
    if config.pred_rnn_layers != 1 {
        bail!(
            "only single-layer RNN-T decoders are supported (pred_rnn_layers = {})",
            config.pred_rnn_layers
        );
    }
    let classes = config.num_classes;
    let hidden = config.pred_hidden;
    let prefix = format!("heads.{head_tag}.decoder");

    let embed = weights.get(&format!("{prefix}.embed.weight"))?;
    embed.expect_shape(&format!("{prefix}.embed.weight"), &[classes, hidden])?;
    let w_ih = weights.get(&format!("{prefix}.lstm.weight_ih_l0"))?;
    w_ih.expect_shape(
        &format!("{prefix}.lstm.weight_ih_l0"),
        &[4 * hidden, hidden],
    )?;
    let w_hh = weights.get(&format!("{prefix}.lstm.weight_hh_l0"))?;
    w_hh.expect_shape(
        &format!("{prefix}.lstm.weight_hh_l0"),
        &[4 * hidden, hidden],
    )?;
    let b_ih = weights.get(&format!("{prefix}.lstm.bias_ih_l0"))?;
    let b_hh = weights.get(&format!("{prefix}.lstm.bias_hh_l0"))?;
    b_ih.expect_shape(&format!("{prefix}.lstm.bias_ih_l0"), &[4 * hidden])?;
    b_hh.expect_shape(&format!("{prefix}.lstm.bias_hh_l0"), &[4 * hidden])?;
    let bias = b_ih
        .data
        .iter()
        .zip(&b_hh.data)
        .map(|(a, b)| a + b)
        .collect::<Vec<f32>>();

    let mut g = GraphBuilder::new("rnnt_decoder");
    let batch = Dim::Dynamic("batch_size");
    let x = g.add_input("x", ElemType::I64, &[batch, Dim::Fixed(1)]);
    let hi = g.add_input(
        "hi",
        ElemType::F32,
        &[Dim::Fixed(1), batch, Dim::Fixed(hidden as i64)],
    );
    let ci = g.add_input(
        "ci",
        ElemType::F32,
        &[Dim::Fixed(1), batch, Dim::Fixed(hidden as i64)],
    );
    g.add_output(
        "dec",
        ElemType::F32,
        &[batch, Dim::Fixed(1), Dim::Fixed(hidden as i64)],
    );
    g.add_output(
        "ho",
        ElemType::F32,
        &[Dim::Fixed(1), batch, Dim::Fixed(hidden as i64)],
    );
    g.add_output(
        "co",
        ElemType::F32,
        &[Dim::Fixed(1), batch, Dim::Fixed(hidden as i64)],
    );

    let embed_i = g.add_f32_initializer(
        &format!("{prefix}.embed.weight"),
        &[classes as i64, hidden as i64],
        &embed.data,
    );
    let w_ih_t = add_matrix_t(
        &mut g,
        weights,
        &format!("{prefix}.lstm.weight_ih_l0"),
        &format!("{prefix}.lstm.weight_ih_l0.t"),
    )?;
    let w_hh_t = add_matrix_t(
        &mut g,
        weights,
        &format!("{prefix}.lstm.weight_hh_l0"),
        &format!("{prefix}.lstm.weight_hh_l0.t"),
    )?;
    let bias_i = g.add_f32_initializer(&format!("{prefix}.lstm.bias"), &[4 * hidden as i64], &bias);

    let emb = g.op("Gather", &[embed_i, x], vec![int_attr("axis", 0)]);
    let gates_x = g.matmul(&emb, w_ih_t);
    let gates_x = g.add(&gates_x, bias_i);
    let hi_t = g.transpose(hi, &[1, 0, 2]);
    let gates_h = g.matmul(&hi_t, w_hh_t);
    let gates = g.add(&gates_x, &gates_h);

    let h = hidden as i64;
    let i_slice = g.slice_static(&gates, &[2], &[0], &[h]);
    let f_slice = g.slice_static(&gates, &[2], &[h], &[2 * h]);
    let g_slice = g.slice_static(&gates, &[2], &[2 * h], &[3 * h]);
    let o_slice = g.slice_static(&gates, &[2], &[3 * h], &[4 * h]);
    let i_gate = g.sigmoid(&i_slice);
    let f_gate = g.sigmoid(&f_slice);
    let g_gate = g.op("Tanh", &[g_slice], vec![]);
    let o_gate = g.sigmoid(&o_slice);

    let ci_t = g.transpose(ci, &[1, 0, 2]);
    let f_ci = g.mul(&f_gate, &ci_t);
    let i_g = g.mul(&i_gate, &g_gate);
    let c_new = g.add(&f_ci, &i_g);
    let c_tanh = g.op("Tanh", &[c_new], vec![]);
    g.op_to("Mul", &[&o_gate, &c_tanh], "dec", vec![]);
    g.op_to(
        "Transpose",
        &["dec"],
        "ho",
        vec![ints_attr("perm", vec![1, 0, 2])],
    );
    g.op_to(
        "Transpose",
        &[&c_new],
        "co",
        vec![ints_attr("perm", vec![1, 0, 2])],
    );
    g.write(onnx_path, None, 17, 8)
        .with_context(|| format!("cannot write decoder graph {}", onnx_path.display()))
}

pub fn build_joint(
    spec: &ModelSpec,
    head: &str,
    weights: &Weights,
    onnx_path: &Path,
) -> Result<()> {
    let (config, head_tag) = head_config(spec, head)?;
    let prefix = format!("heads.{head_tag}.joint");
    let enc_hidden = config.enc_hidden;
    let pred_hidden = config.pred_hidden;
    let joint_hidden = config.joint_hidden;
    let classes = config.num_classes;

    let enc_w = weights.get(&format!("{prefix}.enc.weight"))?;
    enc_w.expect_shape(&format!("{prefix}.enc.weight"), &[joint_hidden, enc_hidden])?;
    let enc_b = weights.get(&format!("{prefix}.enc.bias"))?;
    enc_b.expect_shape(&format!("{prefix}.enc.bias"), &[joint_hidden])?;
    let pred_w = weights.get(&format!("{prefix}.pred.weight"))?;
    pred_w.expect_shape(
        &format!("{prefix}.pred.weight"),
        &[joint_hidden, pred_hidden],
    )?;
    let pred_b = weights.get(&format!("{prefix}.pred.bias"))?;
    pred_b.expect_shape(&format!("{prefix}.pred.bias"), &[joint_hidden])?;
    let out_w = weights.get(&format!("{prefix}.joint_net.1.weight"))?;
    out_w.expect_shape(
        &format!("{prefix}.joint_net.1.weight"),
        &[classes, joint_hidden],
    )?;
    let out_b = weights.get(&format!("{prefix}.joint_net.1.bias"))?;
    out_b.expect_shape(&format!("{prefix}.joint_net.1.bias"), &[classes])?;

    let mut g = GraphBuilder::new("rnnt_joint");
    let batch = Dim::Dynamic("batch_size");
    let frames = Dim::Dynamic("frames");
    let enc = g.add_input(
        "enc",
        ElemType::F32,
        &[batch, Dim::Fixed(enc_hidden as i64), frames],
    );
    let dec = g.add_input(
        "dec",
        ElemType::F32,
        &[batch, Dim::Fixed(pred_hidden as i64), Dim::Fixed(1)],
    );
    g.add_output(
        "joint",
        ElemType::F32,
        &[batch, frames, Dim::Fixed(1), Dim::Fixed(classes as i64)],
    );

    let enc_w_t = add_matrix_t(
        &mut g,
        weights,
        &format!("{prefix}.enc.weight"),
        &format!("{prefix}.enc.weight_t"),
    )?;
    let pred_w_t = add_matrix_t(
        &mut g,
        weights,
        &format!("{prefix}.pred.weight"),
        &format!("{prefix}.pred.weight_t"),
    )?;
    let out_w_t = add_matrix_t(
        &mut g,
        weights,
        &format!("{prefix}.joint_net.1.weight"),
        &format!("{prefix}.joint_net.1.weight_t"),
    )?;
    let enc_b_i = add_vector(
        &mut g,
        weights,
        &format!("{prefix}.enc.bias"),
        &format!("{prefix}.enc.bias"),
    )?;
    let pred_b_i = add_vector(
        &mut g,
        weights,
        &format!("{prefix}.pred.bias"),
        &format!("{prefix}.pred.bias"),
    )?;
    let out_b_i = add_vector(
        &mut g,
        weights,
        &format!("{prefix}.joint_net.1.bias"),
        &format!("{prefix}.joint_net.1.bias"),
    )?;

    let enc_t = g.transpose(enc, &[0, 2, 1]);
    let enc_proj = g.linear(&enc_t, enc_w_t, Some(enc_b_i)); // [B, T, joint]
    let dec_t = g.transpose(dec, &[0, 2, 1]);
    let pred_proj = g.linear(&dec_t, pred_w_t, Some(pred_b_i)); // [B, 1, joint]
    let enc4 = g.unsqueeze(&enc_proj, &[2]); // [B, T, 1, joint]
    let pred4 = g.unsqueeze(&pred_proj, &[1]); // [B, 1, 1, joint]
    let summed = g.add(&enc4, &pred4);
    let relu = g.op("Relu", &[summed], vec![]);
    let logits = g.linear(&relu, out_w_t, Some(out_b_i));
    g.op_to(
        "LogSoftmax",
        &[&logits],
        "joint",
        vec![int_attr("axis", -1)],
    );

    g.write(onnx_path, None, 17, 8)
        .with_context(|| format!("cannot write joint graph {}", onnx_path.display()))
}
