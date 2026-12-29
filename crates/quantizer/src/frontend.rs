//! Streaming frontend graph (`ZapformerFrontend` with causal caches).
//!
//! Mirrors the official `forward_frontend_for_export` / `ZapformerFrontend`
//! streaming path: channels-first log-mel frames `[1, 64, T]` are transposed to
//! channels-last, masked by `feature_lengths`, passed through the causal
//! conv1/conv2/conv3 stack and ConvNeXt block with four rolling history
//! caches, flattened and projected to the encoder input dimension.
//!
//! Graph interface (matching the official `*_stream_frontend.onnx`):
//! ```text
//! inputs : features f32 [1, 64, T], feature_lengths i64 [1], front_0..3
//! outputs: pre_encoded f32 [1, T/4, dim], encoded_lengths i64 [1],
//!          next_front_0..3
//! ```

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::config::ModelSpec;
use crate::onnx::{Dim, ElemType, GraphBuilder, int_attr, ints_attr};
use crate::weights::{Weights, transpose_2d};

pub const FRONTEND_STATE_COUNT: usize = 4;

#[derive(Debug, Clone)]
pub struct FrontendInfo {
    pub state_shapes: Vec<Vec<usize>>,
    pub feature_dim: usize,
}

fn conv_attrs(
    kernel: (i64, i64),
    strides: (i64, i64),
    pads: (i64, i64, i64, i64),
    group: i64,
) -> Vec<onnx_rs::ast::Attribute<'static>> {
    vec![
        ints_attr("kernel_shape", vec![kernel.0, kernel.1]),
        ints_attr("strides", vec![strides.0, strides.1]),
        ints_attr("pads", vec![pads.0, pads.1, pads.2, pads.3]),
        int_attr("group", group),
    ]
}

/// Derive the four frontend cache shapes from the config.
pub fn state_shapes(spec: &ModelSpec) -> Result<Vec<Vec<usize>>> {
    let feat_in = spec.encoder.in_channels;
    let [c1, c2, c3] = spec.encoder.frontend_channels[..] else {
        bail!("frontend_channels must have exactly 3 entries");
    };
    if feat_in < 5 {
        bail!("frontend input channels {feat_in} too small");
    }
    let freq2 = (feat_in - 3) / 2 + 1;
    let freq3 = (freq2 - 3) / 2 + 1;
    Ok(vec![
        vec![1, 1, 2, feat_in],
        vec![1, c1, 1, feat_in],
        vec![1, c2, 1, freq2],
        vec![1, c3, 2, freq3],
    ])
}

pub fn feature_dim(spec: &ModelSpec) -> Result<usize> {
    let feat_in = spec.encoder.in_channels;
    let c3 = *spec
        .encoder
        .frontend_channels
        .last()
        .context("frontend_channels is empty")?;
    let freq3 = (((feat_in - 1) / 2) - 1) / 2;
    Ok(c3 * freq3)
}

/// Append a fresh 1-D i64 constant with a single value.
fn i64_1(g: &mut GraphBuilder, value: i64) -> &'static str {
    g.i64_vec(&[1], &[value])
}

/// Append a fresh scalar i64 constant.
fn i64_0(g: &mut GraphBuilder, value: i64) -> &'static str {
    g.i64_const(value)
}

/// `Less(Range(0, limit, 1), length)` -> bool `[limit]`, where `length` is an
/// i64 tensor broadcastable to a scalar/vector (e.g. shape `[1]`).
fn valid_range(g: &mut GraphBuilder, limit: &str, length: &str) -> &'static str {
    let start = i64_0(g, 0);
    let delta = i64_0(g, 1);
    let range = g.op("Range", &[start, limit, delta], vec![]);
    g.op("Less", &[range, length], vec![])
}

pub fn build_frontend(
    spec: &ModelSpec,
    weights: &Weights,
    onnx_path: &Path,
) -> Result<FrontendInfo> {
    let feat_in = spec.encoder.in_channels;
    let [c1, c2, c3] = spec.encoder.frontend_channels[..] else {
        bail!("frontend_channels must have exactly 3 entries");
    };
    let states = state_shapes(spec)?;
    let out_in = feature_dim(spec)?;
    let dim = spec.encoder.encoder_dim[0];
    let activation = spec.encoder.activation.clone();

    let mut g = GraphBuilder::new("stream_frontend");

    let features = g.add_input(
        "features",
        ElemType::F32,
        &[
            Dim::Fixed(1),
            Dim::Fixed(feat_in as i64),
            Dim::Dynamic("mel_frames"),
        ],
    );
    let feature_lengths = g.add_input("feature_lengths", ElemType::I64, &[Dim::Fixed(1)]);
    let mut front_inputs = Vec::with_capacity(FRONTEND_STATE_COUNT);
    for (index, shape) in states.iter().enumerate() {
        let dims = shape
            .iter()
            .map(|&value| Dim::Fixed(value as i64))
            .collect::<Vec<_>>();
        front_inputs.push(g.add_input(&format!("front_{index}"), ElemType::F32, &dims));
    }

    let pre_encoded = g.add_output(
        "pre_encoded",
        ElemType::F32,
        &[
            Dim::Fixed(1),
            Dim::Dynamic("frames"),
            Dim::Fixed(dim as i64),
        ],
    );
    let encoded_lengths = g.add_output("encoded_lengths", ElemType::I64, &[Dim::Fixed(1)]);
    let mut next_front_outputs = Vec::with_capacity(FRONTEND_STATE_COUNT);
    for (index, shape) in states.iter().enumerate() {
        let dims = shape
            .iter()
            .map(|&value| Dim::Fixed(value as i64))
            .collect::<Vec<_>>();
        next_front_outputs.push(g.add_output(&format!("next_front_{index}"), ElemType::F32, &dims));
    }

    // Channels-last log-mel frames `[1, T, feat_in]` masked by feature_lengths.
    let x_t = g.transpose(features, &[0, 2, 1]);
    let frame_count = g.dim_of(features, 2);
    let valid = valid_range(&mut g, frame_count, feature_lengths);
    let valid_f32 = g.op("Cast", &[valid], vec![int_attr("to", 1)]);
    let mask_x = g.reshape(&valid_f32, &[1, -1, 1]);
    let x_masked = g.mul(x_t, mask_x);
    let x4 = g.unsqueeze(x_masked, &[1]); // [1, 1, T, feat_in]

    // Helper: tail gather along time (axis 2) of `width` frames starting at
    // `length` (indices `length .. length + width`).
    fn tail(
        g: &mut GraphBuilder,
        joined: &str,
        length: &str,
        width: usize,
    ) -> Result<&'static str> {
        if width == 1 {
            return Ok(g.op("Gather", &[joined, length], vec![int_attr("axis", 2)]));
        }
        if width != 2 {
            bail!("frontend tail only supports width 1 or 2, got {width}");
        }
        let one = g.i64_vec(&[1], &[1]);
        let next = g.add(length, one);
        let first = g.op("Gather", &[joined, length], vec![int_attr("axis", 2)]);
        let second = g.op("Gather", &[joined, &next], vec![int_attr("axis", 2)]);
        Ok(g.concat(&[first, second], 2))
    }

    // --- conv1: 1 -> c1, kernel 3, stride 1, freq pad 1, causal time via front_0
    let conv1_w = weights.get("encoder.encoder_embed.conv1.weight")?;
    let conv1_b = weights.get("encoder.encoder_embed.conv1.bias")?;
    let conv1_w = g.add_f32_initializer(
        "encoder_embed.conv1.weight",
        &conv1_w.shape.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        &conv1_w.data,
    );
    let conv1_b = g.add_f32_initializer("encoder_embed.conv1.bias", &[c1 as i64], &conv1_b.data);
    let joined0 = g.concat(&[front_inputs[0], x4], 2);
    let next_front0 = tail(&mut g, joined0, feature_lengths, 2)?;
    let conv1 = g.op(
        "Conv",
        &[joined0, conv1_w, conv1_b],
        conv_attrs((3, 3), (1, 1), (0, 1, 0, 1), 1),
    );
    let x1 = g.zap_activation(conv1, &activation, false);
    let time1 = g.dim_of(&x1, 2);
    let valid1 = valid_range(&mut g, time1, feature_lengths);
    let valid1_f32 = g.op("Cast", &[valid1], vec![int_attr("to", 1)]);
    let mask1 = g.reshape(&valid1_f32, &[1, 1, -1, 1]);
    let x1 = g.mul(&x1, mask1); // [1, c1, T, feat_in]

    // --- conv2: c1 -> c2, kernel 3, stride 2 (time and freq), no padding
    let conv2_w = weights.get("encoder.encoder_embed.conv2.weight")?;
    let conv2_b = weights.get("encoder.encoder_embed.conv2.bias")?;
    let conv2_w = g.add_f32_initializer(
        "encoder_embed.conv2.weight",
        &conv2_w.shape.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        &conv2_w.data,
    );
    let conv2_b = g.add_f32_initializer("encoder_embed.conv2.bias", &[c2 as i64], &conv2_b.data);
    let joined1 = g.concat(&[front_inputs[1], x1], 2);
    let next_front1 = tail(&mut g, joined1, feature_lengths, 1)?;
    let conv2 = g.op(
        "Conv",
        &[joined1, conv2_w, conv2_b],
        conv_attrs((3, 3), (2, 2), (0, 0, 0, 0), 1),
    );
    let x2 = g.zap_activation(conv2, &activation, false);
    let one = i64_1(&mut g, 1);
    let counts_plus_one = g.add(feature_lengths, one);
    let two = i64_1(&mut g, 2);
    let len2 = g.div(&counts_plus_one, &two);
    let time2 = g.dim_of(&x2, 2);
    let valid2 = valid_range(&mut g, time2, &len2);
    let valid2_f32 = g.op("Cast", &[valid2], vec![int_attr("to", 1)]);
    let mask2 = g.reshape(&valid2_f32, &[1, 1, -1, 1]);
    let x2 = g.mul(&x2, mask2); // [1, c2, T/2, freq2]

    // --- conv3: c2 -> c3, kernel 3, stride 2, no padding
    let conv3_w = weights.get("encoder.encoder_embed.conv3.weight")?;
    let conv3_b = weights.get("encoder.encoder_embed.conv3.bias")?;
    let conv3_w = g.add_f32_initializer(
        "encoder_embed.conv3.weight",
        &conv3_w.shape.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        &conv3_w.data,
    );
    let conv3_b = g.add_f32_initializer("encoder_embed.conv3.bias", &[c3 as i64], &conv3_b.data);
    let joined2 = g.concat(&[front_inputs[2], x2], 2);
    let next_front2 = tail(&mut g, joined2, &len2, 1)?;
    let conv3 = g.op(
        "Conv",
        &[joined2, conv3_w, conv3_b],
        conv_attrs((3, 3), (2, 2), (0, 0, 0, 0), 1),
    );
    let x3 = g.zap_activation(conv3, &activation, false);
    let one = i64_1(&mut g, 1);
    let len2_plus_one = g.add(&len2, one);
    let two = i64_1(&mut g, 2);
    let len3 = g.div(&len2_plus_one, &two);
    let time3 = g.dim_of(&x3, 2);
    let valid3 = valid_range(&mut g, time3, &len3);
    let valid3_f32 = g.op("Cast", &[valid3], vec![int_attr("to", 1)]);
    let mask3 = g.reshape(&valid3_f32, &[1, 1, -1, 1]);
    let x3 = g.mul(&x3, mask3); // [1, c3, T/4, freq3]

    // --- ConvNeXt block (causal depthwise conv + pointwise MLP + residual)
    let dw_w = weights.get("encoder.encoder_embed.convnext.depthwise_conv.weight")?;
    let dw_b = weights.get("encoder.encoder_embed.convnext.depthwise_conv.bias")?;
    let pw1_w = weights.get("encoder.encoder_embed.convnext.pointwise_conv1.weight")?;
    let pw1_b = weights.get("encoder.encoder_embed.convnext.pointwise_conv1.bias")?;
    let pw2_w = weights.get("encoder.encoder_embed.convnext.pointwise_conv2.weight")?;
    let pw2_b = weights.get("encoder.encoder_embed.convnext.pointwise_conv2.bias")?;
    let dw_w_i = g.add_f32_initializer(
        "encoder_embed.convnext.depthwise_conv.weight",
        &dw_w.shape.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        &dw_w.data,
    );
    let dw_b_i = g.add_f32_initializer(
        "encoder_embed.convnext.depthwise_conv.bias",
        &[c3 as i64],
        &dw_b.data,
    );
    let pw1_w_i = g.add_f32_initializer(
        "encoder_embed.convnext.pointwise_conv1.weight",
        &pw1_w.shape.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        &pw1_w.data,
    );
    let pw1_b_i = g.add_f32_initializer(
        "encoder_embed.convnext.pointwise_conv1.bias",
        &[3 * c3 as i64],
        &pw1_b.data,
    );
    let pw2_w_i = g.add_f32_initializer(
        "encoder_embed.convnext.pointwise_conv2.weight",
        &pw2_w.shape.iter().map(|&v| v as i64).collect::<Vec<_>>(),
        &pw2_w.data,
    );
    let pw2_b_i = g.add_f32_initializer(
        "encoder_embed.convnext.pointwise_conv2.bias",
        &[c3 as i64],
        &pw2_b.data,
    );
    let joined3 = g.concat(&[front_inputs[3], x3], 2);
    let next_front3 = tail(&mut g, joined3, &len3, 2)?;
    let depthwise = g.op(
        "Conv",
        &[joined3, dw_w_i, dw_b_i],
        conv_attrs((3, 3), (1, 1), (0, 1, 0, 1), c3 as i64),
    );
    let pointwise1 = g.op(
        "Conv",
        &[depthwise, pw1_w_i, pw1_b_i],
        conv_attrs((1, 1), (1, 1), (0, 0, 0, 0), 1),
    );
    let pointwise1 = g.zap_activation(pointwise1, &activation, true);
    let pointwise2 = g.op(
        "Conv",
        &[pointwise1, pw2_w_i, pw2_b_i],
        conv_attrs((1, 1), (1, 1), (0, 0, 0, 0), 1),
    );
    let convnext = g.add(&x3, pointwise2); // [1, c3, T/4, freq3]

    // --- out projection: flatten (C, F) and Linear -> [1, T/4, dim]
    let out_w = weights.get("encoder.encoder_embed.out.weight")?;
    let out_b = weights.get("encoder.encoder_embed.out.bias")?;
    out_w.expect_shape("encoder.encoder_embed.out.weight", &[dim, out_in])?;
    let out_w_t = transpose_2d(&out_w.data, dim, out_in);
    let out_w_i = g.add_f32_initializer(
        "encoder_embed.out.weight_t",
        &[out_in as i64, dim as i64],
        &out_w_t,
    );
    let out_b_i = g.add_f32_initializer("encoder_embed.out.bias", &[dim as i64], &out_b.data);
    let flat = g.transpose(&convnext, &[0, 2, 1, 3]);
    let flat = g.reshape(&flat, &[0, -1, out_in as i64]);
    let projected = g.linear(&flat, out_w_i, Some(out_b_i));
    // The final validity mask uses the last updated lengths.
    let time_out = g.dim_of(&projected, 1);
    let valid_out = valid_range(&mut g, time_out, &len3);
    let valid_out_f32 = g.op("Cast", &[valid_out], vec![int_attr("to", 1)]);
    let mask_out = g.reshape(&valid_out_f32, &[1, -1, 1]);
    let pre = g.mul(&projected, mask_out);
    g.op_to("Identity", &[pre], pre_encoded, vec![]);
    g.op_to("Identity", &[&len3], encoded_lengths, vec![]);
    g.op_to("Identity", &[next_front0], next_front_outputs[0], vec![]);
    g.op_to("Identity", &[next_front1], next_front_outputs[1], vec![]);
    g.op_to("Identity", &[next_front2], next_front_outputs[2], vec![]);
    g.op_to("Identity", &[next_front3], next_front_outputs[3], vec![]);

    g.write(onnx_path, None, 17, 8)
        .with_context(|| format!("cannot write frontend graph {}", onnx_path.display()))?;

    Ok(FrontendInfo {
        state_shapes: states,
        feature_dim: out_in,
    })
}
