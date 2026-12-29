//! Dynamic-context streaming encoder step graph (`ZapformerEncoder`).
//!
//! Implements the official `GigaAMStreaming.to_onnx(dynamic_context=True)`
//! step contract:
//! ```text
//! inputs : features f32 [1, frames, dim0], feature_lengths i64 [1],
//!          context_frames i64 [1], position i64 [1], cache_valid i64 [1],
//!          optional language_vector f32 [1, lang_slots], cache_0..N
//! outputs: encoded f32 [1, dim0, frames], encoded_lengths i64 [1],
//!          next_position i64 [1], next_cache_valid i64 [1], next_cache_0..N
//! ```
//!
//! Weight transforms (baked into the FP32 graph):
//! - every Linear weight `[out, in]` is transposed to `[in, out]` for MatMul;
//! - stack `proj` weights are scaled by `in_channels^-0.5 / 0.3`
//!   (`OrthogonalLinear`), forward uses the transpose and the residual path
//!   uses the scaled matrix;
//! - depthwise convolution weights keep the `[channels, 1, kernel]` layout and
//!   are split into the causal `[0..=radius]` part plus future taps
//!   `radius+1..kernel` applied with chunk-boundary visibility masks;
//! - RoPE tables are stored as `[max_seq_len, head_dim/2]` gathered by slot
//!   position.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::config::ModelSpec;
use crate::onnx::{Dim, ElemType, ExternalDataWriter, GraphBuilder, int_attr, ints_attr};
use crate::weights::{Weights, scaled, transpose_2d};

#[derive(Debug, Clone)]
pub struct EncoderInfo {
    pub state_shapes: Vec<Vec<usize>>,
    pub encoder_dim: usize,
}

fn scalar_of(g: &mut GraphBuilder, one: &str) -> &'static str {
    let index = g.i64_const(0);
    g.op("Gather", &[one, index], vec![int_attr("axis", 0)])
}

fn range_limit(g: &mut GraphBuilder, limit_scalar: &str) -> &'static str {
    let start = g.i64_const(0);
    let delta = g.i64_const(1);
    g.op("Range", &[start, limit_scalar, delta], vec![])
}

fn add_bias(
    g: &mut GraphBuilder,
    weights: &Weights,
    key: &str,
    init_name: &str,
) -> Result<&'static str> {
    let tensor = weights.get(key)?;
    let dims = tensor.shape.iter().map(|&v| v as i64).collect::<Vec<_>>();
    Ok(g.add_f32_initializer(init_name, &dims, &tensor.data))
}

fn add_linear_weight_t(
    g: &mut GraphBuilder,
    writer: &mut ExternalDataWriter,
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
    g.add_external_f32_initializer(init_name, &[inn as i64, out as i64], &transposed, writer)
}

fn rms_norm(g: &mut GraphBuilder, x: &str, weight: &str, eps: f32) -> &'static str {
    let sq = g.mul(x, x);
    let mean = g.op(
        "ReduceMean",
        &[sq],
        vec![ints_attr("axes", vec![-1]), int_attr("keepdims", 1)],
    );
    let eps_c = g.f32_const(eps);
    let denom = g.add(&mean, eps_c);
    let sqrt = g.op("Sqrt", &[denom], vec![]);
    let one = g.f32_const(1.0);
    let inv = g.div(&one, &sqrt);
    let normed = g.mul(x, &inv);
    g.mul(&normed, weight)
}

/// RMSNormTorch with eps=1e-6 and a learned per-channel weight.
fn rms_norm_weighted(
    g: &mut GraphBuilder,
    weights: &Weights,
    x: &str,
    key: &str,
    init_name: &str,
) -> Result<&'static str> {
    let weight = add_bias(g, weights, key, init_name)?;
    Ok(rms_norm(g, x, weight, 1e-6))
}

/// `x -> x + out_proj(activation(in_proj(x)))`.
fn feed_forward(
    g: &mut GraphBuilder,
    writer: &mut ExternalDataWriter,
    weights: &Weights,
    layer_prefix: &str,
    block: &str,
    x: &str,
    dim: usize,
    multiple: usize,
    activation: &str,
) -> Result<&'static str> {
    let in_w = add_linear_weight_t(
        g,
        writer,
        weights,
        &format!("{layer_prefix}.{block}.in_proj.weight"),
        &format!("{layer_prefix}.{block}.in_proj.weight_t"),
    )?;
    let in_b = add_bias(
        g,
        weights,
        &format!("{layer_prefix}.{block}.in_proj.bias"),
        &format!("{layer_prefix}.{block}.in_proj.bias"),
    )?;
    let out_w = add_linear_weight_t(
        g,
        writer,
        weights,
        &format!("{layer_prefix}.{block}.out_proj.weight"),
        &format!("{layer_prefix}.{block}.out_proj.weight_t"),
    )?;
    let out_b = add_bias(
        g,
        weights,
        &format!("{layer_prefix}.{block}.out_proj.bias"),
        &format!("{layer_prefix}.{block}.out_proj.bias"),
    )?;
    let _ = (dim, multiple);
    let projected = g.linear(x, in_w, Some(in_b));
    let activated = g.zap_activation(&projected, activation, false);
    let output = g.linear(&activated, out_w, Some(out_b));
    Ok(g.add(x, &output))
}

#[allow(clippy::too_many_arguments)]
fn apply_rope(
    g: &mut GraphBuilder,
    x: &str,
    cos: &str,
    sin: &str,
    head_dim: usize,
) -> &'static str {
    let half = (head_dim / 2) as i64;
    let target5 = g.i64_vec(&[5], &[0, 0, 0, half, 2]);
    let x5 = g.reshape_dynamic(x, target5);
    let i0 = g.i64_const(0);
    let i1 = g.i64_const(1);
    let x0 = g.op("Gather", &[&x5, i0], vec![int_attr("axis", 4)]);
    let x1 = g.op("Gather", &[&x5, i1], vec![int_attr("axis", 4)]);
    let x0_cos = g.mul(&x0, cos);
    let x1_sin = g.mul(&x1, sin);
    let y0 = g.sub(&x0_cos, &x1_sin);
    let x0_sin = g.mul(&x0, sin);
    let x1_cos = g.mul(&x1, cos);
    let y1 = g.add(&x0_sin, &x1_cos);
    let y0u = g.unsqueeze(&y0, &[4]);
    let y1u = g.unsqueeze(&y1, &[4]);
    let pair = g.concat(&[y0u, y1u], 4);
    let target4 = g.i64_vec(&[4], &[0, 0, 0, head_dim as i64]);
    g.reshape_dynamic(&pair, target4)
}

struct AttentionParams<'a> {
    dim: usize,
    heads: usize,
    qdim: usize,
    vdim: usize,
    ds: usize,
    cache_len: usize,
    window: (i32, i32),
    frames_scalar: &'a str,
    range_frames: &'a str,
    valid_stage: &'a str,
    chunk_scalar: &'a str,
    position_scalar: &'a str,
    cache_valid_scalar: &'a str,
    rope_cos_table: &'a str,
    rope_sin_table: &'a str,
}

#[allow(clippy::too_many_arguments)]
fn attention(
    g: &mut GraphBuilder,
    writer: &mut ExternalDataWriter,
    weights: &Weights,
    layer_prefix: &str,
    history_q: &str,
    history_v: &str,
    params: &AttentionParams<'_>,
    cache_q_in: &str,
    cache_v_in: &str,
    cache_q_out: &str,
    cache_v_out: &str,
) -> Result<&'static str> {
    let _ = (cache_q_in, cache_v_in, params.dim);
    let q_hidden = params.heads * params.qdim;
    let v_hidden = params.heads * params.vdim;
    let heads = params.heads;
    let qdim = params.qdim;
    let vdim = params.vdim;
    let cache_len = params.cache_len;
    let ds = params.ds;

    // in_norm + qk projection over the full query history.
    let x_qk = rms_norm_weighted(
        g,
        weights,
        history_q,
        &format!("{layer_prefix}.self_attn.in_norm.weight"),
        &format!("{layer_prefix}.self_attn.in_norm.weight"),
    )?;
    let qk_w = add_linear_weight_t(
        g,
        writer,
        weights,
        &format!("{layer_prefix}.self_attn.qk_in_proj.weight"),
        &format!("{layer_prefix}.self_attn.qk_in_proj.weight_t"),
    )?;
    let qk_b = add_bias(
        g,
        weights,
        &format!("{layer_prefix}.self_attn.qk_in_proj.bias"),
        &format!("{layer_prefix}.self_attn.qk_in_proj.bias"),
    )?;
    let qk = g.linear(&x_qk, qk_w, Some(qk_b)); // [1, T_hist, 2*q_hidden]
    let q_lin = g.slice_static(&qk, &[2], &[0], &[q_hidden as i64]);
    let k_lin = g.slice_static(&qk, &[2], &[q_hidden as i64], &[2 * q_hidden as i64]);
    let q4 = g.reshape(&q_lin, &[0, -1, heads as i64, qdim as i64]);
    let k4 = g.reshape(&k_lin, &[0, -1, heads as i64, qdim as i64]);
    let qh = g.transpose(&q4, &[0, 2, 1, 3]);
    let kh = g.transpose(&k4, &[0, 2, 1, 3]);

    // gated value projection over history_v.
    let vg_w = add_linear_weight_t(
        g,
        writer,
        weights,
        &format!("{layer_prefix}.self_attn.vg_in_proj.weight"),
        &format!("{layer_prefix}.self_attn.vg_in_proj.weight_t"),
    )?;
    let vg_b = add_bias(
        g,
        weights,
        &format!("{layer_prefix}.self_attn.vg_in_proj.bias"),
        &format!("{layer_prefix}.self_attn.vg_in_proj.bias"),
    )?;
    let vg = g.linear(history_v, vg_w, Some(vg_b)); // [1, T_hist, 3*v_hidden]
    let v_lin = g.slice_static(&vg, &[2], &[0], &[v_hidden as i64]);
    let gate_in = g.slice_static(&vg, &[2], &[v_hidden as i64], &[2 * v_hidden as i64]);
    let gate_out = g.slice_static(&vg, &[2], &[2 * v_hidden as i64], &[3 * v_hidden as i64]);
    let v_sig = g.sigmoid(&gate_in);
    let v_gated = g.mul(&v_lin, &v_sig);
    let v4 = g.reshape(&v_gated, &[0, -1, heads as i64, vdim as i64]);
    let vh = g.transpose(&v4, &[0, 2, 1, 3]);

    // Geometry.
    let t_hist = g.dim_of(history_q, 1);
    let range_hist = range_limit(g, &t_hist);
    let ds_c = g.i64_const(ds as i64);
    let n_past = g.i64_const(cache_len as i64);
    let n_past_ds = g.i64_const((cache_len * ds) as i64);

    let qpos_frame = g.mul(params.range_frames, ds_c);
    let qpos = g.add(&qpos_frame, params.position_scalar); // [T_s]
    let kpos_frame = g.mul(&range_hist, ds_c);
    let kpos_base = g.sub(params.position_scalar, n_past_ds);
    let kpos = g.add(&kpos_frame, &kpos_base); // [T_hist]
    let qcol = g.unsqueeze(&qpos, &[1]); // [T_s, 1]
    let krow = g.unsqueeze(&kpos, &[0]); // [1, T_hist]
    let q_chunk = g.div(&qcol, params.chunk_scalar);
    let k_chunk = g.div(&krow, params.chunk_scalar);
    let base = g.op("Equal", &[&q_chunk, &k_chunk], vec![]);
    let allowed = {
        let (left, right) = params.window;
        if left < 0 && right < 0 {
            base
        } else {
            let lower = if left >= 0 {
                let l = g.i64_const(left as i64);
                let bound = g.sub(&qcol, l);
                g.op("GreaterOrEqual", &[&krow, &bound], vec![])
            } else {
                g.op("GreaterOrEqual", &[&krow, &krow], vec![])
            };
            let upper = if right >= 0 {
                let r = g.i64_const(right as i64);
                let bound = g.add(&qcol, r);
                g.op("LessOrEqual", &[&krow, &bound], vec![])
            } else {
                g.op("LessOrEqual", &[&krow, &krow], vec![])
            };
            let window = g.op("And", &[&lower, &upper], vec![]);
            g.op("Or", &[&base, &window], vec![])
        }
    };

    // key_valid = past_valid (masked by cache_valid) ++ current valid.
    let cv_scaled = g.div(params.cache_valid_scalar, ds_c);
    let threshold = g.sub(&n_past, &cv_scaled);
    let past_range = {
        let start = g.i64_const(0);
        let delta = g.i64_const(1);
        g.op("Range", &[&start, &n_past, &delta], vec![])
    };
    let past_valid = g.op("GreaterOrEqual", &[&past_range, &threshold], vec![]);
    let key_valid = g.concat(&[&past_valid, params.valid_stage], 0);
    let key_valid_row = g.unsqueeze(&key_valid, &[0]); // [1, T_hist]
    let context = g.op("And", &[&allowed, &key_valid_row], vec![]); // [T_s, T_hist]

    // RoPE positions (slot-relative, clamped to 0 for invalid cache slots).
    let sub_pos = g.sub(&range_hist, &n_past);
    let add_cv = g.add(&sub_pos, &cv_scaled);
    let rope_pos = g.clip_min_i64(&add_cv, 0); // [T_hist]
    let rope_pos2 = g.unsqueeze(&rope_pos, &[0]); // [1, T_hist]
    let cos = g.op(
        "Gather",
        &[params.rope_cos_table, &rope_pos2],
        vec![int_attr("axis", 0)],
    ); // [1, T_hist, D/2]
    let sin = g.op(
        "Gather",
        &[params.rope_sin_table, &rope_pos2],
        vec![int_attr("axis", 0)],
    );
    let cos4 = g.unsqueeze(&cos, &[1]); // [1, 1, T_hist, D/2]
    let sin4 = g.unsqueeze(&sin, &[1]);
    let q_rope = apply_rope(g, &qh, &cos4, &sin4, qdim);
    let k_rope = apply_rope(g, &kh, &cos4, &sin4, qdim);

    // Attention over the current query frames only.
    let q_cur = g.slice_static(&q_rope, &[2], &[cache_len as i64], &[i64::MAX]);
    let scale = 1.0f32 / (qdim as f32).sqrt();
    let scale_c = g.f32_const(scale);
    let q_scaled = g.mul(&q_cur, scale_c);
    let k_t = g.transpose(&k_rope, &[0, 1, 3, 2]);
    let scores = g.matmul(&q_scaled, &k_t); // [1, H, T_s, T_hist]
    let mask_bool = g.op("Not", &[&context], vec![]);
    let mask3 = g.unsqueeze(&mask_bool, &[0]); // [1, T_s, T_hist]
    let fill = g.f32_const(-10000.0);
    let masked = g.op("Where", &[&mask3, fill, &scores], vec![]);
    let weights_softmax = g.op("Softmax", &[&masked], vec![int_attr("axis", -1)]);
    let attn = g.matmul(&weights_softmax, &vh); // [1, H, T_s, vdim]
    let attn_t = g.transpose(&attn, &[0, 2, 1, 3]);
    let attn_flat = g.reshape(&attn_t, &[0, -1, v_hidden as i64]);
    let gate_cur = g.slice_static(&gate_out, &[1], &[cache_len as i64], &[i64::MAX]);
    let gate_sig = g.sigmoid(&gate_cur);
    let gated = g.mul(&attn_flat, &gate_sig);
    let out_w = add_linear_weight_t(
        g,
        writer,
        weights,
        &format!("{layer_prefix}.self_attn.out_proj.weight"),
        &format!("{layer_prefix}.self_attn.out_proj.weight_t"),
    )?;
    let out_b = add_bias(
        g,
        weights,
        &format!("{layer_prefix}.self_attn.out_proj.bias"),
        &format!("{layer_prefix}.self_attn.out_proj.bias"),
    )?;
    let out = g.linear(&gated, out_w, Some(out_b));

    // New query/value caches: last `cache_len` frames of the history.
    let next_q = g.slice_static(history_q, &[1], &[-(cache_len as i64)], &[i64::MAX]);
    g.op_to("Identity", &[&next_q], cache_q_out, vec![]);
    let next_v = g.slice_static(history_v, &[1], &[-(cache_len as i64)], &[i64::MAX]);
    g.op_to("Identity", &[&next_v], cache_v_out, vec![]);

    let _ = params.frames_scalar;
    Ok(out)
}

struct ConvParams<'a> {
    dim: usize,
    kernel: usize,
    cache_len: usize,
    ds: usize,
    activation: &'a str,
    frames_scalar: &'a str,
    range_frames: &'a str,
    valid_stage: &'a str,
    context: &'a str,
    chunk_scalar: &'a str,
    position_scalar: &'a str,
}

#[allow(clippy::too_many_arguments)]
fn conv_module(
    g: &mut GraphBuilder,
    writer: &mut ExternalDataWriter,
    weights: &Weights,
    layer_prefix: &str,
    x: &str,
    params: &ConvParams<'_>,
    cache_mean_in: &str,
    cache_conv_in: &str,
    cache_mean_out: &str,
    cache_conv_out: &str,
) -> Result<&'static str> {
    let dim = params.dim;
    let kernel = params.kernel;
    let radius = (kernel - 1) / 2;
    let cache_len = params.cache_len;
    let ds = params.ds;
    let _ = params.frames_scalar;

    // in_proj -> (value, gate), value masked by validity.
    let in_w = add_linear_weight_t(
        g,
        writer,
        weights,
        &format!("{layer_prefix}.conv_module.in_proj.weight"),
        &format!("{layer_prefix}.conv_module.in_proj.weight_t"),
    )?;
    let in_b = add_bias(
        g,
        weights,
        &format!("{layer_prefix}.conv_module.in_proj.bias"),
        &format!("{layer_prefix}.conv_module.in_proj.bias"),
    )?;
    let projected = g.linear(x, in_w, Some(in_b)); // [1, T_s, 2*dim]
    let proj_x = g.slice_static(&projected, &[2], &[0], &[dim as i64]);
    let gate = g.slice_static(&projected, &[2], &[dim as i64], &[2 * dim as i64]);
    let valid_f32 = g.op("Cast", &[params.valid_stage], vec![int_attr("to", 1)]);
    let valid_mask = g.reshape(&valid_f32, &[1, -1, 1]);
    let proj_x = g.mul(&proj_x, &valid_mask);

    // Weighted mean over the history visible to attention.
    let history = g.concat(&[cache_mean_in, &proj_x], 1);
    let context_f32 = g.op("Cast", &[params.context], vec![int_attr("to", 1)]);
    let context3 = g.unsqueeze(&context_f32, &[0]); // [1, T_s, T_hist]
    let numerator = g.matmul(&context3, &history); // [1, T_s, dim]
    let reduce_axes = g.i64_vec(&[1], &[-1]);
    let denominator = g.op(
        "ReduceSum",
        &[&context3, reduce_axes],
        vec![int_attr("keepdims", 1)],
    );
    let denominator = g.clip(&denominator, 1.0, 1.0e30);
    let mean = g.div(&numerator, &denominator);
    let wm = weights.get(&format!("{layer_prefix}.conv_module.weighted_mean.weights"))?;
    let wm_i = g.add_f32_initializer(
        &format!("{layer_prefix}.conv_module.weighted_mean.weights"),
        &[dim as i64],
        &wm.data,
    );
    let mean = g.mul(&mean, wm_i);
    let next_mean = g.slice_static(&history, &[1], &[-(cache_len as i64)], &[i64::MAX]);
    g.op_to("Identity", &[&next_mean], cache_mean_out, vec![]);

    // Streaming depthwise convolution with causal part + masked future taps.
    let dw = weights.get(&format!("{layer_prefix}.conv_module.depthwise_conv.weight"))?;
    let dw_b = add_bias(
        g,
        weights,
        &format!("{layer_prefix}.conv_module.depthwise_conv.bias"),
        &format!("{layer_prefix}.conv_module.depthwise_conv.bias"),
    )?;
    if dw.shape != vec![dim, 1, kernel] {
        bail!(
            "{layer_prefix}.conv_module.depthwise_conv.weight has shape {:?}, expected [{dim}, 1, {kernel}]",
            dw.shape
        );
    }
    // Causal slice: taps 0..=radius.
    let causal_k = radius + 1;
    let mut causal = Vec::with_capacity(dim * causal_k);
    for c in 0..dim {
        let base = c * kernel;
        causal.extend_from_slice(&dw.data[base..base + causal_k]);
    }
    let causal_i = g.add_f32_initializer(
        &format!("{layer_prefix}.conv_module.depthwise_conv.causal"),
        &[dim as i64, 1, causal_k as i64],
        &causal,
    );
    let y = g.transpose(&proj_x, &[0, 2, 1]); // [1, dim, T_s]
    let joined = g.concat(&[cache_conv_in, &y], 2); // [1, dim, radius + T_s]
    let next_conv = g.slice_static(&joined, &[2], &[-(radius as i64)], &[i64::MAX]);
    g.op_to("Identity", &[&next_conv], cache_conv_out, vec![]);
    let mut y_conv = g.op(
        "Conv",
        &[&joined, causal_i, dw_b],
        vec![
            ints_attr("kernel_shape", vec![causal_k as i64]),
            ints_attr("strides", vec![1]),
            ints_attr("pads", vec![0, 0]),
            int_attr("group", dim as i64),
        ],
    );
    let zeros = g.add_f32_initializer(
        &format!("{layer_prefix}.conv_module.zeros"),
        &[1, dim as i64, radius as i64],
        &vec![0.0f32; dim * radius],
    );
    let padded = g.concat(&[&y, zeros], 2); // [1, dim, T_s + radius]

    let ds_c = g.i64_const(ds as i64);
    let pos_local = g.div(params.position_scalar, ds_c);
    let chunk_local = g.div(params.chunk_scalar, ds_c);
    let phase_base = g.add(&pos_local, params.range_frames);
    let phase = g.op(
        "Mod",
        &[&phase_base, &chunk_local],
        vec![int_attr("fmod", 0)],
    ); // [T_s]
    for j in 1..=radius {
        let j_c = g.i64_const(j as i64);
        let phase_plus = g.add(&phase, j_c);
        let visible = g.op("Less", &[&phase_plus, &chunk_local], vec![]);
        let visible_f32 = g.op("Cast", &[&visible], vec![int_attr("to", 1)]);
        let end = g.add(params.frames_scalar, j_c);
        let shifted = g.slice_dynamic_end(&padded, 2, j as i64, &end);
        let mut tap = Vec::with_capacity(dim);
        for c in 0..dim {
            tap.push(dw.data[c * kernel + radius + j]);
        }
        let tap_i = g.add_f32_initializer(
            &format!("{layer_prefix}.conv_module.depthwise_conv.tap{j}"),
            &[1, dim as i64, 1],
            &tap,
        );
        let weighted = g.mul(&shifted, tap_i);
        let term = g.mul(&weighted, &visible_f32);
        y_conv = g.add(&y_conv, &term);
    }
    let y_t = g.transpose(&y_conv, &[0, 2, 1]); // [1, T_s, dim]
    let combined = g.add(&y_t, &mean);
    let gate_sig = g.sigmoid(&gate);
    let gated = g.mul(&combined, &gate_sig);
    let activated = g.zap_activation(&gated, params.activation, false);
    let out_w = add_linear_weight_t(
        g,
        writer,
        weights,
        &format!("{layer_prefix}.conv_module.out_proj.weight"),
        &format!("{layer_prefix}.conv_module.out_proj.weight_t"),
    )?;
    let out_b = add_bias(
        g,
        weights,
        &format!("{layer_prefix}.conv_module.out_proj.bias"),
        &format!("{layer_prefix}.conv_module.out_proj.bias"),
    )?;
    Ok(g.linear(&activated, out_w, Some(out_b)))
}

pub fn build_encoder_step(
    spec: &ModelSpec,
    weights: &Weights,
    onnx_path: &Path,
) -> Result<EncoderInfo> {
    let enc = &spec.encoder;
    let animation = &enc.activation;
    let stages = enc.stages();
    let dim0 = enc.encoder_dim[0];
    let left_context = {
        let first = spec
            .streaming
            .contexts
            .first()
            .context("snapshot has no streaming contexts")?
            .left_context;
        if spec
            .streaming
            .contexts
            .iter()
            .any(|context| context.left_context != first)
        {
            bail!("all streaming contexts must share one left_context");
        }
        first
    };

    // Window rule used by attention: all positive chunk modes must agree.
    let windows = &enc.window_size;
    let mut window: Option<(i32, i32)> = None;
    for (index, entry) in windows.iter().enumerate() {
        let mode = enc.chunk_size.get(index).copied().unwrap_or(-1);
        if mode <= 0 {
            continue;
        }
        if *entry == [-1, -1] {
            continue;
        }
        match window {
            None => window = Some((entry[0], entry[1])),
            Some(existing) if existing != (entry[0], entry[1]) => {
                bail!(
                    "per-context attention windows differ ({existing:?} vs {entry:?}); unsupported"
                )
            }
            Some(_) => {}
        }
    }
    let window = window.unwrap_or((-1, -1));

    let sidecar_path = PathBuf::from(format!("{}.data", onnx_path.display()));
    let sidecar_name: &'static str = Box::leak(
        format!(
            "{}.data",
            onnx_path
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default()
        )
        .into_boxed_str(),
    );
    let mut writer = ExternalDataWriter::create(&sidecar_path, sidecar_name)?;
    let mut g = GraphBuilder::new("stream_step");

    let features = g.add_input(
        "features",
        ElemType::F32,
        &[
            Dim::Fixed(1),
            Dim::Dynamic("frames"),
            Dim::Fixed(dim0 as i64),
        ],
    );
    let feature_lengths = g.add_input("feature_lengths", ElemType::I64, &[Dim::Fixed(1)]);
    let context_frames = g.add_input("context_frames", ElemType::I64, &[Dim::Fixed(1)]);
    let position = g.add_input("position", ElemType::I64, &[Dim::Fixed(1)]);
    let cache_valid = g.add_input("cache_valid", ElemType::I64, &[Dim::Fixed(1)]);
    let language_input = if let Some(language) = &spec.language {
        Some(g.add_input(
            "language_vector",
            ElemType::F32,
            &[Dim::Fixed(1), Dim::Fixed(language.num_slots as i64)],
        ))
    } else {
        None
    };

    // Precompute cache shapes and declare inputs/outputs.
    let mut state_shapes: Vec<Vec<usize>> = Vec::new();
    for stage in 0..stages {
        let ds = enc.downsampling_factor[stage];
        let dim = enc.encoder_dim[stage];
        let layers = enc.num_encoder_layers[stage];
        let kernel = enc.conv_params[stage];
        let cache_len = left_context / ds;
        for _ in 0..layers {
            state_shapes.push(vec![1, cache_len, dim]);
            state_shapes.push(vec![1, cache_len, dim]);
            if kernel > 0 {
                state_shapes.push(vec![1, cache_len, dim]);
                state_shapes.push(vec![1, dim, (kernel - 1) / 2]);
            }
        }
    }
    let cache_inputs: Vec<&'static str> = (0..state_shapes.len())
        .map(|index| {
            let dims = state_shapes[index]
                .iter()
                .map(|&v| Dim::Fixed(v as i64))
                .collect::<Vec<_>>();
            g.add_input(&format!("cache_{index}"), ElemType::F32, &dims)
        })
        .collect();
    let encoded_dim = enc.encoder_dim[stages - 1].min(dim0);
    let _ = encoded_dim;
    g.add_output(
        "encoded",
        ElemType::F32,
        &[
            Dim::Fixed(1),
            Dim::Fixed(dim0 as i64),
            Dim::Dynamic("frames"),
        ],
    );
    g.add_output("encoded_lengths", ElemType::I64, &[Dim::Fixed(1)]);
    g.add_output("next_position", ElemType::I64, &[Dim::Fixed(1)]);
    g.add_output("next_cache_valid", ElemType::I64, &[Dim::Fixed(1)]);
    let cache_outputs: Vec<&'static str> = (0..state_shapes.len())
        .map(|index| {
            let dims = state_shapes[index]
                .iter()
                .map(|&v| Dim::Fixed(v as i64))
                .collect::<Vec<_>>();
            g.add_output(&format!("next_cache_{index}"), ElemType::F32, &dims)
        })
        .collect();

    let zero_s = g.i64_const(0);
    let frames_s = g.dim_of(features, 1);
    let fl_s = scalar_of(&mut g, feature_lengths);
    let ctx_s = scalar_of(&mut g, context_frames);
    let pos_s = scalar_of(&mut g, position);
    let cv_s = scalar_of(&mut g, cache_valid);

    let positive = g.op("Greater", &[ctx_s, zero_s], vec![]);
    let chunk_raw = g.op("Where", &[&positive, ctx_s, &frames_s], vec![]);
    let one_s = g.i64_const(1);
    let chunk_s = g.op("Clip", &[&chunk_raw, one_s], vec![]);

    let range_frames_all = range_limit(&mut g, &frames_s);
    let valid_full = g.op("Less", &[&range_frames_all, fl_s], vec![]);
    let valid_full_f32 = g.op("Cast", &[&valid_full], vec![int_attr("to", 1)]);
    let valid_full_mask = g.reshape(&valid_full_f32, &[1, -1, 1]); // [1, T_features, 1]

    // Language conditioning: language_vector [1, slots] @ embedding.weight [slots, emb_dim].
    let language_embedding =
        if let (Some(language), Some(language_input)) = (&spec.language, language_input) {
            let embed_dim = language.embedding_dim;
            let slots = language.num_slots;
            let weight = weights.get("language_embedding.weight")?;
            weight.expect_shape("language_embedding.weight", &[slots, embed_dim])?;
            let weight_i = g.add_f32_initializer(
                "language_embedding.weight",
                &[slots as i64, embed_dim as i64],
                &weight.data,
            );
            Some(g.matmul(language_input, weight_i))
        } else {
            None
        };

    let total_layers: usize = enc.num_encoder_layers.iter().sum();
    let film_every = spec
        .language
        .as_ref()
        .filter(|language| language.film_enabled)
        .map(|language| language.film_every_n.max(1));
    let film_layer =
        |index: usize| -> bool { film_every.is_some_and(|every| index % every == every - 1) };

    let mut x = features;
    let mut cache_cursor = 0usize;
    let mut global_layer = 0usize;

    for stage in 0..stages {
        let ds = enc.downsampling_factor[stage];
        let dim = enc.encoder_dim[stage];
        let layers = enc.num_encoder_layers[stage];
        let heads = enc.num_heads[stage];
        let qdim = enc.query_head_dim[stage];
        let vdim = enc.value_head_dim[stage];
        let multiple = enc.feedforward_multiple[stage];
        let kernel = enc.conv_params[stage];
        let cache_len = left_context / ds;
        let hidden_in = ds * dim0;

        if ds > 1 {
            x = g.mul(&x, valid_full_mask);
        }
        x = g.reshape(&x, &[1, -1, hidden_in as i64]);
        let original_stage = x;

        // Stack projection (OrthogonalLinear, scaled by in_channels^-0.5 / 0.3).
        let proj_weight = weights.get(&format!("encoder.encoder.encoders.{stage}.proj.weight"))?;
        proj_weight.expect_shape(
            &format!("encoder.encoder.encoders.{stage}.proj.weight"),
            &[dim, hidden_in],
        )?;
        let scale = ((hidden_in as f64).powf(-0.5) / 0.3) as f32;
        let w_scaled = scaled(&proj_weight.data, scale);
        let w_fwd = transpose_2d(&w_scaled, dim, hidden_in);
        let proj_fwd = g.add_external_f32_initializer(
            &format!("encoders.{stage}.proj.weight_fwd"),
            &[hidden_in as i64, dim as i64],
            &w_fwd,
            &mut writer,
        )?;
        let proj_bwd = g.add_external_f32_initializer(
            &format!("encoders.{stage}.proj.weight_bwd"),
            &[dim as i64, hidden_in as i64],
            &w_scaled,
            &mut writer,
        )?;
        let projected = g.matmul(&x, proj_fwd);

        let residual_scales =
            weights.get(&format!("encoder.encoder.encoders.{stage}.residual_scales"))?;
        if residual_scales.data.len() != layers + 1 {
            bail!(
                "encoder.encoder.encoders.{stage}.residual_scales has {} entries, expected {}",
                residual_scales.data.len(),
                layers + 1
            );
        }
        let rs0 = g.f32_const(residual_scales.data[0]);
        let mut bypass = g.mul(&projected, rs0);
        let input_scale_t =
            weights.get(&format!("encoder.encoder.encoders.{stage}.input_scale"))?;
        let input_scale_c = g.f32_const(input_scale_t.data[0]);
        x = g.mul(&projected, input_scale_c);

        // Stage geometry and validity.
        let frames_stage = g.dim_of(&x, 1);
        let range_stage = range_limit(&mut g, &frames_stage);
        let ds_c = g.i64_const(ds as i64);
        let scaled_range = g.mul(&range_stage, ds_c);
        let valid_stage = g.op("Less", &[&scaled_range, fl_s], vec![]);
        let valid_stage_f32 = g.op("Cast", &[&valid_stage], vec![int_attr("to", 1)]);
        let _ = valid_stage_f32;

        // RoPE tables for this stage (shared across layers).
        let rope_key =
            format!("encoder.encoder.encoders.{stage}.rope_bank.tables.ed{qdim}_S10000_b10000");
        let rope_cos = weights.get(&format!("{rope_key}.cos"))?;
        let rope_sin = weights.get(&format!("{rope_key}.sin"))?;
        if rope_cos.shape.len() != 4 || rope_cos.shape[3] != qdim / 2 {
            bail!(
                "{rope_key}.cos has shape {:?}, expected [1, 1, max_seq, {}]",
                rope_cos.shape,
                qdim / 2
            );
        }
        let max_seq = rope_cos.shape[2];
        let half = rope_cos.shape[3];
        let rope_cos_i = g.add_external_f32_initializer(
            &format!("encoders.{stage}.rope.cos"),
            &[max_seq as i64, half as i64],
            &rope_cos.data,
            &mut writer,
        )?;
        let rope_sin_i = g.add_external_f32_initializer(
            &format!("encoders.{stage}.rope.sin"),
            &[max_seq as i64, half as i64],
            &rope_sin.data,
            &mut writer,
        )?;

        for layer in 0..layers {
            let layer_prefix = format!("encoder.encoder.encoders.{stage}.layers.{layer}");
            let original = x;

            // Feed-forward 1.
            x = feed_forward(
                &mut g,
                &mut writer,
                weights,
                &layer_prefix,
                "feed_forward1",
                x,
                dim,
                multiple,
                animation,
            )?;
            let x_ff = x;

            // Attention histories and cache slots.
            let cq = cache_cursor;
            let cv = cache_cursor + 1;
            cache_cursor += 2;
            let history_q = g.concat(&[cache_inputs[cq], original], 1);
            let history_v = g.concat(&[cache_inputs[cv], x_ff], 1);
            let attn_params = AttentionParams {
                dim,
                heads,
                qdim,
                vdim,
                ds,
                cache_len,
                window,
                frames_scalar: &frames_stage,
                range_frames: &range_stage,
                valid_stage: &valid_stage,
                chunk_scalar: &chunk_s,
                position_scalar: &pos_s,
                cache_valid_scalar: &cv_s,
                rope_cos_table: rope_cos_i,
                rope_sin_table: rope_sin_i,
            };
            let attn_out = attention(
                &mut g,
                &mut writer,
                weights,
                &layer_prefix,
                &history_q,
                &history_v,
                &attn_params,
                cache_inputs[cq],
                cache_inputs[cv],
                cache_outputs[cq],
                cache_outputs[cv],
            )?;
            x = g.add(&x_ff, &attn_out);

            // Optional convolution module.
            if kernel > 0 {
                let cm = cache_cursor;
                let cc = cache_cursor + 1;
                cache_cursor += 2;
                // Recover the attention context mask for the weighted mean:
                // recompute it from the same geometry inputs (shared logic is
                // small compared to graph size and keeps helpers simple).
                let context = attention_context(
                    &mut g,
                    &history_q,
                    &frames_stage,
                    &range_stage,
                    &valid_stage,
                    &chunk_s,
                    &pos_s,
                    &cv_s,
                    ds,
                    cache_len,
                    window,
                );
                let conv_params = ConvParams {
                    dim,
                    kernel,
                    cache_len,
                    ds,
                    activation: animation,
                    frames_scalar: &frames_stage,
                    range_frames: &range_stage,
                    valid_stage: &valid_stage,
                    context: &context,
                    chunk_scalar: &chunk_s,
                    position_scalar: &pos_s,
                };
                let conv_out = conv_module(
                    &mut g,
                    &mut writer,
                    weights,
                    &layer_prefix,
                    &x,
                    &conv_params,
                    cache_inputs[cm],
                    cache_inputs[cc],
                    cache_outputs[cm],
                    cache_outputs[cc],
                )?;
                x = g.add(&x, &conv_out);

                // Feed-forward 2 (present exactly when kernel > 0).
                x = feed_forward(
                    &mut g,
                    &mut writer,
                    weights,
                    &layer_prefix,
                    "feed_forward2",
                    &x,
                    dim,
                    multiple,
                    animation,
                )?;
            }

            // Norm + residual mixing: norm(original + 0.25 * (x - original)).
            let delta = g.sub(&x, &original);
            let quarter = g.f32_const(0.25);
            let scaled_delta = g.mul(&delta, quarter);
            let mixed = g.add(&original, &scaled_delta);
            let normed = rms_norm_weighted(
                &mut g,
                weights,
                &mixed,
                &format!("{layer_prefix}.norm.weight"),
                &format!("{layer_prefix}.norm.weight"),
            )?;
            let mut post = normed;
            if let (Some(language), Some(embedding)) = (&spec.language, &language_embedding)
                && film_layer(global_layer)
            {
                if film_layer(global_layer) && global_layer >= total_layers {
                    bail!("FiLM layer index {global_layer} out of range");
                }
                let proj_key = format!("encoder.language_film.projections.{global_layer}");
                let proj_w = weights.get(&format!("{proj_key}.weight"))?;
                proj_w.expect_shape(
                    &format!("{proj_key}.weight"),
                    &[2 * dim, language.embedding_dim],
                )?;
                let proj_w_t = transpose_2d(&proj_w.data, 2 * dim, language.embedding_dim);
                let proj_w_i = g.add_f32_initializer(
                    &format!("language_film.{global_layer}.weight_t"),
                    &[language.embedding_dim as i64, 2 * dim as i64],
                    &proj_w_t,
                );
                let proj_b_i = add_bias(
                    &mut g,
                    weights,
                    &format!("{proj_key}.bias"),
                    &format!("language_film.{global_layer}.bias"),
                )?;
                let gamma_beta = g.linear(embedding, proj_w_i, Some(proj_b_i));
                let gamma = g.slice_static(&gamma_beta, &[1], &[0], &[dim as i64]);
                let beta = g.slice_static(&gamma_beta, &[1], &[dim as i64], &[2 * dim as i64]);
                let gamma = g.unsqueeze(&gamma, &[1]);
                let beta = g.unsqueeze(&beta, &[1]);
                let one = g.f32_const(1.0);
                let gamma_plus = g.add(&one, &gamma);
                let scaled = g.mul(&post, &gamma_plus);
                post = g.add(&scaled, &beta);
            }
            let rs = g.f32_const(residual_scales.data[layer + 1]);
            let term = g.mul(&post, rs);
            bypass = g.add(&bypass, &term);
            x = post;
            global_layer += 1;
        }

        // Back-projection and residual connection at the stack boundary.
        let proj_back = g.matmul(&bypass, proj_bwd);
        let stage_out = g.add(&original_stage, &proj_back);
        x = g.reshape(&stage_out, &[1, -1, dim0 as i64]);
    }

    // Final RmsNorm (scale and eps are learned scalar parameters).
    let out_scale_t = weights.get("encoder.encoder.out_norm.scale")?;
    let out_eps_t = weights.get("encoder.encoder.out_norm.eps")?;
    let out_scale = out_scale_t.data[0];
    let out_eps = out_eps_t.data[0];
    let sq = g.mul(&x, &x);
    let mean_sq = g.op(
        "ReduceMean",
        &[&sq],
        vec![ints_attr("axes", vec![-1]), int_attr("keepdims", 1)],
    );
    let eps_sq = g.f32_const(out_eps * out_eps);
    let denom = g.add(&mean_sq, eps_sq);
    let sqrt = g.op("Sqrt", &[&denom], vec![]);
    let scale_c = g.f32_const(out_scale);
    let ratio = g.div(&scale_c, &sqrt);
    let normalized = g.mul(&x, &ratio);
    let fused = if let (Some(language), Some(embedding)) = (&spec.language, &language_embedding)
        && language.late_fusion_enabled
    {
        let embed_dim = language.embedding_dim;
        let width = dim0;
        let hidden = language.late_fusion_hidden;
        let w0 = weights.get("language_fusion.kernel.0.weight")?;
        w0.expect_shape(
            "language_fusion.kernel.0.weight",
            &[hidden, width + embed_dim],
        )?;
        let b0 = add_bias(
            &mut g,
            weights,
            "language_fusion.kernel.0.bias",
            "language_fusion.kernel.0.bias",
        )?;
        let w0_t = transpose_2d(&w0.data, hidden, width + embed_dim);
        let w0_i = g.add_f32_initializer(
            "language_fusion.kernel.0.weight_t",
            &[(width + embed_dim) as i64, hidden as i64],
            &w0_t,
        );
        let w3 = weights.get("language_fusion.kernel.3.weight")?;
        w3.expect_shape("language_fusion.kernel.3.weight", &[width, hidden])?;
        let b3 = add_bias(
            &mut g,
            weights,
            "language_fusion.kernel.3.bias",
            "language_fusion.kernel.3.bias",
        )?;
        let w3_t = transpose_2d(&w3.data, width, hidden);
        let w3_i = g.add_f32_initializer(
            "language_fusion.kernel.3.weight_t",
            &[hidden as i64, width as i64],
            &w3_t,
        );

        let embedding3 = g.reshape(embedding, &[1, 1, embed_dim as i64]);
        let frames_scalar = g.dim_of(&normalized, 1);
        let one_vec = g.i64_vec(&[1], &[1]);
        let frames_vec = g.unsqueeze(&frames_scalar, &[0]);
        let embed_vec = g.i64_vec(&[1], &[embed_dim as i64]);
        let expand_shape = g.concat(&[one_vec, frames_vec, embed_vec], 0);
        let language_expanded = g.op("Expand", &[embedding3, expand_shape], vec![]);
        let fusion_input = g.concat(&[&normalized, &language_expanded], 2);
        let hidden_out = g.linear(&fusion_input, w0_i, Some(b0));
        let relu = g.op("Relu", &[hidden_out], vec![]);
        let delta = g.linear(&relu, w3_i, Some(b3));
        g.add(&normalized, &delta)
    } else {
        normalized
    };

    g.op_to(
        "Transpose",
        &[&fused],
        "encoded",
        vec![ints_attr("perm", vec![0, 2, 1])],
    );
    g.op_to("Identity", &[feature_lengths], "encoded_lengths", vec![]);
    g.op_to("Add", &[position, feature_lengths], "next_position", vec![]);
    let cv_sum = g.add(cache_valid, feature_lengths);
    let cv_min = g.i64_const(0);
    let cv_max = g.i64_const(left_context as i64);
    g.op_to(
        "Clip",
        &[&cv_sum, cv_min, cv_max],
        "next_cache_valid",
        vec![],
    );

    g.write(onnx_path, Some(writer), 17, 8)
        .with_context(|| format!("cannot write encoder step graph {}", onnx_path.display()))?;

    Ok(EncoderInfo {
        state_shapes,
        encoder_dim: dim0,
    })
}

#[allow(clippy::too_many_arguments)]
fn attention_context(
    g: &mut GraphBuilder,
    history_q: &str,
    frames_stage: &str,
    range_stage: &str,
    valid_stage: &str,
    chunk_scalar: &str,
    position_scalar: &str,
    cache_valid_scalar: &str,
    ds: usize,
    cache_len: usize,
    window: (i32, i32),
) -> &'static str {
    let _ = frames_stage;
    let t_hist = g.dim_of(history_q, 1);
    let range_hist = range_limit(g, &t_hist);
    let ds_c = g.i64_const(ds as i64);
    let n_past = g.i64_const(cache_len as i64);
    let n_past_ds = g.i64_const((cache_len * ds) as i64);
    let qpos_frame = g.mul(range_stage, ds_c);
    let qpos = g.add(&qpos_frame, position_scalar);
    let kpos_frame = g.mul(&range_hist, ds_c);
    let kpos_base = g.sub(position_scalar, n_past_ds);
    let kpos = g.add(&kpos_frame, &kpos_base);
    let qcol = g.unsqueeze(&qpos, &[1]);
    let krow = g.unsqueeze(&kpos, &[0]);
    let q_chunk = g.div(&qcol, chunk_scalar);
    let k_chunk = g.div(&krow, chunk_scalar);
    let base = g.op("Equal", &[&q_chunk, &k_chunk], vec![]);
    let allowed = {
        let (left, right) = window;
        if left < 0 && right < 0 {
            base
        } else {
            let lower = if left >= 0 {
                let l = g.i64_const(left as i64);
                let bound = g.sub(&qcol, l);
                g.op("GreaterOrEqual", &[&krow, &bound], vec![])
            } else {
                g.op("GreaterOrEqual", &[&krow, &krow], vec![])
            };
            let upper = if right >= 0 {
                let r = g.i64_const(right as i64);
                let bound = g.add(&qcol, r);
                g.op("LessOrEqual", &[&krow, &bound], vec![])
            } else {
                g.op("LessOrEqual", &[&krow, &krow], vec![])
            };
            let window_rule = g.op("And", &[&lower, &upper], vec![]);
            g.op("Or", &[&base, &window_rule], vec![])
        }
    };
    let cv_scaled = g.div(cache_valid_scalar, ds_c);
    let threshold = g.sub(&n_past, &cv_scaled);
    let past_range = {
        let start = g.i64_const(0);
        let delta = g.i64_const(1);
        g.op("Range", &[&start, &n_past, &delta], vec![])
    };
    let past_valid = g.op("GreaterOrEqual", &[&past_range, &threshold], vec![]);
    let key_valid = g.concat(&[&past_valid, valid_stage], 0);
    let key_valid_row = g.unsqueeze(&key_valid, &[0]);
    g.op("And", &[&allowed, &key_valid_row], vec![])
}
