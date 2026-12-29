//! ONNX graph quantization for the GigaAM encoder step graph.
//!
//! - INT8 QOperator (default): rewrites `MatMul` (and optionally `Conv`) with
//!   constant FP32 weights into
//!   `DynamicQuantizeLinear -> MatMulInteger/ConvInteger -> Cast -> Mul`
//!   (+ the original bias `Add` for Conv), using per-output-channel symmetric
//!   INT8 weights and a scalar int8 weight zero point. Weights below
//!   `min_elements` (default 1024) are left in FP32. Shared weights and shared
//!   activation quantization are deduplicated.
//! - INT4 (experimental, opt-in): rewrites `MatMul` into
//!   `com.microsoft.MatMulNBits` with 4-bit block-wise symmetric weights
//!   (`block_size` 32/128, per-block scales, symmetric zero point 8 omitted
//!   so ORT uses its packed fast path), `accuracy_level` configurable,
//!   default opset raised to 21. Requires an
//!   ORT CPU build with AVX2 support; not the default.
//!
//! Graph inputs/outputs (names, shapes, dtypes), unrelated nodes and
//! initializers are preserved. Input external data is read from its sidecar
//! and re-emitted into a new `<output>.data` sidecar; outputs are written to
//! `.partial` files and renamed into place only after everything succeeds.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use onnx_rs::ast::{
    Attribute, AttributeType, DataLocation, DataType, Graph, Model, Node, OpType,
    StringStringEntry, TensorProto,
};

use crate::onnx::{ExternalDataWriter, StrPool};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    Int8,
    Int4,
}

impl QuantScheme {
    pub fn parse(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "int8" | "qoperator" => Ok(Self::Int8),
            "int4" | "matmulnbits" => Ok(Self::Int4),
            other => bail!("unsupported quantization scheme {other:?} (expected int8 or int4)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Int8 => "int8",
            Self::Int4 => "int4",
        }
    }
}

#[derive(Debug, Clone)]
pub struct QuantizeOptions {
    pub scheme: QuantScheme,
    /// Minimum number of weight elements before a weight is quantized.
    pub min_elements: usize,
    /// Also quantize `Conv` nodes (INT8 only).
    pub quantize_conv: bool,
    /// INT4 block size along K (power of two >= 16; 32 or 128 recommended).
    pub block_size: usize,
    /// `com.microsoft.MatMulNBits` accuracy_level attribute.
    pub accuracy_level: i64,
    /// Explicit target opset; raised automatically when needed.
    pub opset: Option<i64>,
    /// Refuse to replace an existing output file.
    pub overwrite: bool,
}

impl Default for QuantizeOptions {
    fn default() -> Self {
        Self {
            scheme: QuantScheme::Int8,
            min_elements: 1024,
            quantize_conv: false,
            block_size: 128,
            accuracy_level: 0,
            opset: None,
            overwrite: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct QuantizeReport {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub scheme: QuantScheme,
    pub quantized_matmul: usize,
    pub quantized_conv: usize,
    pub skipped_matmul: usize,
    pub quantized_weight_initializers: usize,
    pub dropped_initializers: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub sidecar_bytes: u64,
}

fn external_entry<'a>(tensor: &TensorProto<'a>, key: &str) -> Option<&'a str> {
    tensor
        .external_data()
        .iter()
        .find(|entry| entry.key == key)
        .map(|entry| entry.value)
}

fn initializer_external_bytes(tensor: &TensorProto<'_>, model_dir: &Path) -> Result<Vec<u8>> {
    let location = external_entry(tensor, "location")
        .with_context(|| format!("external initializer {} has no location", tensor.name()))?;
    let path = model_dir.join(location);
    let mut file = File::open(&path).with_context(|| {
        format!(
            "cannot read external data file {} (referenced as {location:?})",
            path.display()
        )
    })?;
    let file_len = file
        .metadata()
        .with_context(|| format!("cannot stat external data file {}", path.display()))?
        .len();
    let offset = external_entry(tensor, "offset")
        .map(|value| value.parse::<usize>())
        .transpose()
        .context("invalid external_data offset")?
        .unwrap_or(0);
    let length = match external_entry(tensor, "length") {
        Some(value) => value
            .parse::<usize>()
            .context("invalid external_data length")?,
        None => (file_len as usize)
            .checked_sub(offset)
            .context("external_data offset is beyond the sidecar")?,
    };
    let end = offset
        .checked_add(length)
        .filter(|&end| end <= file_len as usize)
        .with_context(|| {
            format!(
                "external initializer {} refers to bytes {offset}..{} of {location} (size {file_len})",
                tensor.name(),
                offset.saturating_add(length),
            )
        })?;
    // Read only this tensor's slice instead of holding the whole (multi-GB)
    // sidecar in memory.
    let mut buffer = vec![0u8; end - offset];
    file.seek(SeekFrom::Start(offset as u64))
        .with_context(|| format!("cannot seek in external data file {}", path.display()))?;
    file.read_exact(&mut buffer)
        .with_context(|| format!("cannot read external data file {}", path.display()))?;
    Ok(buffer)
}

fn f32_values(tensor: &TensorProto<'_>, model_dir: &Path) -> Result<Option<Vec<f32>>> {
    if tensor.data_type() != DataType::Float {
        return Ok(None);
    }
    match tensor.data_location() {
        DataLocation::Default => {
            let Some(values) = tensor.as_f32() else {
                bail!("FP32 initializer {} has no data", tensor.name());
            };
            Ok(Some(values.into_owned()))
        }
        DataLocation::External => {
            let raw = initializer_external_bytes(tensor, model_dir)?;
            if raw.len() % 4 != 0 {
                bail!(
                    "external FP32 initializer {} has {} bytes (not a multiple of 4)",
                    tensor.name(),
                    raw.len()
                );
            }
            Ok(Some(
                raw.chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4 bytes")))
                    .collect(),
            ))
        }
    }
}

fn element_count(dims: &[i64]) -> Result<usize> {
    let mut count: usize = 1;
    for &dim in dims {
        if dim < 0 {
            bail!("negative dimension in static initializer shape {dims:?}");
        }
        count = count
            .checked_mul(dim as usize)
            .context("initializer element count overflow")?;
    }
    Ok(count)
}

struct BuildCtx<'a> {
    pool: StrPool,
    nodes: Vec<Node<'a>>,
    new_initializers: Vec<TensorProto<'a>>,
    writer: Option<ExternalDataWriter>,
    sidecar_partial: PathBuf,
    sidecar_final: PathBuf,
    sidecar_name: &'static str,
    inline_limit: usize,
    counter: u64,
    used_names: HashSet<String>,
}

impl<'a> BuildCtx<'a> {
    fn new(output_path: &Path, used_names: HashSet<String>) -> Self {
        let file_name = output_path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| "graph.onnx".to_string());
        let sidecar_name: &'static str = Box::leak(format!("{file_name}.data").into_boxed_str());
        let sidecar_final = output_path.with_file_name(sidecar_name);
        let sidecar_partial = output_path.with_file_name(format!("{file_name}.data.partial"));
        Self {
            pool: StrPool::new(),
            nodes: Vec::new(),
            new_initializers: Vec::new(),
            writer: None,
            sidecar_partial,
            sidecar_final,
            sidecar_name,
            inline_limit: 4096,
            counter: 0,
            used_names,
        }
    }

    fn intern(&mut self, value: &str) -> &'a str {
        let interned: &'static str = self.pool.s(value);
        interned
    }

    fn fresh(&mut self, tag: &str) -> &'a str {
        loop {
            self.counter += 1;
            let candidate = format!("quant_{tag}_{}", self.counter);
            if !self.used_names.contains(&candidate) {
                self.used_names.insert(candidate.clone());
                return self.intern(&candidate);
            }
        }
    }

    fn i64_attr(&mut self, name: &str, value: i64) -> Attribute<'a> {
        let name = self.intern(name);
        Attribute {
            name,
            r#type: AttributeType::Int,
            i: value,
            ..Default::default()
        }
    }

    fn ensure_writer(&mut self) -> Result<&mut ExternalDataWriter> {
        if self.writer.is_none() {
            if let Some(parent) = self.sidecar_partial.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).ok();
            }
            let writer = ExternalDataWriter::create(&self.sidecar_partial, self.sidecar_name)?;
            self.writer = Some(writer);
        }
        Ok(self.writer.as_mut().expect("writer was just created"))
    }

    fn external_tensor(
        &mut self,
        name: &'a str,
        dims: &[i64],
        dtype: DataType,
        bytes: &[u8],
    ) -> Result<TensorProto<'a>> {
        let (offset, length) = {
            let writer = self.ensure_writer()?;
            writer.append(bytes)?
        };
        let location_value = self.sidecar_name;
        let location_key = self.intern("location");
        let offset_key = self.intern("offset");
        let offset_value = self.intern(&offset.to_string());
        let length_key = self.intern("length");
        let length_value = self.intern(&length.to_string());
        let empty: &'a [u8] = &[];
        Ok(TensorProto::from_raw(name, dims.to_vec(), dtype, empty)
            .with_data_location(DataLocation::External)
            .with_external_data(vec![
                StringStringEntry {
                    key: location_key,
                    value: location_value,
                },
                StringStringEntry {
                    key: offset_key,
                    value: offset_value,
                },
                StringStringEntry {
                    key: length_key,
                    value: length_value,
                },
            ]))
    }

    fn add_initializer(
        &mut self,
        tag: &str,
        dims: &[i64],
        dtype: DataType,
        bytes: &[u8],
    ) -> Result<&'a str> {
        let name = self.fresh(tag);
        if bytes.len() > self.inline_limit {
            let tensor = self.external_tensor(name, dims, dtype, bytes)?;
            self.new_initializers.push(tensor);
        } else {
            let leaked: &'static [u8] = Box::leak(bytes.to_vec().into_boxed_slice());
            let tensor = TensorProto::from_raw(name, dims.to_vec(), dtype, leaked);
            self.new_initializers.push(tensor);
        }
        Ok(name)
    }

    fn add_f32_initializer(&mut self, tag: &str, dims: &[i64], values: &[f32]) -> Result<&'a str> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.add_initializer(tag, dims, DataType::Float, &bytes)
    }

    fn add_node(
        &mut self,
        op_type: &str,
        domain: &str,
        inputs: &[&'a str],
        outputs: &[&'a str],
        attributes: Vec<Attribute<'a>>,
    ) {
        let op_type = self.intern(op_type);
        let domain = self.intern(domain);
        self.nodes.push(Node {
            input: inputs.to_vec(),
            output: outputs.to_vec(),
            op_type: OpType::from(op_type),
            domain,
            attribute: attributes,
            ..Default::default()
        });
    }
}

fn dynamic_quantize<'a>(
    ctx: &mut BuildCtx<'a>,
    activation_cache: &mut HashMap<String, (&'a str, &'a str, &'a str)>,
    input: &'a str,
) -> (&'a str, &'a str, &'a str) {
    if let Some(existing) = activation_cache.get(input) {
        return *existing;
    }
    let q = ctx.fresh("act_q");
    let scale = ctx.fresh("act_scale");
    let zp = ctx.fresh("act_zp");
    ctx.add_node(
        "DynamicQuantizeLinear",
        "",
        &[input],
        &[q, scale, zp],
        vec![],
    );
    activation_cache.insert(input.to_string(), (q, scale, zp));
    (q, scale, zp)
}

/// Symmetric INT8 quantization along one axis.
/// `axis == 0`: channel is the leading axis (Conv `[M, ...]`).
/// `axis == 1`: channel is the trailing axis (MatMul `[K, N]`).
fn int8_weights(data: &[f32], out_channels: usize, inner: usize, axis: u8) -> (Vec<u8>, Vec<f32>) {
    let mut scales = vec![1.0f32; out_channels];
    let mut q = vec![0u8; data.len()];
    if axis == 0 {
        for channel in 0..out_channels {
            let block = &data[channel * inner..(channel + 1) * inner];
            let max_abs = block.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            scales[channel] = scale;
            for (i, value) in block.iter().enumerate() {
                let qv = (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                q[channel * inner + i] = qv as u8;
            }
        }
    } else {
        for col in 0..out_channels {
            let mut max_abs = 0.0f32;
            for row in 0..inner {
                max_abs = max_abs.max(data[row * out_channels + col].abs());
            }
            scales[col] = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        }
        for row in 0..inner {
            for col in 0..out_channels {
                let index = row * out_channels + col;
                let qv = (data[index] / scales[col])
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i8;
                q[index] = qv as u8;
            }
        }
    }
    (q, scales)
}

/// Block-wise symmetric 4-bit quantization of a `[K, N]` weight.
/// Returns `(packed [N, k_blocks, block_size/2], scales [N, k_blocks],
/// k_blocks, blob_size)`. The symmetric zero point (8) is omitted from the
/// MatMulNBits node so ORT uses its packed zero-point fast path.
fn int4_weights(
    data: &[f32],
    k: usize,
    n: usize,
    block_size: usize,
) -> (Vec<u8>, Vec<f32>, usize, usize) {
    let k_blocks = k.div_ceil(block_size);
    let blob_size = block_size / 2;
    let mut packed = vec![0u8; n * k_blocks * blob_size];
    let mut scales = vec![1.0f32; n * k_blocks];
    for out_channel in 0..n {
        for block in 0..k_blocks {
            let start = block * block_size;
            let end = (start + block_size).min(k);
            let mut max_abs = 0.0f32;
            for k_index in start..end {
                max_abs = max_abs.max(data[k_index * n + out_channel].abs());
            }
            let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
            scales[out_channel * k_blocks + block] = scale;
            let base = (out_channel * k_blocks + block) * blob_size;
            for byte_index in 0..blob_size {
                let k0 = start + byte_index * 2;
                let k1 = k0 + 1;
                let nibble = |k_index: usize| -> u8 {
                    if k_index < k {
                        let value = (data[k_index * n + out_channel] / scale)
                            .round_ties_even()
                            .clamp(-7.0, 7.0) as i32;
                        (value + 8) as u8
                    } else {
                        8u8
                    }
                };
                let q0 = nibble(k0);
                let q1 = nibble(k1);
                packed[base + byte_index] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
            }
        }
    }
    (packed, scales, k_blocks, blob_size)
}

fn conv_attributes<'a>(ctx: &mut BuildCtx<'a>, node: &Node<'a>) -> Vec<Attribute<'a>> {
    const ALLOWED: [&str; 6] = [
        "auto_pad",
        "dilations",
        "group",
        "kernel_shape",
        "pads",
        "strides",
    ];
    node.attribute
        .iter()
        .filter(|attr| ALLOWED.contains(&attr.name))
        .map(|attr| {
            let name = ctx.intern(attr.name);
            let mut cloned = attr.clone();
            cloned.name = name;
            cloned
        })
        .collect()
}

struct PartialGuard {
    onnx_partial: PathBuf,
    sidecar_partial: PathBuf,
    armed: bool,
}

impl Drop for PartialGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.onnx_partial);
            let _ = fs::remove_file(&self.sidecar_partial);
        }
    }
}

pub fn quantize_onnx(
    input_path: &Path,
    output_path: &Path,
    options: &QuantizeOptions,
) -> Result<QuantizeReport> {
    if options.scheme == QuantScheme::Int4 {
        if options.block_size < 16
            || !options.block_size.is_power_of_two()
            || options.block_size % 2 != 0
        {
            bail!(
                "MatMulNBits block_size must be a power of two >= 16, got {}",
                options.block_size
            );
        }
    }
    if !options.overwrite && output_path.exists() {
        bail!("output {} already exists", output_path.display());
    }
    let input_bytes = fs::read(input_path)
        .with_context(|| format!("cannot read ONNX graph {}", input_path.display()))?;
    let input_file_len = input_bytes.len() as u64;
    let mut model: Model<'_> =
        onnx_rs::parse(&input_bytes).context("input is not a valid ONNX model")?;
    let mut graph: Graph<'_> = model.graph.take().context("ONNX model has no graph")?;
    let model_dir = input_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let mut initializers = std::mem::take(&mut graph.initializer);
    let initializer_index: HashMap<String, usize> = initializers
        .iter()
        .enumerate()
        .map(|(index, tensor)| (tensor.name().to_string(), index))
        .collect();
    let initializer_dims: HashMap<String, Vec<i64>> = initializers
        .iter()
        .map(|tensor| (tensor.name().to_string(), tensor.dims().to_vec()))
        .collect();
    let initializer_dtype: HashMap<String, DataType> = initializers
        .iter()
        .map(|tensor| (tensor.name().to_string(), tensor.data_type()))
        .collect();

    let mut used_names: HashSet<String> = HashSet::new();
    for tensor in &initializers {
        used_names.insert(tensor.name().to_string());
    }
    for input in &graph.input {
        used_names.insert(input.name.to_string());
    }
    for output in &graph.output {
        used_names.insert(output.name.to_string());
    }
    for node in &graph.node {
        used_names.insert(node.name.to_string());
        for name in node.input.iter().chain(node.output.iter()) {
            if !name.is_empty() {
                used_names.insert((*name).to_string());
            }
        }
    }

    let output_file_name = output_path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "graph.onnx".to_string());
    let onnx_partial_guard = output_path.with_file_name(format!("{output_file_name}.partial"));
    let sidecar_partial_guard =
        output_path.with_file_name(format!("{output_file_name}.data.partial"));
    let mut partial_guard = PartialGuard {
        onnx_partial: onnx_partial_guard.clone(),
        sidecar_partial: sidecar_partial_guard.clone(),
        armed: true,
    };
    let mut ctx = BuildCtx::new(output_path, used_names);
    let mut activation_cache: HashMap<String, (&str, &str, &str)> = HashMap::new();
    let mut weight_i8_cache: HashMap<String, (&str, &str)> = HashMap::new();
    let mut weight_i4_cache: HashMap<String, (&str, &str)> = HashMap::new();
    let mut weight_quantized_names: HashSet<String> = HashSet::new();
    let mut weight_zero_i8: Option<&str> = None;
    let mut quantized_matmul = 0usize;
    let mut quantized_conv = 0usize;
    let mut skipped_matmul = 0usize;
    let mut dropped_initializers = 0usize;

    let original_nodes = std::mem::take(&mut graph.node);
    for node in original_nodes {
        let is_matmul = matches!(node.op_type, OpType::MatMul);
        let is_conv = matches!(node.op_type, OpType::Conv);

        if is_matmul {
            let a_input = node.input[0];
            let weight_name = node.input.get(1).copied().unwrap_or("");
            let output = node.output[0];
            let weight_ok = initializer_index.contains_key(weight_name)
                && initializer_dtype.get(weight_name) == Some(&DataType::Float);
            let elements = initializer_dims
                .get(weight_name)
                .map(|dims| element_count(dims).unwrap_or(0))
                .unwrap_or(0);
            let dims = initializer_dims
                .get(weight_name)
                .cloned()
                .unwrap_or_default();
            if !weight_ok || elements < options.min_elements || dims.len() != 2 {
                skipped_matmul += 1;
                ctx.nodes.push(node);
                continue;
            }
            let (k, n) = (dims[0] as usize, dims[1] as usize);
            let weight_key = weight_name.to_string();
            let weight_tensor = &initializers[initializer_index[weight_name]];

            match options.scheme {
                QuantScheme::Int8 => {
                    let pair = if let Some(found) = weight_i8_cache.get(&weight_key) {
                        *found
                    } else {
                        let Some(values) = f32_values(weight_tensor, &model_dir)? else {
                            skipped_matmul += 1;
                            ctx.nodes.push(node);
                            continue;
                        };
                        if values.len() != k * n {
                            bail!(
                                "weight {weight_key} has {} values but shape [{k}, {n}]",
                                values.len()
                            );
                        }
                        let (q_bytes, scales) = int8_weights(&values, n, k, 1);
                        let w_q = ctx.add_initializer(
                            "matmul_w_i8",
                            &[k as i64, n as i64],
                            DataType::Int8,
                            &q_bytes,
                        )?;
                        let w_scale =
                            ctx.add_f32_initializer("matmul_w_scale", &[n as i64], &scales)?;
                        weight_i8_cache.insert(weight_key.clone(), (w_q, w_scale));
                        weight_quantized_names.insert(weight_key);
                        (w_q, w_scale)
                    };
                    let zero_i8 = match weight_zero_i8 {
                        Some(existing) => existing,
                        None => {
                            let created =
                                ctx.add_initializer("matmul_w_zp", &[], DataType::Int8, &[0u8])?;
                            weight_zero_i8 = Some(created);
                            created
                        }
                    };
                    let (act_q, act_scale, act_zp) =
                        dynamic_quantize(&mut ctx, &mut activation_cache, a_input);
                    let product = ctx.fresh("matmul_i32");
                    let casted = ctx.fresh("matmul_f32");
                    let combined_scale = ctx.fresh("matmul_scale");
                    let (w_q, w_scale) = pair;
                    ctx.add_node(
                        "MatMulInteger",
                        "",
                        &[act_q, w_q, act_zp, zero_i8],
                        &[product],
                        vec![],
                    );
                    let cast_attr = ctx.i64_attr("to", 1);
                    ctx.add_node("Cast", "", &[product], &[casted], vec![cast_attr]);
                    ctx.add_node("Mul", "", &[act_scale, w_scale], &[combined_scale], vec![]);
                    ctx.add_node("Mul", "", &[casted, combined_scale], &[output], vec![]);
                    quantized_matmul += 1;
                }
                QuantScheme::Int4 => {
                    let triple = if let Some(found) = weight_i4_cache.get(&weight_key) {
                        *found
                    } else {
                        let Some(values) = f32_values(weight_tensor, &model_dir)? else {
                            skipped_matmul += 1;
                            ctx.nodes.push(node);
                            continue;
                        };
                        if values.len() != k * n {
                            bail!(
                                "weight {weight_key} has {} values but shape [{k}, {n}]",
                                values.len()
                            );
                        }
                        let (packed, scales, k_blocks, blob_size) =
                            int4_weights(&values, k, n, options.block_size);
                        let w_q = ctx.add_initializer(
                            "matmul_w_u4",
                            &[n as i64, k_blocks as i64, blob_size as i64],
                            DataType::Uint8,
                            &packed,
                        )?;
                        let w_scale = ctx.add_f32_initializer(
                            "matmul_w_scale",
                            &[n as i64, k_blocks as i64],
                            &scales,
                        )?;
                        weight_i4_cache.insert(weight_key.clone(), (w_q, w_scale));
                        weight_quantized_names.insert(weight_key);
                        (w_q, w_scale)
                    };
                    let (w_q, w_scale) = triple;
                    let k_attr = ctx.i64_attr("K", k as i64);
                    let n_attr = ctx.i64_attr("N", n as i64);
                    let bits_attr = ctx.i64_attr("bits", 4);
                    let block_attr = ctx.i64_attr("block_size", options.block_size as i64);
                    let acc_attr = ctx.i64_attr("accuracy_level", options.accuracy_level);
                    ctx.add_node(
                        "MatMulNBits",
                        "com.microsoft",
                        &[a_input, w_q, w_scale],
                        &[output],
                        vec![k_attr, n_attr, bits_attr, block_attr, acc_attr],
                    );
                    quantized_matmul += 1;
                }
            }
            continue;
        }

        if is_conv && options.quantize_conv && options.scheme == QuantScheme::Int8 {
            let a_input = node.input[0];
            let weight_name = node.input.get(1).copied().unwrap_or("");
            let output = node.output[0];
            let bias_input = node.input.get(2).copied().filter(|name| !name.is_empty());
            let weight_ok = initializer_index.contains_key(weight_name)
                && initializer_dtype.get(weight_name) == Some(&DataType::Float);
            let elements = initializer_dims
                .get(weight_name)
                .map(|dims| element_count(dims).unwrap_or(0))
                .unwrap_or(0);
            let dims = initializer_dims
                .get(weight_name)
                .cloned()
                .unwrap_or_default();
            if weight_ok && elements >= options.min_elements && !dims.is_empty() {
                let out_channels = dims[0] as usize;
                if out_channels > 0 && elements % out_channels == 0 {
                    let inner = elements / out_channels;
                    let mut scale_dims = vec![1i64, out_channels as i64];
                    for _ in 2..dims.len() {
                        scale_dims.push(1);
                    }
                    let weight_key = weight_name.to_string();
                    let weight_tensor = &initializers[initializer_index[weight_name]];
                    let pair = if let Some(found) = weight_i8_cache.get(&weight_key) {
                        *found
                    } else {
                        let Some(values) = f32_values(weight_tensor, &model_dir)? else {
                            ctx.nodes.push(node);
                            continue;
                        };
                        let (q_bytes, scales) = int8_weights(&values, out_channels, inner, 0);
                        let w_q =
                            ctx.add_initializer("conv_w_i8", &dims, DataType::Int8, &q_bytes)?;
                        let w_scale =
                            ctx.add_f32_initializer("conv_w_scale", &scale_dims, &scales)?;
                        weight_i8_cache.insert(weight_key.clone(), (w_q, w_scale));
                        weight_quantized_names.insert(weight_key);
                        (w_q, w_scale)
                    };
                    let (w_q, w_scale) = pair;
                    let zero_i8 = match weight_zero_i8 {
                        Some(existing) => existing,
                        None => {
                            let created =
                                ctx.add_initializer("conv_w_zp", &[], DataType::Int8, &[0u8])?;
                            weight_zero_i8 = Some(created);
                            created
                        }
                    };
                    let attributes = conv_attributes(&mut ctx, &node);
                    let (act_q, act_scale, act_zp) =
                        dynamic_quantize(&mut ctx, &mut activation_cache, a_input);
                    let product = ctx.fresh("conv_i32");
                    let casted = ctx.fresh("conv_f32");
                    let combined_scale = ctx.fresh("conv_scale");
                    let scaled = if bias_input.is_some() {
                        ctx.fresh("conv_scaled")
                    } else {
                        output
                    };
                    ctx.add_node(
                        "ConvInteger",
                        "",
                        &[act_q, w_q, act_zp, zero_i8],
                        &[product],
                        attributes,
                    );
                    let cast_attr = ctx.i64_attr("to", 1);
                    ctx.add_node("Cast", "", &[product], &[casted], vec![cast_attr]);
                    ctx.add_node("Mul", "", &[act_scale, w_scale], &[combined_scale], vec![]);
                    ctx.add_node("Mul", "", &[casted, combined_scale], &[scaled], vec![]);
                    if let Some(bias) = bias_input {
                        let shape_bytes: Vec<u8> =
                            scale_dims.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let shape_name = ctx.add_initializer(
                            "conv_bias_shape",
                            &[scale_dims.len() as i64],
                            DataType::Int64,
                            &shape_bytes,
                        )?;
                        let bias_reshaped = ctx.fresh("conv_bias");
                        ctx.add_node("Reshape", "", &[bias, shape_name], &[bias_reshaped], vec![]);
                        ctx.add_node("Add", "", &[scaled, bias_reshaped], &[output], vec![]);
                    }
                    quantized_conv += 1;
                    continue;
                }
            }
        }

        ctx.nodes.push(node);
    }

    // Which initializer names remain referenced after rewriting?
    let mut referenced: HashSet<String> = HashSet::new();
    for node in &ctx.nodes {
        for input in &node.input {
            if !input.is_empty() {
                referenced.insert((*input).to_string());
            }
        }
    }
    for input in &graph.input {
        referenced.insert(input.name.to_string());
    }
    for output in &graph.output {
        referenced.insert(output.name.to_string());
    }

    let graph_nodes = std::mem::take(&mut ctx.nodes);
    graph.node = graph_nodes;
    let mut output_initializers: Vec<TensorProto<'_>> = std::mem::take(&mut ctx.new_initializers);

    for tensor in initializers.drain(..) {
        let name = tensor.name().to_string();
        if weight_quantized_names.contains(&name) && !referenced.contains(&name) {
            dropped_initializers += 1;
            continue;
        }
        match tensor.data_location() {
            DataLocation::Default => output_initializers.push(tensor),
            DataLocation::External => {
                let raw = initializer_external_bytes(&tensor, &model_dir)?;
                let name_a = tensor.name();
                let dims = tensor.dims().to_vec();
                let dtype = tensor.data_type();
                if raw.len() > ctx.inline_limit {
                    let reconstructed = ctx.external_tensor(name_a, &dims, dtype, &raw)?;
                    output_initializers.push(reconstructed);
                } else {
                    let leaked: &'static [u8] = Box::leak(raw.into_boxed_slice());
                    output_initializers.push(TensorProto::from_raw(name_a, dims, dtype, leaked));
                }
            }
        }
    }
    graph.initializer = output_initializers;

    let required_opset = match options.scheme {
        QuantScheme::Int8 => 11,
        QuantScheme::Int4 => 21,
    };
    let wanted_opset = options.opset.unwrap_or(required_opset).max(required_opset);
    let mut default_opset_found = false;
    for opset in &mut model.opset_import {
        if opset.domain.is_empty() {
            default_opset_found = true;
            if opset.version < wanted_opset {
                opset.version = wanted_opset;
            }
        }
    }
    if !default_opset_found {
        model.opset_import.push(onnx_rs::ast::OperatorSetId {
            domain: "",
            version: wanted_opset,
        });
    }
    if options.scheme == QuantScheme::Int4
        && !model
            .opset_import
            .iter()
            .any(|opset| opset.domain == "com.microsoft")
    {
        model.opset_import.push(onnx_rs::ast::OperatorSetId {
            domain: "com.microsoft",
            version: 1,
        });
    }
    let effective_opset = model
        .opset_import
        .iter()
        .find(|opset| opset.domain.is_empty())
        .map(|opset| opset.version)
        .unwrap_or(wanted_opset);
    if effective_opset >= 18 {
        // ReduceMean moved `axes` from an attribute to an input in opset 18.
        let mut new_inits = Vec::new();
        for node in &mut graph.node {
            if matches!(node.op_type, OpType::ReduceMean)
                && let Some(position) = node.attribute.iter().position(|attr| attr.name == "axes")
            {
                let attr = node.attribute.remove(position);
                let axes = if !attr.ints.is_empty() {
                    attr.ints.clone()
                } else {
                    vec![attr.i]
                };
                let name = ctx.fresh("reduce_axes");
                let bytes: Vec<u8> = axes.iter().flat_map(|v| v.to_le_bytes()).collect();
                let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
                new_inits.push(TensorProto::from_raw(
                    name,
                    vec![axes.len() as i64],
                    DataType::Int64,
                    leaked,
                ));
                node.input.push(name);
            }
        }
        graph.initializer.extend(new_inits);
    }
    model.producer_name = "transcribe-srt-quantizer";
    model.producer_version = env!("CARGO_PKG_VERSION");
    model.graph = Some(graph);

    let model_bytes = onnx_rs::encode(&model);

    let onnx_partial = partial_guard.onnx_partial.clone();
    let sidecar_final = ctx.sidecar_final.clone();
    let sidecar_partial = ctx.sidecar_partial.clone();
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).ok();
    }

    let sidecar_used = ctx.writer.is_some();
    let write_result = (|| -> Result<()> {
        if let Some(writer) = ctx.writer.take() {
            writer.finish()?;
        }
        {
            let mut file = File::create(&onnx_partial)
                .with_context(|| format!("cannot create {}", onnx_partial.display()))?;
            file.write_all(&model_bytes)?;
            file.flush()?;
        }
        if sidecar_used {
            fs::rename(&sidecar_partial, &sidecar_final)
                .with_context(|| format!("cannot move {} into place", sidecar_final.display()))?;
        }
        fs::rename(&onnx_partial, output_path)
            .with_context(|| format!("cannot move {} into place", output_path.display()))?;
        Ok(())
    })();
    if let Err(error) = write_result {
        return Err(error);
    }
    partial_guard.armed = false;

    let output_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
    let sidecar_bytes = if sidecar_used {
        fs::metadata(&sidecar_final).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    Ok(QuantizeReport {
        input_path: input_path.to_path_buf(),
        output_path: output_path.to_path_buf(),
        scheme: options.scheme,
        quantized_matmul,
        quantized_conv,
        skipped_matmul,
        quantized_weight_initializers: weight_quantized_names.len(),
        dropped_initializers,
        input_bytes: input_file_len,
        output_bytes,
        sidecar_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::{Dim, ElemType, GraphBuilder};
    use ort::value::Tensor;

    fn deterministic(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as u32) as f32 / (u32::MAX as f32) - 0.5
            })
            .collect()
    }

    fn build_matmul(
        path: &Path,
        k: usize,
        n: usize,
        shared_weight: bool,
        external: bool,
        missing_sidecar: bool,
    ) -> Result<()> {
        let dir = path.parent().unwrap();
        let leaked_name: &'static str = Box::leak(
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .to_string()
                .into_boxed_str(),
        );
        let sidecar_name: &'static str = Box::leak(format!("{leaked_name}.data").into_boxed_str());
        let mut g = GraphBuilder::new("mm");
        g.add_input(
            "A",
            ElemType::F32,
            &[Dim::Fixed(1), Dim::Fixed(2), Dim::Fixed(k as i64)],
        );
        let weight_values = deterministic(k * n, 99);
        let weight = if external {
            let sidecar_path = dir.join(sidecar_name);
            let mut writer = ExternalDataWriter::create(&sidecar_path, sidecar_name)?;
            let name = g.add_external_f32_initializer(
                "W",
                &[k as i64, n as i64],
                &weight_values,
                &mut writer,
            )?;
            writer.finish()?;
            if missing_sidecar {
                let _ = fs::remove_file(&sidecar_path);
            }
            name
        } else {
            g.add_f32_initializer("W", &[k as i64, n as i64], &weight_values)
        };
        g.add_output(
            "Y1",
            ElemType::F32,
            &[Dim::Fixed(1), Dim::Fixed(2), Dim::Fixed(n as i64)],
        );
        let y1 = g.op("MatMul", &["A", weight], vec![]);
        g.op_to("Identity", &[y1], "Y1", vec![]);
        if shared_weight {
            g.add_output(
                "Y2",
                ElemType::F32,
                &[Dim::Fixed(1), Dim::Fixed(2), Dim::Fixed(n as i64)],
            );
            let y2 = g.op("MatMul", &["A", weight], vec![]);
            g.op_to("Identity", &[y2], "Y2", vec![]);
        }
        g.write(path, None, 17, 8)
    }

    fn run_single(
        session: &mut ort::session::Session,
        a: &[f32],
        m: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let input =
            Tensor::from_array(([1usize, m, k], a.to_vec())).map_err(|e| anyhow::anyhow!("{e}"))?;
        let inputs: Vec<(String, ort::session::SessionInputValue<'_>)> =
            vec![("A".to_string(), input.into())];
        let outputs = session.run(inputs).context("run failed")?;
        let (_, data) = outputs
            .get("Y1")
            .context("Y1 missing")?
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(data.to_vec())
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn node_has_op(path: &Path, op: &str) -> bool {
        let bytes = fs::read(path).unwrap();
        let model = onnx_rs::parse(&bytes).unwrap();
        let graph = model.graph.unwrap();
        graph.node.iter().any(|node| node.op_type.as_str() == op)
    }

    fn quantized_initializer_count(path: &Path, prefix: &str) -> usize {
        let bytes = fs::read(path).unwrap();
        let model = onnx_rs::parse(&bytes).unwrap();
        let graph = model.graph.unwrap();
        graph
            .initializer
            .iter()
            .filter(|tensor| tensor.name().starts_with(prefix))
            .count()
    }

    #[test]
    fn external_data_roundtrip_and_numeric_accuracy() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("mm_external.onnx");
        let output = dir.path().join("mm_external.int8.onnx");
        build_matmul(&input, 64, 32, false, true, false)?;
        let options = QuantizeOptions {
            min_elements: 0,
            ..QuantizeOptions::default()
        };
        let report = quantize_onnx(&input, &output, &options)?;
        assert_eq!(report.quantized_matmul, 1);
        assert!(
            !input
                .with_file_name("mm_external.onnx.data.partial")
                .exists()
        );
        assert!(
            !output
                .with_file_name("mm_external.int8.onnx.partial")
                .exists()
        );

        let environment = crate::runner::shared_environment()?;
        let mut reference = crate::runner::build_session(&environment, &input, 1)?;
        let mut quantized = crate::runner::build_session(&environment, &output, 1)?;
        let a = deterministic(2 * 64, 1234);
        let reference_values = run_single(&mut reference, &a, 2, 64)?;
        let quantized_values = run_single(&mut quantized, &a, 2, 64)?;
        assert!(
            max_diff(&reference_values, &quantized_values) < 0.25,
            "max diff {}",
            max_diff(&reference_values, &quantized_values)
        );
        Ok(())
    }

    #[test]
    fn shared_weights_are_quantized_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("mm_shared.onnx");
        let output = dir.path().join("mm_shared.int8.onnx");
        build_matmul(&input, 64, 32, true, false, false)?;
        let options = QuantizeOptions {
            min_elements: 0,
            ..QuantizeOptions::default()
        };
        let report = quantize_onnx(&input, &output, &options)?;
        assert_eq!(report.quantized_matmul, 2);
        assert_eq!(report.quantized_weight_initializers, 1);
        assert_eq!(report.dropped_initializers, 1);
        assert_eq!(quantized_initializer_count(&output, "quant_matmul_w_i8"), 1);
        assert_eq!(
            quantized_initializer_count(&output, "quant_matmul_w_scale"),
            1
        );
        Ok(())
    }

    #[test]
    fn min_element_threshold_skips_small_weights() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("mm_small.onnx");
        let output = dir.path().join("mm_small.int8.onnx");
        // 4 x 4 = 16 elements, below the default 1024 threshold.
        build_matmul(&input, 4, 4, false, false, false)?;
        let report = quantize_onnx(&input, &output, &QuantizeOptions::default())?;
        assert_eq!(report.quantized_matmul, 0);
        assert_eq!(report.skipped_matmul, 1);
        assert_eq!(quantized_initializer_count(&output, "quant_"), 0);
        let environment = crate::runner::shared_environment()?;
        let mut reference = crate::runner::build_session(&environment, &input, 1)?;
        let mut untouched = crate::runner::build_session(&environment, &output, 1)?;
        let a = deterministic(2 * 4, 77);
        assert_eq!(
            run_single(&mut reference, &a, 2, 4)?,
            run_single(&mut untouched, &a, 2, 4)?
        );
        Ok(())
    }

    fn build_conv(path: &Path, external: bool) -> Result<()> {
        let leaked_name: &'static str = Box::leak(
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .to_string()
                .into_boxed_str(),
        );
        let sidecar_name: &'static str = Box::leak(format!("{leaked_name}.data").into_boxed_str());
        let mut g = GraphBuilder::new("conv");
        g.add_input(
            "A",
            ElemType::F32,
            &[Dim::Fixed(1), Dim::Fixed(8), Dim::Fixed(16)],
        );
        let weight_values = deterministic(8 * 3, 5);
        let bias_values = deterministic(8, 6);
        let weight = if external {
            let mut writer = ExternalDataWriter::create(
                &path.parent().unwrap().join(sidecar_name),
                sidecar_name,
            )?;
            let name =
                g.add_external_f32_initializer("W", &[8, 1, 3], &weight_values, &mut writer)?;
            writer.finish()?;
            name
        } else {
            g.add_f32_initializer("W", &[8, 1, 3], &weight_values)
        };
        let bias = g.add_f32_initializer("B", &[8], &bias_values);
        g.add_output(
            "Y1",
            ElemType::F32,
            &[Dim::Fixed(1), Dim::Fixed(8), Dim::Fixed(16)],
        );
        let y = g.op(
            "Conv",
            &["A", weight, bias],
            vec![
                crate::onnx::ints_attr("kernel_shape", vec![3]),
                crate::onnx::ints_attr("strides", vec![1]),
                crate::onnx::ints_attr("pads", vec![1, 1]),
                crate::onnx::int_attr("group", 8),
            ],
        );
        g.op_to("Identity", &[y], "Y1", vec![]);
        g.write(path, None, 17, 8)
    }

    fn run_conv(session: &mut ort::session::Session, a: &[f32]) -> Result<Vec<f32>> {
        let input = Tensor::from_array(([1usize, 8usize, 16usize], a.to_vec()))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let inputs: Vec<(String, ort::session::SessionInputValue<'_>)> =
            vec![("A".to_string(), input.into())];
        let outputs = session.run(inputs).context("run failed")?;
        let (_, data) = outputs
            .get("Y1")
            .context("Y1 missing")?
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(data.to_vec())
    }

    #[test]
    fn conv_quantization_can_be_toggled() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("conv.onnx");
        build_conv(&input, false)?;
        let off = dir.path().join("conv.off.onnx");
        let on = dir.path().join("conv.on.onnx");
        let base = QuantizeOptions {
            min_elements: 0,
            ..QuantizeOptions::default()
        };
        let report_off = quantize_onnx(&input, &off, &base)?;
        assert_eq!(report_off.quantized_conv, 0);
        assert!(!node_has_op(&off, "ConvInteger"));
        let with_conv = QuantizeOptions {
            quantize_conv: true,
            ..base.clone()
        };
        let report_on = quantize_onnx(&input, &on, &with_conv)?;
        assert_eq!(report_on.quantized_conv, 1);
        assert!(node_has_op(&on, "ConvInteger"));

        let environment = crate::runner::shared_environment()?;
        let mut reference = crate::runner::build_session(&environment, &input, 1)?;
        let mut quantized = crate::runner::build_session(&environment, &on, 1)?;
        let a = deterministic(8 * 16, 4242);
        let reference_values = run_conv(&mut reference, &a)?;
        let quantized_values = run_conv(&mut quantized, &a)?;
        assert!(max_diff(&reference_values, &quantized_values) < 0.15);
        Ok(())
    }

    #[test]
    fn missing_external_data_fails_atomically() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("broken.onnx");
        let output = dir.path().join("broken.int8.onnx");
        build_matmul(&input, 64, 32, false, true, true)?;
        fs::write(&output, b"sentinel")?;
        let options = QuantizeOptions {
            min_elements: 0,
            ..QuantizeOptions::default()
        };
        let error = quantize_onnx(&input, &output, &options).unwrap_err();
        assert!(format!("{error:#}").contains("external data"));
        assert_eq!(fs::read(&output)?, b"sentinel");
        let leftovers = fs::read_dir(dir.path())?
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().contains("partial"))
            .count();
        assert_eq!(leftovers, 0);
        Ok(())
    }

    #[test]
    fn int4_matmulnbits_packing_matches_reference() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("mm4.onnx");
        let output = dir.path().join("mm4.int4.onnx");
        let k = 64usize;
        let n = 32usize;
        let m = 2usize;
        let mut g = GraphBuilder::new("mm4");
        g.add_input(
            "A",
            ElemType::F32,
            &[Dim::Fixed(1), Dim::Fixed(m as i64), Dim::Fixed(k as i64)],
        );
        let weight_values = deterministic(k * n, 17);
        let weight = g.add_f32_initializer("W", &[k as i64, n as i64], &weight_values);
        g.add_output(
            "Y1",
            ElemType::F32,
            &[Dim::Fixed(1), Dim::Fixed(m as i64), Dim::Fixed(n as i64)],
        );
        let y = g.op("MatMul", &["A", weight], vec![]);
        g.op_to("Identity", &[y], "Y1", vec![]);
        g.write(&input, None, 17, 8)?;

        let options = QuantizeOptions {
            scheme: QuantScheme::Int4,
            min_elements: 0,
            block_size: 32,
            accuracy_level: 0,
            ..QuantizeOptions::default()
        };
        let report = quantize_onnx(&input, &output, &options)?;
        assert_eq!(report.quantized_matmul, 1);
        assert!(node_has_op(&output, "MatMulNBits"));
        let environment = crate::runner::shared_environment()?;
        let mut reference = crate::runner::build_session(&environment, &input, 1)?;
        let mut quantized = crate::runner::build_session(&environment, &output, 1)?;
        let a = deterministic(m * k, 123);
        let reference_values = run_single(&mut reference, &a, m, k)?;
        let quantized_values = run_single(&mut quantized, &a, m, k)?;
        assert!(max_diff(&reference_values, &quantized_values) < 0.25);
        Ok(())
    }
}
