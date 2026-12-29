//! Small safe wrapper over `onnx-rs` for constructing graphs.
//!
//! `onnx-rs` borrows names and strings from the model (`&'a str`). A one-shot
//! converter can cheaply intern every name for the lifetime of the process, so
//! the builder uses a string pool and exposes `'static` AST nodes. External
//! weight data is streamed into a sidecar file with 4 KB alignment instead of
//! being copied into the protobuf.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use onnx_rs::ast::{
    Attribute, AttributeType, DataLocation, DataType, Dimension, Graph, Model, Node, OpType,
    OperatorSetId, StringStringEntry, TensorProto, TensorShape, TensorShapeDimension,
    TensorTypeProto, TypeProto, TypeValue, ValueInfo,
};

/// Interns strings and byte slices for the process lifetime.
#[derive(Default)]
pub struct StrPool {
    strings: HashMap<String, &'static str>,
}

impl StrPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn s(&mut self, value: &str) -> &'static str {
        if let Some(existing) = self.strings.get(value) {
            return existing;
        }
        let leaked: &'static str = Box::leak(value.to_string().into_boxed_str());
        self.strings.insert(value.to_string(), leaked);
        leaked
    }

    pub fn bytes(&mut self, value: &[u8]) -> &'static [u8] {
        Box::leak(value.to_vec().into_boxed_slice())
    }
}

/// A tensor element type used by the graph builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemType {
    F32,
    I64,
    I32,
    I8,
    U8,
    Bool,
    F16,
}

impl ElemType {
    pub fn onnx(self) -> DataType {
        match self {
            Self::F32 => DataType::Float,
            Self::I64 => DataType::Int64,
            Self::I32 => DataType::Int32,
            Self::I8 => DataType::Int8,
            Self::U8 => DataType::Uint8,
            Self::Bool => DataType::Bool,
            Self::F16 => DataType::Float16,
        }
    }
}

/// A symbolic or fixed dimension.
#[derive(Debug, Clone, Copy)]
pub enum Dim {
    Fixed(i64),
    Dynamic(&'static str),
}

/// Streams large initializers into `<model>.data` with 4 KB alignment.
pub struct ExternalDataWriter {
    path: PathBuf,
    file_name: &'static str,
    writer: BufWriter<File>,
    offset: u64,
}

const ALIGNMENT: u64 = 4096;

impl ExternalDataWriter {
    pub fn create(path: &Path, file_name: &'static str) -> Result<Self> {
        let file = File::create(path)
            .with_context(|| format!("cannot create external data file {}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            file_name,
            writer: BufWriter::new(file),
            offset: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_name(&self) -> &'static str {
        self.file_name
    }

    /// Append raw little-endian bytes, aligning the start to 4 KB. Returns
    /// `(offset, length)`.
    pub fn append(&mut self, bytes: &[u8]) -> Result<(u64, u64)> {
        let aligned = self.offset.div_ceil(ALIGNMENT) * ALIGNMENT;
        let pad = (aligned - self.offset) as usize;
        if pad > 0 {
            self.writer.write_all(&vec![0u8; pad])?;
            self.offset = aligned;
        }
        let start = self.offset;
        self.writer.write_all(bytes)?;
        self.offset += bytes.len() as u64;
        Ok((start, bytes.len() as u64))
    }

    pub fn append_f32(&mut self, values: &[f32]) -> Result<(u64, u64)> {
        let buffer = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        self.append(&buffer)
    }

    pub fn finish(mut self) -> Result<()> {
        self.writer
            .flush()
            .with_context(|| format!("cannot flush {}", self.path.display()))?;
        Ok(())
    }
}

/// Builder for one ONNX graph file.
pub struct GraphBuilder {
    pool: StrPool,
    graph_name: &'static str,
    nodes: Vec<Node<'static>>,
    initializers: Vec<TensorProto<'static>>,
    inputs: Vec<ValueInfo<'static>>,
    outputs: Vec<ValueInfo<'static>>,
    value_info: Vec<ValueInfo<'static>>,
    initializer_names: Vec<&'static str>,
    counter: u64,
}

impl GraphBuilder {
    pub fn new(graph_name: &str) -> Self {
        let mut pool = StrPool::new();
        let graph_name = pool.s(graph_name);
        Self {
            pool,
            graph_name,
            nodes: Vec::new(),
            initializers: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            value_info: Vec::new(),
            initializer_names: Vec::new(),
            counter: 0,
        }
    }

    pub fn pool(&mut self) -> &mut StrPool {
        &mut self.pool
    }

    pub fn name(&mut self, prefix: &str) -> String {
        self.counter += 1;
        format!("{prefix}_{}", self.counter)
    }

    /// Intern a fresh unique value name.
    pub fn fresh(&mut self, prefix: &str) -> &'static str {
        let name = self.name(prefix);
        self.pool.s(&name)
    }

    /// Add an inline f32 scalar constant.
    pub fn f32_const(&mut self, value: f32) -> &'static str {
        let name = self.fresh("f32");
        self.add_f32_initializer(&name, &[], &[value])
    }

    /// Add an inline f32 vector constant.
    pub fn f32_vec(&mut self, dims: &[i64], data: &[f32]) -> &'static str {
        let name = self.fresh("f32");
        self.add_f32_initializer(&name, dims, data)
    }

    /// Add an inline i64 scalar constant.
    pub fn i64_const(&mut self, value: i64) -> &'static str {
        let name = self.fresh("i64");
        self.add_i64_initializer(&name, &[], &[value])
    }

    /// Add an inline i64 vector constant.
    pub fn i64_vec(&mut self, dims: &[i64], data: &[i64]) -> &'static str {
        let name = self.fresh("i64");
        self.add_i64_initializer(&name, dims, data)
    }

    /// Add a node with one fresh output per requested count.
    pub fn op_multi(
        &mut self,
        op_type: &str,
        inputs: &[&str],
        output_count: usize,
        attributes: Vec<Attribute<'static>>,
    ) -> Vec<&'static str> {
        let outputs: Vec<&'static str> = (0..output_count).map(|_| self.fresh(op_type)).collect();
        self.add_node(op_type, "", inputs, &outputs, attributes);
        outputs
    }

    /// Add a node with a single fresh output.
    pub fn op(
        &mut self,
        op_type: &str,
        inputs: &[&str],
        attributes: Vec<Attribute<'static>>,
    ) -> &'static str {
        self.op_multi(op_type, inputs, 1, attributes)[0]
    }

    /// Add a node writing a specific output name (interned for us).
    pub fn op_to(
        &mut self,
        op_type: &str,
        inputs: &[&str],
        output: &str,
        attributes: Vec<Attribute<'static>>,
    ) -> &'static str {
        let output = self.pool.s(output);
        self.add_node(op_type, "", inputs, &[output], attributes);
        output
    }

    pub fn matmul(&mut self, a: &str, b: &str) -> &'static str {
        self.op("MatMul", &[a, b], vec![])
    }

    pub fn add(&mut self, a: &str, b: &str) -> &'static str {
        self.op("Add", &[a, b], vec![])
    }

    pub fn sub(&mut self, a: &str, b: &str) -> &'static str {
        self.op("Sub", &[a, b], vec![])
    }

    pub fn mul(&mut self, a: &str, b: &str) -> &'static str {
        self.op("Mul", &[a, b], vec![])
    }

    pub fn div(&mut self, a: &str, b: &str) -> &'static str {
        self.op("Div", &[a, b], vec![])
    }

    pub fn sigmoid(&mut self, x: &str) -> &'static str {
        self.op("Sigmoid", &[x], vec![])
    }

    /// SiLU / swish activation: `x * sigmoid(x)`.
    pub fn silu(&mut self, x: &str) -> &'static str {
        let s = self.sigmoid(x);
        self.mul(x, s)
    }

    /// Approximation used by `_zap_activation` when the configured activation
    /// is not `SiLU` (`SwishL` / `SwishR`).
    fn swish_approx(&mut self, x: &str, a: f32, b: f32, c: f32, d: f32) -> &'static str {
        let ka = self.f32_const(a);
        let scaled = self.mul(x, ka);
        let kb = self.f32_const(-b);
        let shifted = self.sub(scaled, kb);
        let act = self.silu(shifted);
        let kc = self.f32_const(c);
        let lin = self.mul(x, kc);
        let diff = self.sub(act, lin);
        let kd = self.f32_const(d);
        self.add(diff, kd)
    }

    pub fn zap_activation(&mut self, x: &str, activation: &str, left: bool) -> &'static str {
        if activation.eq_ignore_ascii_case("silu") {
            return self.silu(x);
        }
        if left {
            self.swish_approx(x, 0.639_521_6, -2.087_040_7, 0.021_007_253, 0.230_331_64)
        } else {
            self.swish_approx(x, 0.683_202_86, -0.316_020_01, 0.012_898_006, 0.133_248_58)
        }
    }

    /// `x @ weight_t + bias`, where `weight_t` is already `[in, out]`.
    pub fn linear(&mut self, x: &str, weight_t: &str, bias: Option<&str>) -> &'static str {
        let y = self.matmul(x, weight_t);
        match bias {
            Some(bias) => self.add(y, bias),
            None => y,
        }
    }

    pub fn transpose(&mut self, x: &str, perm: &[i64]) -> &'static str {
        self.op("Transpose", &[x], vec![ints_attr("perm", perm.to_vec())])
    }

    pub fn reshape(&mut self, x: &str, shape: &[i64]) -> &'static str {
        let shape_name = self.i64_vec(&[shape.len() as i64], shape);
        self.op("Reshape", &[x, shape_name], vec![])
    }

    pub fn reshape_dynamic(&mut self, x: &str, shape: &str) -> &'static str {
        self.op("Reshape", &[x, shape], vec![])
    }

    pub fn unsqueeze(&mut self, x: &str, axes: &[i64]) -> &'static str {
        let axes_name = self.i64_vec(&[axes.len() as i64], axes);
        self.op("Unsqueeze", &[x, axes_name], vec![])
    }

    pub fn shape(&mut self, x: &str) -> &'static str {
        self.op("Shape", &[x], vec![])
    }

    /// `Gather(Shape(x), [dim])` as a 0-d i64 scalar.
    pub fn dim_of(&mut self, x: &str, dim: i64) -> &'static str {
        let shape = self.shape(x);
        let index = self.i64_const(dim);
        self.op("Gather", &[shape, index], vec![int_attr("axis", 0)])
    }

    /// Slice with static 1-D int64 start/end/axes tensors.
    pub fn slice_static(
        &mut self,
        x: &str,
        axes: &[i64],
        starts: &[i64],
        ends: &[i64],
    ) -> &'static str {
        let starts = self.i64_vec(&[starts.len() as i64], starts);
        let ends = self.i64_vec(&[ends.len() as i64], ends);
        let axes = self.i64_vec(&[axes.len() as i64], axes);
        self.op("Slice", &[x, starts, ends, axes], vec![])
    }

    /// Slice one axis with static start and a dynamic (scalar i64) end.
    pub fn slice_dynamic_end(
        &mut self,
        x: &str,
        axis: i64,
        start: i64,
        end_scalar: &str,
    ) -> &'static str {
        let starts = self.i64_vec(&[1], &[start]);
        let ends = self.unsqueeze(end_scalar, &[0]);
        let axes = self.i64_vec(&[1], &[axis]);
        self.op("Slice", &[x, starts, ends, axes], vec![])
    }

    /// `Clip(x, min)` for int64 tensors, clamping the lower bound.
    pub fn clip_min_i64(&mut self, x: &str, min: i64) -> &'static str {
        let min = self.i64_const(min);
        self.op("Clip", &[x, min], vec![])
    }

    /// `Clip(x, min, max)` for float tensors.
    pub fn clip(&mut self, x: &str, min: f32, max: f32) -> &'static str {
        let min = self.f32_const(min);
        let max = self.f32_const(max);
        self.op("Clip", &[x, min, max], vec![])
    }

    pub fn concat(&mut self, inputs: &[&str], axis: i64) -> &'static str {
        self.op("Concat", inputs, vec![int_attr("axis", axis)])
    }

    pub fn add_input(&mut self, name: &str, elem: ElemType, dims: &[Dim]) -> &'static str {
        let name = self.pool.s(name);
        self.inputs.push(value_info(name, elem, dims));
        name
    }

    pub fn add_output(&mut self, name: &str, elem: ElemType, dims: &[Dim]) -> &'static str {
        let name = self.pool.s(name);
        self.outputs.push(value_info(name, elem, dims));
        name
    }

    pub fn add_value_info(&mut self, name: &str, elem: ElemType, dims: &[Dim]) {
        let name = self.pool.s(name);
        self.value_info.push(value_info(name, elem, dims));
    }

    pub fn add_f32_initializer(&mut self, name: &str, dims: &[i64], data: &[f32]) -> &'static str {
        let name = self.pool.s(name);
        self.initializers
            .push(TensorProto::from_f32(name, dims.to_vec(), data.to_vec()));
        self.initializer_names.push(name);
        name
    }

    pub fn add_i64_initializer(&mut self, name: &str, dims: &[i64], data: &[i64]) -> &'static str {
        let name = self.pool.s(name);
        self.initializers
            .push(TensorProto::from_i64(name, dims.to_vec(), data.to_vec()));
        self.initializer_names.push(name);
        name
    }

    pub fn add_i32_initializer(&mut self, name: &str, dims: &[i64], data: &[i32]) -> &'static str {
        let name = self.pool.s(name);
        self.initializers
            .push(TensorProto::from_i32(name, dims.to_vec(), data.to_vec()));
        self.initializer_names.push(name);
        name
    }

    /// Add a float initializer whose data lives in `<graph>.onnx.data`.
    pub fn add_external_f32_initializer(
        &mut self,
        name: &str,
        dims: &[i64],
        data: &[f32],
        writer: &mut ExternalDataWriter,
    ) -> Result<&'static str> {
        let (offset, length) = writer.append_f32(data)?;
        self.add_external_initializer(name, dims, DataType::Float, writer, offset, length)
    }

    /// Add an initializer from raw little-endian bytes in the sidecar file.
    pub fn add_external_raw_initializer(
        &mut self,
        name: &str,
        dims: &[i64],
        data_type: DataType,
        bytes: &[u8],
        writer: &mut ExternalDataWriter,
    ) -> Result<&'static str> {
        let (offset, length) = writer.append(bytes)?;
        self.add_external_initializer(name, dims, data_type, writer, offset, length)
    }

    fn add_external_initializer(
        &mut self,
        name: &str,
        dims: &[i64],
        data_type: DataType,
        writer: &ExternalDataWriter,
        offset: u64,
        length: u64,
    ) -> Result<&'static str> {
        let name = self.pool.s(name);
        let location_key = self.pool.s("location");
        let location_value = writer.file_name();
        let offset_key = self.pool.s("offset");
        let offset_value = self.pool.s(&offset.to_string());
        let length_key = self.pool.s("length");
        let length_value = self.pool.s(&length.to_string());
        let empty = self.pool.bytes(&[]);
        let tensor = TensorProto::from_raw(name, dims.to_vec(), data_type, empty)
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
            ]);
        self.initializers.push(tensor);
        self.initializer_names.push(name);
        Ok(name)
    }

    pub fn initializer(&mut self, name: &str) -> Option<TensorProto<'static>> {
        let interned = self.pool.s(name);
        self.initializers
            .iter()
            .find(|tensor| tensor.name() == interned)
            .cloned()
    }

    pub fn add_node(
        &mut self,
        op_type: &str,
        domain: &str,
        inputs: &[&str],
        outputs: &[&str],
        attributes: Vec<Attribute<'static>>,
    ) {
        let op = self.pool.s(op_type);
        let domain = self.pool.s(domain);
        let inputs = inputs.iter().map(|s| self.pool.s(s)).collect();
        let outputs = outputs.iter().map(|s| self.pool.s(s)).collect();
        self.nodes.push(Node {
            input: inputs,
            output: outputs,
            op_type: OpType::from(op),
            domain,
            attribute: attributes,
            ..Default::default()
        });
    }

    /// Encode the graph and write it (plus finalize any external data writer).
    pub fn write(
        self,
        onnx_path: &Path,
        external: Option<ExternalDataWriter>,
        opset: i64,
        ir_version: i64,
    ) -> Result<()> {
        if let Some(writer) = external {
            let expected = onnx_path
                .file_name()
                .map(|name| format!("{}.data", name.to_string_lossy()))
                .unwrap_or_default();
            if writer.file_name() != expected {
                // The caller passes the exact expected name; keep this invariant explicit.
                bail!(
                    "external data file name {:?} does not match expected {expected:?}",
                    writer.file_name()
                );
            }
            writer.finish()?;
        }
        let graph = Graph {
            node: self.nodes,
            name: self.graph_name,
            initializer: self.initializers,
            input: self.inputs,
            output: self.outputs,
            value_info: self.value_info,
            ..Default::default()
        };
        let model = Model {
            ir_version,
            opset_import: vec![
                OperatorSetId {
                    domain: "",
                    version: opset,
                },
                OperatorSetId {
                    domain: "com.microsoft",
                    version: 1,
                },
            ],
            producer_name: "transcribe-srt-quantizer",
            producer_version: env!("CARGO_PKG_VERSION"),
            graph: Some(graph),
            ..Default::default()
        };
        let bytes = onnx_rs::encode(&model);
        let partial = onnx_path.with_extension("onnx.partial");
        std::fs::write(&partial, bytes)
            .with_context(|| format!("cannot write {}", partial.display()))?;
        std::fs::rename(&partial, onnx_path)
            .with_context(|| format!("cannot move {} into place", partial.display()))?;
        Ok(())
    }
}

fn value_info(name: &'static str, elem: ElemType, dims: &[Dim]) -> ValueInfo<'static> {
    let shape = TensorShape {
        dim: dims
            .iter()
            .map(|dim| TensorShapeDimension {
                value: match dim {
                    Dim::Fixed(value) => Dimension::Value(*value),
                    Dim::Dynamic(name) => Dimension::Param(name),
                },
                denotation: "",
            })
            .collect(),
    };
    ValueInfo {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TensorTypeProto {
                elem_type: elem.onnx(),
                shape: Some(shape),
            })),
            denotation: "",
        }),
        ..Default::default()
    }
}

pub fn int_attr(name: &'static str, value: i64) -> Attribute<'static> {
    Attribute {
        name,
        r#type: AttributeType::Int,
        i: value,
        ..Default::default()
    }
}

pub fn ints_attr(name: &'static str, values: Vec<i64>) -> Attribute<'static> {
    Attribute {
        name,
        r#type: AttributeType::Ints,
        ints: values,
        ..Default::default()
    }
}

pub fn float_attr(name: &'static str, value: f32) -> Attribute<'static> {
    Attribute {
        name,
        r#type: AttributeType::Float,
        f: value,
        ..Default::default()
    }
}

pub fn floats_attr(name: &'static str, values: Vec<f32>) -> Attribute<'static> {
    Attribute {
        name,
        r#type: AttributeType::Floats,
        floats: values,
        ..Default::default()
    }
}

pub fn string_attr(name: &'static str, value: &'static [u8]) -> Attribute<'static> {
    Attribute {
        name,
        r#type: AttributeType::String,
        s: value,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_roundtrips_and_has_external_data() {
        let dir = tempfile::tempdir().unwrap();
        let onnx_path = dir.path().join("tiny.onnx");
        let sidecar_name = "tiny.onnx.data";
        let mut builder = GraphBuilder::new("tiny");
        let x = builder.add_input("x", ElemType::F32, &[Dim::Fixed(1), Dim::Fixed(4)]);
        let w = {
            let mut writer =
                ExternalDataWriter::create(&dir.path().join(sidecar_name), sidecar_name).unwrap();
            let w = builder
                .add_external_f32_initializer("w", &[4, 4], &[1.0; 16], &mut writer)
                .unwrap();
            writer.finish().unwrap();
            w
        };
        let y = builder.add_output("y", ElemType::F32, &[Dim::Fixed(1), Dim::Fixed(4)]);
        builder.add_node("MatMul", "", &[x, w], &[y], vec![]);
        builder.write(&onnx_path, None, 17, 9).unwrap();

        let bytes = std::fs::read(&onnx_path).unwrap();
        let model = onnx_rs::parse(&bytes).unwrap();
        let graph = model.graph.unwrap();
        assert_eq!(graph.node.len(), 1);
        let w = graph.get_initializer("w").unwrap();
        assert_eq!(w.data_location(), DataLocation::External);
        assert_eq!(w.external_data().len(), 3);
        let sidecar = std::fs::read(dir.path().join(sidecar_name)).unwrap();
        assert_eq!(sidecar.len(), 16 * 4);
    }
}
