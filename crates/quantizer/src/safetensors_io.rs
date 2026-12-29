//! Reading official `model.safetensors` snapshots (F32 / F16 / BF16 → f32).
//!
//! The file is kept as one byte buffer. `safetensors` parses the header on
//! each access, so callers can iterate tensors one at a time without holding
//! decoded copies of the whole model. (A future revision can swap the buffer
//! for a safe whole-file mapping if memory becomes the limit.)

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use safetensors::SafeTensors;
use safetensors::tensor::Dtype;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
}

pub struct SafetensorsFile {
    data: Vec<u8>,
    path: std::path::PathBuf,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let data = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        // Validates the header up front so later accessors cannot fail on syntax.
        let count = SafeTensors::deserialize(&data)
            .with_context(|| format!("{} is not a valid safetensors file", path.display()))?
            .len();
        if count == 0 {
            bail!("{} contains no tensors", path.display());
        }
        Ok(Self {
            data,
            path: path.to_path_buf(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn len(&self) -> usize {
        self.view().map(|view| view.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn describe(&self) -> Result<Vec<TensorInfo>> {
        let view = self.view()?;
        let mut tensors = view
            .tensors()
            .into_iter()
            .map(|(name, tensor)| TensorInfo {
                name,
                dtype: format!("{:?}", tensor.dtype()),
                shape: tensor.shape().to_vec(),
            })
            .collect::<Vec<_>>();
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(tensors)
    }

    /// Decode one tensor to f32. Supports F32, F16 and BF16 storage.
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.tensor_f32_with_shape(name)?.1)
    }

    /// Decode one tensor to f32 and return its declared shape.
    pub fn tensor_f32_with_shape(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let view = self.view()?;
        let tensor = view
            .tensor(name)
            .with_context(|| format!("{} has no tensor named {name:?}", self.path.display()))?;
        let shape = tensor.shape().to_vec();
        let data = decode_f32(name, tensor.dtype(), tensor.data())?;
        let elements = shape.iter().copied().product::<usize>();
        if elements != data.len() {
            bail!(
                "tensor {name:?} declares {} elements ({shape:?}) but stores {}",
                elements,
                data.len()
            );
        }
        Ok((shape, data))
    }

    /// Decode one tensor to raw little-endian bytes without dtype conversion.
    pub fn tensor_raw(&self, name: &str) -> Result<(Vec<usize>, Dtype, Vec<u8>)> {
        let view = self.view()?;
        let tensor = view
            .tensor(name)
            .with_context(|| format!("{} has no tensor named {name:?}", self.path.display()))?;
        Ok((
            tensor.shape().to_vec(),
            tensor.dtype(),
            tensor.data().to_vec(),
        ))
    }

    fn view(&self) -> Result<SafeTensors<'_>> {
        SafeTensors::deserialize(&self.data)
            .with_context(|| format!("{} is not a valid safetensors file", self.path.display()))
    }
}

/// Decode raw little-endian tensor bytes to f32.
pub fn decode_f32(name: &str, dtype: Dtype, data: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => {
            if data.len() % 4 != 0 {
                bail!(
                    "tensor {name:?} has {} bytes, not a multiple of 4",
                    data.len()
                );
            }
            Ok(data
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4 bytes")))
                .collect())
        }
        Dtype::F16 => {
            if data.len() % 2 != 0 {
                bail!(
                    "tensor {name:?} has {} bytes, not a multiple of 2",
                    data.len()
                );
            }
            Ok(data
                .chunks_exact(2)
                .map(|chunk| {
                    let bits = u16::from_le_bytes(chunk.try_into().expect("2 bytes"));
                    f32::from(f16::from_bits(bits))
                })
                .collect())
        }
        Dtype::BF16 => {
            if data.len() % 2 != 0 {
                bail!(
                    "tensor {name:?} has {} bytes, not a multiple of 2",
                    data.len()
                );
            }
            Ok(data
                .chunks_exact(2)
                .map(|chunk| {
                    let bits = u16::from_le_bytes(chunk.try_into().expect("2 bytes"));
                    f32::from(bf16::from_bits(bits))
                })
                .collect())
        }
        other => {
            bail!("tensor {name:?} has unsupported dtype {other:?} (expected F32, F16 or BF16)")
        }
    }
}

/// Parse a comma-separated integer tuple, as used in GigaAM configs.
pub fn parse_tuple<T: std::str::FromStr>(text: &str) -> Result<Vec<T>>
where
    T::Err: std::fmt::Display,
{
    text.split(',')
        .map(|part| {
            part.trim()
                .parse::<T>()
                .map_err(|error| anyhow::anyhow!("invalid tuple entry {part:?}: {error}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::serialize;
    use safetensors::tensor::TensorView;
    use std::collections::HashMap;

    fn write_fixture(dir: &Path) -> std::path::PathBuf {
        let f32_values: Vec<u8> = [1.0f32, -2.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f16_values: Vec<u8> = [f16::from_f32(1.5).to_bits(), f16::from_f32(-0.25).to_bits()]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16_values: Vec<u8> = [bf16::from_f32(2.0).to_bits()]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut tensors = HashMap::new();
        tensors.insert(
            "f32".to_string(),
            TensorView::new(Dtype::F32, vec![2], &f32_values).unwrap(),
        );
        tensors.insert(
            "f16".to_string(),
            TensorView::new(Dtype::F16, vec![2], &f16_values).unwrap(),
        );
        tensors.insert(
            "bf16".to_string(),
            TensorView::new(Dtype::BF16, vec![1], &bf16_values).unwrap(),
        );
        let bytes = serialize(tensors, None).unwrap();
        let path = dir.join("model.safetensors");
        fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn decodes_supported_dtypes() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_fixture(dir.path());
        let file = SafetensorsFile::open(&path).unwrap();
        assert_eq!(file.tensor_f32("f32").unwrap(), vec![1.0, -2.5]);
        assert_eq!(file.tensor_f32("f16").unwrap(), vec![1.5, -0.25]);
        assert_eq!(file.tensor_f32("bf16").unwrap(), vec![2.0]);
        let names = file
            .describe()
            .unwrap()
            .into_iter()
            .map(|t| t.name)
            .collect::<Vec<_>>();
        assert_eq!(names, vec!["bf16", "f16", "f32"]);
    }
}
