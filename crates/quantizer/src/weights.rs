//! Access to official safetensors weights by official module path.
//!
//! Official `ai-sage` snapshots store the model under the `model.` prefix
//! (for example `model.encoder.encoder_embed.out.weight`). The helper accepts
//! paths without that prefix and converts any supported storage dtype to f32.

use std::path::Path;

use anyhow::Result;

use crate::safetensors_io::SafetensorsFile;

pub struct Weights {
    file: SafetensorsFile,
    prefix: &'static str,
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn elements(&self) -> usize {
        self.data.len()
    }

    pub fn expect_shape(&self, key: &str, expected: &[usize]) -> Result<&Self> {
        if self.shape != expected {
            anyhow::bail!(
                "tensor {key} has shape {:?}, expected {expected:?}",
                self.shape
            );
        }
        Ok(self)
    }
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            file: SafetensorsFile::open(path)?,
            prefix: "model.",
        })
    }

    pub fn get(&self, key: &str) -> Result<Tensor> {
        let full = format!("{}{}", self.prefix, key);
        let (shape, data) = self.file.tensor_f32_with_shape(&full)?;
        Ok(Tensor { shape, data })
    }

    pub fn has(&self, key: &str) -> bool {
        let full = format!("{}{}", self.prefix, key);
        self.file
            .describe()
            .map(|tensors| tensors.iter().any(|tensor| tensor.name == full))
            .unwrap_or(false)
    }
}

/// Transpose a row-major `[rows, cols]` matrix into `[cols, rows]`.
pub fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(data.len(), rows * cols);
    let mut out = vec![0.0f32; data.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// Scale every element in place.
pub fn scale_in_place(data: &mut [f32], scale: f32) {
    for value in data {
        *value *= scale;
    }
}

/// Scale into a new vector.
pub fn scaled(data: &[f32], scale: f32) -> Vec<f32> {
    data.iter().map(|value| value * scale).collect()
}

/// Concatenate two row-major `[rows, cols]` matrices along the last axis.
pub fn concat_cols(a: &[f32], b: &[f32], rows: usize, cols_a: usize, cols_b: usize) -> Vec<f32> {
    assert_eq!(a.len(), rows * cols_a);
    assert_eq!(b.len(), rows * cols_b);
    let mut out = Vec::with_capacity(rows * (cols_a + cols_b));
    for r in 0..rows {
        out.extend_from_slice(&a[r * cols_a..(r + 1) * cols_a]);
        out.extend_from_slice(&b[r * cols_b..(r + 1) * cols_b]);
    }
    out
}

/// Slice adjacent column blocks `[start, end)` from a `[rows, cols]` matrix.
pub fn slice_cols(data: &[f32], rows: usize, cols: usize, start: usize, end: usize) -> Vec<f32> {
    assert!(end <= cols);
    let width = end - start;
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        out.extend_from_slice(&data[r * cols + start..r * cols + end]);
    }
    out
}
