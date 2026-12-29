//! In-memory streaming GigaAM-v4 recognition.
//!
//! The streaming path is intentionally separate from the batch
//! [`crate::gigaam::GigaAmEngine`]: streaming needs a dynamic-context ONNX
//! export that carries encoder caches, which the batch graphs do not have.

pub mod endpoint;
pub mod engine;
pub mod manifest;
pub mod mel;
pub mod text;
pub mod vocab;

pub use engine::{StreamingConfig, StreamingGigaAm, StreamingOutput};
