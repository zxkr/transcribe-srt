//! Shared speech-recognition core: batch decoding for files, and an in-memory
//! streaming engine for live audio.

pub mod audio;
pub mod catalog;
pub mod download;
pub mod frontend;
pub mod gigaam;
pub mod model;
pub mod pipeline;
pub mod srt;
pub mod streaming;
pub mod vad;
