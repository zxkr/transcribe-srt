use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{ArgAction, Parser};

use asr_core::model::{GigaAmDecoder, GigaAmModel};

const AFTER_HELP: &str = "\
Examples:
  transcribe-srt talk.m4a
  transcribe-srt talk.mp4 -o subtitles/talk.srt --quantized
  transcribe-srt multilingual.wav --gigaam-model multilingual-v2 --language ru-en
  transcribe-srt long-interview.flac --no-vad

The CLI reads local batch model bundles only (no model download). By default it looks in
the per-user cache folder; pass -m/--model-dir for any other bundle. Streaming bundles from
the desktop app are not batch-compatible. The GigaAM options below select the current model
family; GigaAM bundle files are *ctc*.onnx (CTC) or *encoder*.onnx + *decoder*.onnx +
*joint*.onnx (RNN-T), plus *vocab*.txt and config.json.";

/// CPU-first speech-to-SRT transcriber.
#[derive(Debug, Parser)]
#[command(
    name = "transcribe-srt",
    version,
    about = "Transcribe audio/video to a timed SRT locally on CPU",
    after_help = AFTER_HELP
)]
pub struct Cli {
    /// Input audio or video file (wav, flac, mp3, ogg, m4a, mp4, mkv, ...).
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// Output .srt path. Defaults to the input path with an .srt extension.
    #[arg(short, long, value_name = "PATH")]
    pub output: Option<PathBuf>,

    /// Directory containing the ONNX model files (bundle type is auto-detected).
    #[arg(short = 'm', long, value_name = "DIR")]
    pub model_dir: Option<PathBuf>,

    /// Model generation used for the default model directory.
    #[arg(long, value_enum, default_value = "v4", value_name = "MODEL")]
    pub gigaam_model: GigaAmModel,

    /// GigaAM decoder head for the default directory; -m bundles are
    /// auto-detected. Multilingual-v2 is always RNN-T.
    #[arg(long, value_enum, default_value = "ctc", value_name = "DECODER")]
    pub gigaam_decoder: GigaAmDecoder,

    /// Language tag for GigaAM-Multilingual-v2 (auto, ru, en, de, ... or ru-en).
    #[arg(long, value_name = "TAG")]
    pub language: Option<String>,

    /// Number of intra-op CPU threads. Defaults to the number of physical cores.
    #[arg(short, long, value_name = "NUM")]
    pub threads: Option<usize>,

    /// Prefer INT8/Q4 model files over FP32 when both are present.
    #[arg(long)]
    pub quantized: bool,

    /// Maximum characters per subtitle line.
    #[arg(long, default_value_t = 42, value_name = "NUM")]
    pub max_line_len: usize,

    /// Maximum lines per subtitle block.
    #[arg(long, default_value_t = 2, value_name = "NUM")]
    pub max_lines: usize,

    /// Enable Silero VAD chunking (the default).
    #[arg(long, action = ArgAction::SetTrue)]
    pub vad: bool,

    /// Disable Silero VAD and use energy-minimum chunking instead.
    #[arg(long, action = ArgAction::SetTrue)]
    pub no_vad: bool,

    /// Print resolved model files, CPU features, and timing details.
    #[arg(long)]
    pub verbose: bool,
}

impl Cli {
    /// Validate user input before doing expensive work.
    pub fn validate(&self) -> Result<()> {
        let metadata = fs::metadata(&self.input)
            .with_context(|| format!("cannot read input file {}", self.input.display()))?;
        if !metadata.is_file() {
            bail!("input is not a regular file: {}", self.input.display());
        }
        if self.max_line_len == 0 {
            bail!("--max-line-len must be greater than zero");
        }
        if self.max_lines == 0 {
            bail!("--max-lines must be greater than zero");
        }
        if let Some(threads) = self.threads
            && threads == 0
        {
            bail!("--threads must be greater than zero");
        }
        if self.vad && self.no_vad {
            bail!("--vad and --no-vad are mutually exclusive");
        }
        if let Some(language) = &self.language
            && language.trim().is_empty()
        {
            bail!("--language must not be empty");
        }

        let output = self.output_path();
        if same_file(&self.input, &output) {
            bail!(
                "output path {} would overwrite the input audio",
                output.display()
            );
        }
        Ok(())
    }

    pub fn output_path(&self) -> PathBuf {
        self.output
            .clone()
            .unwrap_or_else(|| self.input.with_extension("srt"))
    }

    pub fn effective_threads(&self) -> usize {
        self.threads
            .unwrap_or_else(|| num_cpus::get_physical().max(1))
    }

    pub fn vad_enabled(&self) -> bool {
        !self.no_vad
    }
}

fn same_file(input: &Path, output: &Path) -> bool {
    if input == output {
        return true;
    }
    match (fs::canonicalize(input), fs::canonicalize(output)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cli_for(input: &str) -> Cli {
        Cli {
            input: PathBuf::from(input),
            output: None,
            model_dir: None,
            gigaam_model: GigaAmModel::V4,
            gigaam_decoder: GigaAmDecoder::Ctc,
            language: None,
            threads: None,
            quantized: false,
            max_line_len: 42,
            max_lines: 2,
            vad: false,
            no_vad: false,
            verbose: false,
        }
    }

    #[test]
    fn default_output_replaces_extension() {
        assert_eq!(
            cli_for("media/talk.m4a").output_path(),
            PathBuf::from("media/talk.srt")
        );
        assert_eq!(
            cli_for("media/talk").output_path(),
            PathBuf::from("media/talk.srt")
        );
    }

    #[test]
    fn vad_is_on_by_default_and_can_be_disabled() {
        let mut cli = cli_for("x.wav");
        assert!(cli.vad_enabled());
        cli.no_vad = true;
        assert!(!cli.vad_enabled());
    }

    #[test]
    fn invalid_dimensions_are_rejected() {
        let mut cli = cli_for("does-not-exist.wav");
        cli.max_lines = 0;
        assert!(cli.validate().is_err());
    }
}
