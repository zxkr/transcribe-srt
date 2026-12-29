//! Streaming bundle manifest and model configuration.
//!
//! A streaming GigaAM-v4 bundle is a directory produced by the official
//! `GigaAMStreaming.to_onnx(dynamic_context=True)` export (or by a community
//! conversion of it). It contains a manifest describing every cache tensor,
//! a streaming frontend, an encoder step graph, an E2E CTC head and a YAML
//! file with the character vocabulary.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_yaml::Value as YamlValue;

pub const SUPPORTED_CONTEXT_MS: [u32; 3] = [160, 320, 640];

/// Quantization precision of the streaming encoder step graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StepPrecision {
    /// Full-precision `*_stream_step.onnx`.
    Fp32,
    /// Experimental `*_stream_step.int4.onnx` (MatMulNBits, requires AVX2).
    Int4,
    /// Default `*_stream_step.int8.onnx` (dynamic QOperator).
    #[default]
    Int8,
}

impl StepPrecision {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "int8" | "qoperator" => Ok(Self::Int8),
            "int4" | "matmulnbits" => Ok(Self::Int4),
            "fp32" | "float32" => Ok(Self::Fp32),
            other => {
                bail!("unsupported model quantization {other:?} (expected int8, int4 or fp32)")
            }
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Int4 => "int4",
            Self::Int8 => "int8",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FileRef {
    pub file: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StateSpec {
    pub shape: Vec<usize>,
    pub dtype: String,
}

impl StateSpec {
    pub fn elements(&self) -> usize {
        self.shape.iter().copied().product()
    }

    pub fn zeros(&self) -> Result<Vec<f32>> {
        if self.dtype != "float32" {
            bail!(
                "unsupported streaming state dtype {:?} (expected float32)",
                self.dtype
            );
        }
        Ok(vec![0.0; self.elements()])
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StatefulGraph {
    pub file: String,
    #[serde(default)]
    pub states: Vec<StateSpec>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StreamingManifest {
    pub model_name: String,
    pub future_context_ms: u32,
    #[serde(default)]
    pub batched: bool,
    pub whole: Option<FileRef>,
    pub subsampling_factor: usize,
    pub frame_shift_ms: f32,
    pub encoder_dim: usize,
    pub frontend: StatefulGraph,
    pub step: FileRef,
    #[serde(default)]
    pub states: Vec<StateSpec>,
}

impl StreamingManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("could not read streaming manifest {}", path.display()))?;
        let manifest: Self = serde_json::from_str(&text)
            .with_context(|| format!("could not parse streaming manifest {}", path.display()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    fn validate(&self) -> Result<()> {
        if self.model_name.is_empty() {
            bail!("streaming manifest has an empty model_name");
        }
        if self.subsampling_factor == 0 {
            bail!("streaming manifest has a zero subsampling_factor");
        }
        if self.frame_shift_ms <= 0.0 {
            bail!("streaming manifest has an invalid frame_shift_ms");
        }
        if self.encoder_dim == 0 {
            bail!("streaming manifest has a zero encoder_dim");
        }
        if self.states.is_empty() {
            bail!("streaming manifest lists no encoder cache tensors");
        }
        Ok(())
    }

    /// Chunk length in encoder frames (40 ms each: 4, 8 or 16).
    pub fn chunk_frames(&self, context_ms: u32) -> Result<usize> {
        if !SUPPORTED_CONTEXT_MS.contains(&context_ms) {
            bail!(
                "unsupported future_context_ms {context_ms}; supported values: {}",
                SUPPORTED_CONTEXT_MS
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        let chunk = (f64::from(context_ms) / f64::from(self.frame_shift_ms)).round() as usize;
        if chunk == 0 {
            bail!("future_context_ms {context_ms} is shorter than one encoder frame");
        }
        Ok(chunk)
    }

    /// Log-mel frames consumed by one encoder step (mel hop is 10 ms).
    pub fn mel_frames_per_step(&self, context_ms: u32) -> Result<usize> {
        Ok(self.chunk_frames(context_ms)? * self.subsampling_factor)
    }

    pub fn step_samples(&self, context_ms: u32) -> Result<usize> {
        Ok((context_ms as usize) * 16)
    }
}

/// Everything the engine needs from a bundle directory.
#[derive(Debug, Clone)]
pub struct StreamingBundle {
    pub dir: PathBuf,
    pub manifest: StreamingManifest,
    pub frontend: PathBuf,
    pub step: PathBuf,
    /// Decoding head variant selected from the bundle (`e2e` or `raw`).
    pub head: String,
    /// CTC head graph for the selected head (legacy bundles).
    pub ctc: Option<PathBuf>,
    /// RNN-T decoder graph (`x, hi, ci -> dec, ho, co`).
    pub decoder: Option<PathBuf>,
    /// RNN-T joint graph (`enc, dec -> joint`).
    pub joint: Option<PathBuf>,
    pub vocabulary: Vec<String>,
    pub num_classes: usize,
    pub contexts: Vec<u32>,
    /// Greedy RNN-T `max_symbols_per_step` from the model YAML.
    pub max_symbols_per_step: usize,
    /// Language list for Multilingual-v2 bundles (slot 0 is `auto`).
    pub languages: Vec<String>,
    /// Number of language slots when the model is language conditioned.
    pub language_slots: Option<usize>,
}

impl StreamingBundle {
    pub fn resolve(dir: &Path, precision: StepPrecision) -> Result<Self> {
        let manifest_path = find_manifest(dir)?;
        let manifest = StreamingManifest::load(&manifest_path)?;

        let model_name = &manifest.model_name;
        let frontend = dir.join(&manifest.frontend.file);
        let step = resolve_step(dir, &manifest.step.file, precision);
        let yaml_path = dir.join(format!("{model_name}.yaml"));

        for (label, path) in [
            ("streaming frontend", &frontend),
            ("streaming encoder step", &step),
            ("model YAML", &yaml_path),
        ] {
            if !path.is_file() {
                bail!(
                    "streaming bundle {} is missing the {label} file {}",
                    dir.display(),
                    path.display()
                );
            }
        }

        let yaml = load_yaml(&yaml_path)?;
        // Select the decoded head from the model YAML (`decodings.<head>`),
        // preferring `e2e` over `raw`, and require the matching graph files.
        let mut resolved = None;
        for head in ["e2e", "raw"] {
            let ctc_path = dir.join(format!("{model_name}_{head}_ctc.onnx"));
            let decoder_path = dir.join(format!("{model_name}_{head}_decoder.onnx"));
            let joint_path = dir.join(format!("{model_name}_{head}_joint.onnx"));
            let graphs = if ctc_path.is_file() {
                Some((Some(ctc_path), None, None))
            } else if decoder_path.is_file() && joint_path.is_file() {
                Some((None, Some(decoder_path), Some(joint_path)))
            } else {
                None
            };
            let Some((ctc, decoder, joint)) = graphs else {
                continue;
            };
            let Ok((vocabulary, num_classes)) = yaml_vocabulary(&yaml, head) else {
                continue;
            };
            resolved = Some((
                head.to_string(),
                ctc,
                decoder,
                joint,
                vocabulary,
                num_classes,
            ));
            break;
        }
        let Some((head, ctc, decoder, joint, vocabulary, num_classes)) = resolved else {
            bail!(
                "streaming bundle {} has no usable e2e or raw head graph with a matching YAML vocabulary",
                dir.display()
            );
        };
        if vocabulary.len() + 1 != num_classes {
            bail!(
                "{} vocabulary has {} pieces but the head declares {num_classes} classes; \
                 expected exactly one blank class",
                head.to_ascii_uppercase(),
                vocabulary.len()
            );
        }
        let contexts = yaml_contexts(&yaml, &manifest);
        let max_symbols_per_step = yaml_max_symbols(&yaml, &head).unwrap_or(10);
        let (languages, language_slots) = yaml_language(&yaml);

        Ok(Self {
            dir: dir.to_path_buf(),
            manifest,
            frontend,
            step,
            head,
            ctc,
            decoder,
            joint,
            vocabulary,
            num_classes,
            contexts,
            max_symbols_per_step,
            languages,
            language_slots,
        })
    }

    pub fn blank(&self) -> usize {
        self.num_classes - 1
    }
}

fn find_manifest(dir: &Path) -> Result<PathBuf> {
    let direct = dir.join("streaming.json");
    if direct.is_file() {
        return Ok(direct);
    }
    let mut candidates = fs::read_dir(dir)
        .with_context(|| format!("could not read model directory {}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension().and_then(|ext| ext.to_str()) == Some("json")
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.ends_with(".streaming.json"))
        })
        .collect::<Vec<_>>();
    candidates.sort();
    match candidates.len() {
        0 => bail!(
            "{} is not a GigaAM streaming bundle: no *.streaming.json manifest found",
            dir.display()
        ),
        1 => Ok(candidates.remove(0)),
        _ => bail!(
            "{} contains several streaming manifests; keep only one: {}",
            dir.display(),
            candidates
                .iter()
                .filter_map(|path| path.file_name().and_then(|name| name.to_str()))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn resolve_step(dir: &Path, default_file: &str, precision: StepPrecision) -> PathBuf {
    let fp32 = dir.join(default_file);
    match precision {
        StepPrecision::Fp32 => fp32,
        StepPrecision::Int8 => {
            // Backward compatible: bundles without an INT8 step run FP32.
            let int8 = dir.join(default_file.replace(".onnx", ".int8.onnx"));
            if int8.is_file() { int8 } else { fp32 }
        }
        StepPrecision::Int4 => dir.join(default_file.replace(".onnx", ".int4.onnx")),
    }
}

fn load_yaml(path: &Path) -> Result<YamlValue> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("could not read model YAML {}", path.display()))?;
    serde_yaml::from_str(&text)
        .with_context(|| format!("could not parse model YAML {}", path.display()))
}

fn yaml_vocabulary(yaml: &YamlValue, head: &str) -> Result<(Vec<String>, usize)> {
    let decodings = yaml
        .get("decodings")
        .and_then(YamlValue::as_mapping)
        .with_context(|| format!("model YAML has no decodings block for head {head:?}"))?;
    let decoding = decodings
        .get(YamlValue::String(head.to_string()))
        .with_context(|| format!("model YAML has no {head:?} decoding"))?;
    let entries = decoding
        .get("vocabulary")
        .and_then(YamlValue::as_sequence)
        .with_context(|| format!("model YAML has no {head:?} vocabulary"))?;
    let mut vocabulary = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some(text) = entry.as_str() else {
            bail!("model YAML vocabulary contains a non-string entry: {entry:?}");
        };
        vocabulary.push(text.to_string());
    }
    if vocabulary.is_empty() {
        bail!("model YAML {head:?} vocabulary is empty");
    }

    let num_classes = yaml
        .get("heads")
        .and_then(|heads| heads.get(head))
        .and_then(|head| {
            head.get("num_classes").or_else(|| {
                head.get("decoder")
                    .and_then(|decoder| decoder.get("num_classes"))
            })
        })
        .and_then(YamlValue::as_u64)
        .with_context(|| format!("model YAML has no heads.{head}.num_classes"))?
        as usize;
    Ok((vocabulary, num_classes))
}

fn yaml_contexts(yaml: &YamlValue, manifest: &StreamingManifest) -> Vec<u32> {
    let mut contexts = yaml
        .get("streaming")
        .and_then(|streaming| streaming.get("contexts"))
        .and_then(YamlValue::as_sequence)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.get("future_context_ms")?.as_u64())
                .map(|value| value as u32)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if contexts.is_empty() {
        contexts = vec![manifest.future_context_ms];
    }
    contexts.sort_unstable();
    contexts.dedup();
    contexts
}

fn yaml_max_symbols(yaml: &YamlValue, head: &str) -> Option<usize> {
    yaml.get("decodings")?
        .get(head)?
        .get("max_symbols_per_step")?
        .as_u64()
        .map(|value| value as usize)
}

fn yaml_language(yaml: &YamlValue) -> (Vec<String>, Option<usize>) {
    let Some(conditioning) = yaml.get("language_conditioning") else {
        return (Vec::new(), None);
    };
    let languages = conditioning
        .get("languages")
        .and_then(YamlValue::as_sequence)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.as_str().map(str::to_string))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let slots = conditioning
        .get("num_slots")
        .and_then(YamlValue::as_u64)
        .map(|value| value as usize);
    (languages, slots)
}

/// Resolve a language tag (`auto`, `ru`, `ru-en`, ...) into the one-hot or
/// multi-hot `language_vector` expected by a language-conditioned encoder
/// step graph. Slot 0 is `auto`; languages follow the model YAML order from
/// slot 1. Multiple codes share the hint equally, matching the reference
/// `LanguageEmbedding.encode_tags`.
pub fn resolve_language_vector(
    languages: &[String],
    slots: usize,
    tag: Option<&str>,
) -> Result<Vec<f32>> {
    if slots == 0 {
        bail!("language-conditioned encoder declares zero language slots");
    }
    let requested = tag.map(str::trim).unwrap_or("");
    let requested = if requested.is_empty() {
        "auto"
    } else {
        requested
    };
    let lower = requested.to_ascii_lowercase();
    let codes = lower
        .split('-')
        .map(str::trim)
        .filter(|code| !code.is_empty())
        .collect::<Vec<_>>();
    let mut vector = vec![0.0f32; slots];
    if codes.is_empty() {
        vector[0] = 1.0;
        return Ok(vector);
    }
    for code in codes {
        let code = if code == "kz" { "kk" } else { code };
        let slot = if code == "auto" {
            0
        } else {
            languages
                .iter()
                .position(|language| language.eq_ignore_ascii_case(code))
                .map(|index| index + 1)
                .with_context(|| {
                    format!(
                        "language {requested:?} is not supported by this bundle (available: auto, {})",
                        languages.join(", ")
                    )
                })?
        };
        if slot >= slots {
            bail!("language slot {slot} is out of range for {slots} slots");
        }
        vector[slot] = 1.0;
    }
    let sum: f32 = vector.iter().sum();
    if sum > 0.0 {
        for value in &mut vector {
            *value /= sum;
        }
    }
    Ok(vector)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn languages() -> Vec<String> {
        ["ru", "en", "kk", "de"]
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    #[test]
    fn language_vector_slots_and_normalization() {
        let languages = languages();
        assert_eq!(
            resolve_language_vector(&languages, 8, None).unwrap(),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            resolve_language_vector(&languages, 8, Some("auto")).unwrap(),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            resolve_language_vector(&languages, 8, Some("EN")).unwrap(),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            resolve_language_vector(&languages, 8, Some("ru-en")).unwrap(),
            vec![0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        // `kz` is accepted as an alias for `kk`.
        assert_eq!(
            resolve_language_vector(&languages, 8, Some("kz")).unwrap(),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn language_vector_rejects_unknown_codes() {
        let error = resolve_language_vector(&languages(), 8, Some("xx")).unwrap_err();
        assert!(format!("{error:#}").contains("not supported"));
    }
}
