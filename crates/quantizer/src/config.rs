//! Official `ai-sage` Hugging Face `config.json` → validated `ModelSpec`.
//!
//! The HF snapshots nest the original GigaAM configuration under `cfg`. Tuple
//! fields are usually comma-separated strings (`"768,1024,768"`) but older
//! exports use JSON arrays; both are accepted.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    V4Rnnt,
    MultilingualV2Rnnt,
}

impl ModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::V4Rnnt => "GigaAM-v4 RNN-T",
            Self::MultilingualV2Rnnt => "GigaAM-Multilingual-v2 RNN-T",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub kind: ModelKind,
    pub encoder: EncoderConfig,
    pub heads: HeadsConfig,
    pub decodings: DecodingsConfig,
    pub streaming: StreamingConfig,
    pub language: Option<LanguageConfig>,
    pub model_name: String,
}

#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub activation: String,
    pub causal_frontend: bool,
    pub chunk_size: Vec<i32>,
    pub conv_params: Vec<usize>,
    pub downsampling_factor: Vec<usize>,
    pub encoder_dim: Vec<usize>,
    pub feedforward_multiple: Vec<usize>,
    pub frontend_channels: Vec<usize>,
    pub in_channels: usize,
    pub num_encoder_layers: Vec<usize>,
    pub num_heads: Vec<usize>,
    pub query_head_dim: Vec<usize>,
    pub value_head_dim: Vec<usize>,
    pub window_size: Vec<[i32; 2]>,
}

impl EncoderConfig {
    pub fn stages(&self) -> usize {
        self.encoder_dim.len()
    }
}

#[derive(Debug, Clone)]
pub struct HeadsConfig {
    pub e2e: Option<RnntHeadConfig>,
    pub raw: Option<RnntHeadConfig>,
}

#[derive(Debug, Clone)]
pub struct RnntHeadConfig {
    pub num_classes: usize,
    pub pred_hidden: usize,
    pub pred_rnn_layers: usize,
    pub enc_hidden: usize,
    pub joint_hidden: usize,
}

#[derive(Debug, Clone)]
pub struct DecodingsConfig {
    pub e2e: Option<DecodingConfig>,
    pub raw: Option<DecodingConfig>,
}

#[derive(Debug, Clone)]
pub struct DecodingConfig {
    pub max_symbols_per_step: usize,
    pub model_path: String,
}

#[derive(Debug, Clone)]
pub struct StreamingConfig {
    pub contexts: Vec<ContextConfig>,
}

#[derive(Debug, Clone, Copy)]
pub struct ContextConfig {
    pub future_context_ms: u32,
    pub left_context: usize,
}

#[derive(Debug, Clone)]
pub struct LanguageConfig {
    pub embedding_dim: usize,
    pub num_slots: usize,
    pub languages: Vec<String>,
    pub film_enabled: bool,
    pub film_every_n: usize,
    pub late_fusion_enabled: bool,
    pub late_fusion_hidden: usize,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    model_type: Option<String>,
    cfg: RawCfg,
}

#[derive(Debug, Deserialize)]
struct RawCfg {
    model_name: String,
    encoder: RawEncoder,
    heads: RawHeads,
    decodings: RawDecodings,
    streaming: RawStreaming,
    #[serde(default)]
    language_conditioning: Option<RawLanguage>,
}

#[derive(Debug, Deserialize)]
struct RawEncoder {
    #[serde(default = "default_activation")]
    activation: String,
    #[serde(default = "default_true")]
    causal_frontend: bool,
    chunk_size: Value,
    conv_params: Value,
    downsampling_factor: Value,
    encoder_dim: Value,
    feedforward_multiple: Value,
    frontend_channels: Value,
    in_channels: usize,
    num_encoder_layers: Value,
    num_heads: Value,
    query_head_dim: Value,
    value_head_dim: Value,
    window_size: Vec<[i32; 2]>,
}

fn default_true() -> bool {
    true
}

fn default_activation() -> String {
    "swish".to_string()
}

#[derive(Debug, Deserialize)]
struct RawHeads {
    #[serde(default)]
    e2e: Option<RawRnntHead>,
    #[serde(default)]
    raw: Option<RawRnntHead>,
}

#[derive(Debug, Deserialize)]
struct RawRnntHead {
    decoder: RawDecoder,
    joint: RawJoint,
}

#[derive(Debug, Deserialize)]
struct RawDecoder {
    num_classes: usize,
    pred_hidden: usize,
    pred_rnn_layers: usize,
}

#[derive(Debug, Deserialize)]
struct RawJoint {
    enc_hidden: usize,
    joint_hidden: usize,
    num_classes: usize,
    pred_hidden: usize,
}

#[derive(Debug, Deserialize)]
struct RawDecodings {
    #[serde(default)]
    e2e: Option<RawDecoding>,
    #[serde(default)]
    raw: Option<RawDecoding>,
}

#[derive(Debug, Deserialize)]
struct RawDecoding {
    max_symbols_per_step: usize,
    model_path: String,
}

#[derive(Debug, Deserialize)]
struct RawStreaming {
    contexts: Vec<RawContext>,
}

#[derive(Debug, Deserialize)]
struct RawContext {
    future_context_ms: u32,
    left_context: usize,
}

#[derive(Debug, Deserialize)]
struct RawLanguage {
    embedding_dim: usize,
    num_slots: usize,
    languages: Vec<String>,
    film: RawFilm,
    #[serde(default)]
    late_fusion: Option<RawLateFusion>,
}

#[derive(Debug, Deserialize)]
struct RawFilm {
    enabled: bool,
    every_n: usize,
}

#[derive(Debug, Deserialize)]
struct RawLateFusion {
    enabled: bool,
    hidden: usize,
}

impl ModelSpec {
    pub fn load(snapshot_dir: &Path) -> Result<Self> {
        let path = snapshot_dir.join("config.json");
        let text =
            fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))?;
        Self::from_json(&text).with_context(|| format!("invalid {}", path.display()))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let raw: RawConfig = serde_json::from_str(text).context("config.json is not valid JSON")?;
        if let Some(model_type) = &raw.model_type
            && model_type != "gigaam"
        {
            bail!("model_type is {model_type:?}, expected \"gigaam\"");
        }
        if raw.cfg.model_name != "rnnt" {
            bail!(
                "only RNN-T snapshots are supported (model_name is {:?})",
                raw.cfg.model_name
            );
        }

        let encoder = EncoderConfig {
            activation: raw.cfg.encoder.activation,
            causal_frontend: raw.cfg.encoder.causal_frontend,
            chunk_size: parse_i32_vec(&raw.cfg.encoder.chunk_size, "chunk_size")?,
            conv_params: parse_usize_vec(&raw.cfg.encoder.conv_params, "conv_params")?,
            downsampling_factor: parse_usize_vec(
                &raw.cfg.encoder.downsampling_factor,
                "downsampling_factor",
            )?,
            encoder_dim: parse_usize_vec(&raw.cfg.encoder.encoder_dim, "encoder_dim")?,
            feedforward_multiple: parse_usize_vec(
                &raw.cfg.encoder.feedforward_multiple,
                "feedforward_multiple",
            )?,
            frontend_channels: parse_usize_vec(
                &raw.cfg.encoder.frontend_channels,
                "frontend_channels",
            )?,
            in_channels: raw.cfg.encoder.in_channels,
            num_encoder_layers: parse_usize_vec(
                &raw.cfg.encoder.num_encoder_layers,
                "num_encoder_layers",
            )?,
            num_heads: parse_usize_vec(&raw.cfg.encoder.num_heads, "num_heads")?,
            query_head_dim: parse_usize_vec(&raw.cfg.encoder.query_head_dim, "query_head_dim")?,
            value_head_dim: parse_usize_vec(&raw.cfg.encoder.value_head_dim, "value_head_dim")?,
            window_size: raw.cfg.encoder.window_size,
        };

        let heads = HeadsConfig {
            e2e: raw.cfg.heads.e2e.map(convert_head).transpose()?,
            raw: raw.cfg.heads.raw.map(convert_head).transpose()?,
        };
        let decodings = DecodingsConfig {
            e2e: raw.cfg.decodings.e2e.map(convert_decoding),
            raw: raw.cfg.decodings.raw.map(convert_decoding),
        };
        let streaming = StreamingConfig {
            contexts: raw
                .cfg
                .streaming
                .contexts
                .into_iter()
                .map(|context| ContextConfig {
                    future_context_ms: context.future_context_ms,
                    left_context: context.left_context,
                })
                .collect(),
        };
        let language = raw.cfg.language_conditioning.map(|lang| LanguageConfig {
            embedding_dim: lang.embedding_dim,
            num_slots: lang.num_slots,
            languages: lang.languages,
            film_enabled: lang.film.enabled,
            film_every_n: lang.film.every_n,
            late_fusion_enabled: lang
                .late_fusion
                .as_ref()
                .is_some_and(|fusion| fusion.enabled),
            late_fusion_hidden: lang.late_fusion.map(|fusion| fusion.hidden).unwrap_or(0),
        });

        let kind = if language.is_some() {
            ModelKind::MultilingualV2Rnnt
        } else {
            ModelKind::V4Rnnt
        };
        let spec = Self {
            kind,
            encoder,
            heads,
            decodings,
            streaming,
            language,
            model_name: raw.cfg.model_name,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<()> {
        let e = &self.encoder;
        let stages = e.stages();
        if stages == 0 {
            bail!("encoder has no stages");
        }
        for (name, len) in [
            ("downsampling_factor", e.downsampling_factor.len()),
            ("num_encoder_layers", e.num_encoder_layers.len()),
            ("num_heads", e.num_heads.len()),
            ("conv_params", e.conv_params.len()),
            ("query_head_dim", e.query_head_dim.len()),
            ("value_head_dim", e.value_head_dim.len()),
            ("feedforward_multiple", e.feedforward_multiple.len()),
        ] {
            if len != stages {
                bail!("encoder has {stages} stages but {name} has {len} entries");
            }
        }
        // The first entry in chunk_size / window_size describes the frontend
        // causal window; the remaining entries are per encoder stage.
        for (name, len) in [
            ("chunk_size", e.chunk_size.len()),
            ("window_size", e.window_size.len()),
        ] {
            if len != stages && len != stages + 1 {
                bail!(
                    "encoder has {stages} stages but {name} has {len} entries (expected {} or {})",
                    stages,
                    stages + 1
                );
            }
        }
        if e.frontend_channels.len() != 3 {
            bail!(
                "frontend_channels must have 3 entries, got {}",
                e.frontend_channels.len()
            );
        }
        if self.heads.e2e.is_none() {
            bail!("snapshot has no e2e RNN-T head");
        }
        if self.streaming.contexts.is_empty() {
            bail!("snapshot lists no streaming contexts");
        }
        if let Some(language) = &self.language
            && language.embedding_dim == 0
        {
            bail!("language conditioning has zero embedding_dim");
        }
        Ok(())
    }

    pub fn context(&self, future_context_ms: u32) -> Result<ContextConfig> {
        self.streaming
            .contexts
            .iter()
            .copied()
            .find(|context| context.future_context_ms == future_context_ms)
            .with_context(|| {
                let available = self
                    .streaming
                    .contexts
                    .iter()
                    .map(|context| context.future_context_ms.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "snapshot does not support future_context_ms {future_context_ms} (available: {available})"
                )
            })
    }
}

fn convert_head(raw: RawRnntHead) -> Result<RnntHeadConfig> {
    if raw.decoder.num_classes != raw.joint.num_classes {
        bail!(
            "RNN-T decoder has {} classes but joint has {}",
            raw.decoder.num_classes,
            raw.joint.num_classes
        );
    }
    if raw.decoder.pred_hidden != raw.joint.pred_hidden {
        bail!(
            "RNN-T decoder pred_hidden {} differs from joint pred_hidden {}",
            raw.decoder.pred_hidden,
            raw.joint.pred_hidden
        );
    }
    Ok(RnntHeadConfig {
        num_classes: raw.decoder.num_classes,
        pred_hidden: raw.decoder.pred_hidden,
        pred_rnn_layers: raw.decoder.pred_rnn_layers,
        enc_hidden: raw.joint.enc_hidden,
        joint_hidden: raw.joint.joint_hidden,
    })
}

fn convert_decoding(raw: RawDecoding) -> DecodingConfig {
    DecodingConfig {
        max_symbols_per_step: raw.max_symbols_per_step,
        model_path: raw.model_path,
    }
}

fn parse_i32_vec(value: &Value, name: &str) -> Result<Vec<i32>> {
    match value {
        Value::String(text) => text
            .split(',')
            .map(|part| {
                part.trim()
                    .parse::<i32>()
                    .with_context(|| format!("invalid integer {part:?} in {name}"))
            })
            .collect(),
        Value::Array(items) => items
            .iter()
            .map(|item| {
                item.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .with_context(|| format!("invalid integer {item} in {name}"))
            })
            .collect(),
        other => bail!("{name} must be a comma-separated string or array, got {other}"),
    }
}

fn parse_usize_vec(value: &Value, name: &str) -> Result<Vec<usize>> {
    let values = parse_i32_vec(value, name)?;
    values
        .into_iter()
        .map(|v| usize::try_from(v).with_context(|| format!("negative value {v} in {name}")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v4_config() -> &'static str {
        r#"{
          "model_type": "gigaam",
          "cfg": {
            "model_name": "rnnt",
            "encoder": {
              "activation": "SiLU",
              "causal_frontend": true,
              "chunk_size": [-1, 4, 8, 16],
              "conv_params": "5,0,5",
              "downsampling_factor": "1,2,1",
              "dual_mode": true,
              "encoder_dim": "768,1024,768",
              "feedforward_multiple": "4,4,4",
              "frontend_channels": "16,32,64",
              "in_channels": 64,
              "num_encoder_layers": "4,11,4",
              "num_heads": "12,16,12",
              "query_head_dim": "32,32,32",
              "value_head_dim": "32,32,32",
              "window_size": [[-1,-1],[32,0],[32,0],[32,0]]
            },
            "heads": {
              "e2e": {
                "_target_": "gigaam.decoder.RNNTHead",
                "decoder": {"num_classes": 1025, "pred_hidden": 320, "pred_rnn_layers": 1},
                "joint": {"enc_hidden": 768, "joint_hidden": 320, "num_classes": 1025, "pred_hidden": 320}
              },
              "raw": {
                "_target_": "gigaam.decoder.RNNTHead",
                "decoder": {"num_classes": 1025, "pred_hidden": 320, "pred_rnn_layers": 1},
                "joint": {"enc_hidden": 768, "joint_hidden": 320, "num_classes": 1025, "pred_hidden": 320}
              }
            },
            "decodings": {
              "e2e": {"_target_": "gigaam.decoding.RNNTGreedyDecoding", "max_symbols_per_step": 10, "model_path": "e2e_tokenizer.model"},
              "raw": {"_target_": "gigaam.decoding.RNNTGreedyDecoding", "max_symbols_per_step": 10, "model_path": "raw_tokenizer.model"}
            },
            "streaming": {"contexts": [
              {"future_context_ms": 160, "left_context": 32},
              {"future_context_ms": 320, "left_context": 32},
              {"future_context_ms": 640, "left_context": 32}
            ]}
          }
        }"#
    }

    #[test]
    fn parses_v4_rnnt_config() {
        let spec = ModelSpec::from_json(v4_config()).unwrap();
        assert_eq!(spec.kind, ModelKind::V4Rnnt);
        assert_eq!(spec.encoder.stages(), 3);
        assert_eq!(spec.encoder.encoder_dim, vec![768, 1024, 768]);
        assert_eq!(spec.encoder.num_encoder_layers, vec![4, 11, 4]);
        assert_eq!(spec.heads.e2e.as_ref().unwrap().num_classes, 1025);
        assert_eq!(spec.context(640).unwrap().left_context, 32);
        assert!(spec.context(320).is_ok());
        assert!(spec.context(1000).is_err());
    }

    #[test]
    fn parses_multilingual_v2_config() {
        let json = r#"{
          "model_type": "gigaam",
          "cfg": {
            "model_name": "rnnt",
            "encoder": {
              "chunk_size": [-1, 4, 8, 16],
              "conv_params": "5,3,5",
              "downsampling_factor": "1,2,1",
              "encoder_dim": "1024,1280,1024",
              "feedforward_multiple": "4,3,4",
              "frontend_channels": "16,64,128",
              "in_channels": 64,
              "num_encoder_layers": "7,12,6",
              "num_heads": "16,20,16",
              "query_head_dim": "64,64,64",
              "value_head_dim": "64,64,64",
              "window_size": [[-1,-1],[32,0],[32,0],[32,0]]
            },
            "heads": {
              "e2e": {
                "decoder": {"num_classes": 4027, "pred_hidden": 320, "pred_rnn_layers": 1},
                "joint": {"enc_hidden": 1024, "joint_hidden": 320, "num_classes": 4027, "pred_hidden": 320}
              },
              "raw": {
                "decoder": {"num_classes": 2027, "pred_hidden": 320, "pred_rnn_layers": 1},
                "joint": {"enc_hidden": 1024, "joint_hidden": 320, "num_classes": 2027, "pred_hidden": 320}
              }
            },
            "decodings": {
              "e2e": {"max_symbols_per_step": 3, "model_path": "e2e_tokenizer.model"},
              "raw": {"max_symbols_per_step": 3, "model_path": "raw_tokenizer.model"}
            },
            "streaming": {"contexts": [
              {"future_context_ms": 160, "left_context": 32},
              {"future_context_ms": 320, "left_context": 32},
              {"future_context_ms": 640, "left_context": 32}
            ]},
            "language_conditioning": {
              "embedding_dim": 128,
              "num_slots": 32,
              "languages": ["ru", "en", "kk"],
              "film": {"enabled": true, "every_n": 4},
              "late_fusion": {"enabled": true, "hidden": 2048}
            }
          }
        }"#;
        let spec = ModelSpec::from_json(json).unwrap();
        assert_eq!(spec.kind, ModelKind::MultilingualV2Rnnt);
        assert_eq!(spec.encoder.activation, "swish");
        assert_eq!(spec.encoder.encoder_dim, vec![1024, 1280, 1024]);
        let language = spec.language.as_ref().unwrap();
        assert_eq!(language.num_slots, 32);
        assert_eq!(language.embedding_dim, 128);
        assert_eq!(language.languages, vec!["ru", "en", "kk"]);
        assert_eq!(language.late_fusion_hidden, 2048);
        assert_eq!(spec.heads.e2e.as_ref().unwrap().num_classes, 4027);
    }

    #[test]
    fn rejects_non_rnnt_snapshots() {
        let json = v4_config().replace("\"model_name\": \"rnnt\"", "\"model_name\": \"ctc\"");
        assert!(ModelSpec::from_json(&json).is_err());
    }
}
