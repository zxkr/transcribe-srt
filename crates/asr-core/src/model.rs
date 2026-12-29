use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// Quantization level inferred from the graph filename (or a weight-only export marker).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Precision {
    Fp32,
    Int8,
}

impl Precision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "FP32",
            Self::Int8 => "INT8",
        }
    }
}

impl std::fmt::Display for Precision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// GigaAM generation used for default directories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum GigaAmModel {
    #[value(name = "v4")]
    V4,
    #[value(name = "multilingual-v2")]
    MultilingualV2,
}

/// GigaAM decoder head family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum GigaAmDecoder {
    #[value(name = "ctc")]
    Ctc,
    #[value(name = "rnnt")]
    Rnnt,
}

impl GigaAmModel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::V4 => "v4",
            Self::MultilingualV2 => "multilingual-v2",
        }
    }
}

impl GigaAmDecoder {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ctc => "ctc",
            Self::Rnnt => "rnnt",
        }
    }
}

/// GigaAM output head: formatted end-to-end or raw acoustic text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GigaAmHead {
    Raw,
    E2e,
}

impl GigaAmHead {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::E2e => "e2e",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Raw => "Raw",
            Self::E2e => "E2E",
        }
    }
}

/// Subset of the ONNX bundle's `config.json` that the Rust pipeline needs.
#[derive(Debug, Clone, Default)]
pub struct GigaAmConfig {
    pub model_type: String,
    pub features_size: usize,
    pub max_tokens_per_step: usize,
    pub max_audio_samples: Option<usize>,
    pub language_slots: BTreeMap<String, usize>,
    pub default_language: Option<String>,
}

impl GigaAmConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("could not read {}", path.display()))?;
        let value: Value = serde_json::from_str(&text)
            .with_context(|| format!("could not parse {}", path.display()))?;

        let language_slots = value
            .get("language_slots")
            .and_then(Value::as_object)
            .map(|slots| {
                slots
                    .iter()
                    .filter_map(|(code, slot)| Some((code.clone(), slot.as_u64()? as usize)))
                    .collect()
            })
            .unwrap_or_default();

        Ok(Self {
            model_type: string_field(&value, "model_type").unwrap_or_default(),
            features_size: usize_field(&value, "features_size").unwrap_or(64),
            max_tokens_per_step: usize_field(&value, "max_tokens_per_step").unwrap_or(10),
            max_audio_samples: usize_field(&value, "max_audio_samples"),
            language_slots,
            default_language: string_field(&value, "default_language"),
        })
    }

    pub fn is_gigaam(&self) -> bool {
        self.model_type.starts_with("gigaam")
    }

    pub fn supports_language(&self) -> bool {
        !self.language_slots.is_empty()
    }

    pub fn is_rnnt(&self) -> bool {
        self.model_type.contains("rnnt")
    }
}

fn string_field(value: &Value, name: &str) -> Option<String> {
    value.get(name).and_then(Value::as_str).map(str::to_string)
}

fn usize_field(value: &Value, name: &str) -> Option<usize> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .map(|number| number as usize)
}

/// A GigaAM ONNX bundle: one CTC graph, or an RNN-T encoder/decoder/joint set.
#[derive(Debug, Clone)]
pub struct GigaAmSet {
    pub source_dir: PathBuf,
    /// CTC graph, or the RNN-T encoder.
    pub graph: PathBuf,
    pub decoder: Option<PathBuf>,
    pub joint: Option<PathBuf>,
    pub vocab: PathBuf,
    pub config: GigaAmConfig,
    pub head: GigaAmHead,
    pub precision: Precision,
}

impl GigaAmSet {
    pub fn is_rnnt(&self) -> bool {
        self.decoder.is_some() && self.joint.is_some()
    }

    pub fn family(&self) -> &'static str {
        if self.config.model_type.contains("multilingual") {
            "GigaAM-Multilingual-v2"
        } else {
            "GigaAM-v4"
        }
    }

    pub fn label(&self) -> String {
        format!(
            "{} {} {} {}",
            self.family(),
            self.head.label(),
            if self.is_rnnt() { "RNN-T" } else { "CTC" },
            self.precision
        )
    }
}

/// Canonical batch folder names, with the legacy `e2e` name as a read-only
/// compatibility alias for models installed before the naming cleanup.
fn default_model_names(model: GigaAmModel, decoder: GigaAmDecoder) -> (&'static str, &'static str) {
    match (model, decoder) {
        (GigaAmModel::V4, GigaAmDecoder::Ctc) => {
            ("gigaam-v4-ctc-batch-int8", "gigaam-v4-e2e-ctc-int8")
        }
        (GigaAmModel::V4, GigaAmDecoder::Rnnt) => {
            ("gigaam-v4-rnnt-batch-int8", "gigaam-v4-e2e-rnnt-int8")
        }
        (GigaAmModel::MultilingualV2, _) => (
            "gigaam-multilingual-v2-rnnt-batch-int8",
            "gigaam-multilingual-v2-e2e-rnnt-int8",
        ),
    }
}

/// Default on-disk model location, kept outside the project tree. New
/// installations use the canonical catalog-style name; an existing legacy
/// folder keeps working without a manual move.
pub fn default_model_dir(model: GigaAmModel, decoder: GigaAmDecoder) -> PathBuf {
    if let Ok(path) = env::var("TRANSCRIBE_SRT_MODEL_DIR")
        && !path.trim().is_empty()
    {
        return PathBuf::from(path);
    }

    let (name, legacy) = default_model_names(model, decoder);
    let root = base_cache_dir();
    let canonical = root.join(name);
    let legacy = root.join(legacy);
    if !canonical.is_dir() && legacy.is_dir() {
        legacy
    } else {
        canonical
    }
}

fn base_cache_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = env::var("LOCALAPPDATA")
            && !local.trim().is_empty()
        {
            return PathBuf::from(local).join("transcribe-srt").join("models");
        }
    }

    #[cfg(not(windows))]
    {
        if let Ok(cache) = env::var("XDG_CACHE_HOME")
            && !cache.trim().is_empty()
        {
            return PathBuf::from(cache).join("transcribe-srt").join("models");
        }
        if let Ok(home) = env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home)
                .join(".cache")
                .join("transcribe-srt")
                .join("models");
        }
    }

    PathBuf::from("models")
}

/// Resolve the GigaAM model bundle in `model_dir`.
pub fn prepare(model_dir: &Path, quantized: bool, verbose: bool) -> Result<GigaAmSet> {
    if !model_dir.is_dir() {
        bail!(
            "model directory does not exist: {}\n\
             Pass -m/--model-dir pointing at a downloaded GigaAM model directory.",
            model_dir.display()
        );
    }

    let config_path = model_dir.join("config.json");
    let config = if config_path.is_file() {
        let config = GigaAmConfig::load(&config_path)?;
        if config.is_gigaam() {
            Some(config)
        } else {
            None
        }
    } else {
        None
    };
    let Some(config) = config else {
        bail!(
            "model directory {} is not a GigaAM ONNX bundle.\n\
             Expected config.json with a GigaAM model_type plus GigaAM ONNX graphs.\n\
             Pass -m/--model-dir pointing at a downloaded GigaAM model directory.",
            model_dir.display()
        );
    };

    prepare_gigaam(model_dir, config, quantized, verbose)
}

fn prepare_gigaam(
    model_dir: &Path,
    config: GigaAmConfig,
    quantized: bool,
    verbose: bool,
) -> Result<GigaAmSet> {
    let files = onnx_files(model_dir)?;

    let ctc = select_gigaam_graph(&files, GigaAmRole::Ctc, quantized, None);
    let encoder = select_gigaam_graph(&files, GigaAmRole::Encoder, quantized, None);
    let decoder = select_gigaam_graph(&files, GigaAmRole::Decoder, quantized, None);
    let rnnt = match (encoder, decoder) {
        (Some(encoder), Some(decoder)) => {
            match select_gigaam_graph(&files, GigaAmRole::Joint, quantized, None) {
                Some(joint) => {
                    let decoder_e2e = decoder.name.to_ascii_lowercase().contains("e2e");
                    let joint_e2e = joint.name.to_ascii_lowercase().contains("e2e");
                    if decoder_e2e != joint_e2e {
                        bail!(
                            "GigaAM RNN-T decoder and joint belong to different heads: {} / {}",
                            decoder.path.display(),
                            joint.path.display()
                        );
                    }
                    let head = if decoder_e2e {
                        GigaAmHead::E2e
                    } else {
                        GigaAmHead::Raw
                    };
                    Some((encoder.path, decoder, joint, head))
                }
                None => None,
            }
        }
        _ => None,
    };

    let (graph, rnnt_decoder, rnnt_joint, rnnt_head) = match (config.is_rnnt(), rnnt, ctc) {
        (true, Some(trio), _) => (trio.0, Some(trio.1), Some(trio.2), Some(trio.3)),
        (false, _, Some(graph)) => (graph.path, None, None, None),
        // Fall back to whatever complete export exists when config.json is vague.
        (true, None, Some(graph)) => (graph.path, None, None, None),
        (false, Some(trio), None) => (trio.0, Some(trio.1), Some(trio.2), Some(trio.3)),
        (true, None, None) | (false, None, None) => bail!(
            "no usable GigaAM ONNX graphs in {}.\n\
             Expected a CTC graph (*ctc*.onnx) or an RNN-T encoder/decoder/joint set \
             (*encoder*.onnx, *decoder*.onnx, *joint*.onnx) plus a *vocab*.txt file.",
            model_dir.display()
        ),
    };

    let head = match rnnt_head {
        Some(head) => head,
        None => {
            let vocab = select_gigaam_vocab(model_dir, None)?;
            if vocab
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.to_ascii_lowercase().contains("e2e"))
            {
                GigaAmHead::E2e
            } else {
                GigaAmHead::Raw
            }
        }
    };
    let vocab = select_gigaam_vocab(model_dir, Some(head))?;
    let precision = graph_precision(
        graph
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default(),
    )
    .unwrap_or(Precision::Fp32);

    if verbose {
        eprintln!("model directory : {}", model_dir.display());
        eprintln!(
            "family          : {}",
            if config.model_type.contains("multilingual") {
                "GigaAM-Multilingual-v2"
            } else {
                "GigaAM-v4"
            }
        );
        eprintln!("graph           : {} ({})", graph.display(), precision);
        if let (Some(decoder), Some(joint)) = (&rnnt_decoder, &rnnt_joint) {
            eprintln!("decoder         : {}", decoder.path.display());
            eprintln!("joint           : {}", joint.path.display());
        }
        eprintln!(
            "vocab           : {} ({} head)",
            vocab.display(),
            head.label()
        );
    }

    Ok(GigaAmSet {
        source_dir: model_dir.to_path_buf(),
        graph,
        decoder: rnnt_decoder.map(|graph| graph.path),
        joint: rnnt_joint.map(|graph| graph.path),
        vocab,
        config,
        head,
        precision,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GigaAmRole {
    Ctc,
    Encoder,
    Decoder,
    Joint,
}

impl GigaAmRole {
    fn matches(self, name: &str) -> bool {
        match self {
            Self::Ctc => name.contains("ctc"),
            Self::Encoder => name.contains("encoder"),
            Self::Decoder => name.contains("decoder"),
            Self::Joint => name.contains("joint"),
        }
    }
}

#[derive(Debug, Clone)]
struct GigaAmGraph {
    path: PathBuf,
    name: String,
}

fn onnx_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = fs::read_dir(dir)
        .with_context(|| format!("cannot read model directory {}", dir.display()))?;
    let mut files = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "onnx")
                && path.is_file()
        })
        .collect::<Vec<_>>();
    files.sort();
    Ok(files)
}

fn graph_precision(name: &str) -> Option<Precision> {
    let name = name.to_ascii_lowercase();
    if name.contains(".fp16.") {
        // Mixed FP16 exports target CUDA; on CPU they are not a supported choice.
        None
    } else if name.contains(".int8.") {
        Some(Precision::Int8)
    } else {
        Some(Precision::Fp32)
    }
}

fn select_gigaam_graph(
    files: &[PathBuf],
    role: GigaAmRole,
    quantized: bool,
    head_filter: Option<&str>,
) -> Option<GigaAmGraph> {
    let mut best: Option<(u8, u8, String, GigaAmGraph)> = None;
    for path in files {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !role.matches(&lower) {
            continue;
        }
        // A CTC graph must not be mistaken for an encoder if both patterns match.
        if role != GigaAmRole::Ctc && lower.contains("ctc") {
            continue;
        }
        if role == GigaAmRole::Ctc && (lower.contains("encoder") || lower.contains("decoder")) {
            continue;
        }
        let Some(precision) = graph_precision(name) else {
            continue;
        };
        let precision_rank = match (quantized, precision) {
            (true, Precision::Int8) => 0,
            (true, Precision::Fp32) => 1,
            (false, Precision::Fp32) => 0,
            (false, Precision::Int8) => 1,
        };
        let head_rank = match head_filter {
            Some(head) if lower.contains(head) => 0,
            Some(_) => 1,
            None if lower.contains("e2e") => 0,
            None => 1,
        };
        let key = (precision_rank, head_rank, lower);
        if best
            .as_ref()
            .is_none_or(|(best_precision, best_head, best_name, _)| {
                (key.0, key.1, &key.2) < (*best_precision, *best_head, best_name)
            })
        {
            best = Some((
                key.0,
                key.1,
                key.2,
                GigaAmGraph {
                    path: path.clone(),
                    name: name.to_string(),
                },
            ));
        }
    }
    best.map(|(_, _, _, graph)| graph)
}

fn select_gigaam_vocab(dir: &Path, head: Option<GigaAmHead>) -> Result<PathBuf> {
    let entries = fs::read_dir(dir)
        .with_context(|| format!("cannot read model directory {}", dir.display()))?;
    let mut vocabs = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().is_some_and(|extension| extension == "txt")
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.to_ascii_lowercase().contains("vocab"))
        })
        .collect::<Vec<_>>();
    vocabs.sort();

    let wants_e2e = head != Some(GigaAmHead::Raw);
    let is_e2e = |path: &PathBuf| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.to_ascii_lowercase().contains("e2e"))
    };
    let found = if wants_e2e {
        vocabs.iter().find(|path| is_e2e(path))
    } else {
        vocabs.iter().find(|path| !is_e2e(path))
    };

    found.cloned().with_context(|| {
        format!(
            "GigaAM model directory {} is missing a usable *vocab*.txt file for the {} head.\n\
             Use an ONNX export that ships its vocab.txt next to the graphs.",
            dir.display(),
            head.map(GigaAmHead::label).unwrap_or("selected")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn touch(path: &Path) {
        let mut file = fs::File::create(path).unwrap();
        file.write_all(b"not-a-real-onnx").unwrap();
    }

    fn write_config(dir: &Path, config: &str) {
        let mut file = fs::File::create(dir.join("config.json")).unwrap();
        file.write_all(config.as_bytes()).unwrap();
    }

    fn gigaam_ctc_fixture(quantized: bool) -> TempDir {
        let dir = tempfile::tempdir().unwrap();
        write_config(
            dir.path(),
            r#"{"model_type":"gigaam","version":"v4","features_size":64,"subsampling_factor":4,"max_tokens_per_step":10}"#,
        );
        if quantized {
            touch(&dir.path().join("v4_ctc.int8.onnx"));
        } else {
            touch(&dir.path().join("v4_ctc.onnx"));
        }
        touch(&dir.path().join("v4_ctc_e2e_vocab.txt"));
        dir
    }

    fn gigaam_rnnt_fixture(quantized: bool) -> TempDir {
        let dir = tempfile::tempdir().unwrap();
        write_config(
            dir.path(),
            r#"{"model_type":"gigaam-multilingual-v2-rnnt","features_size":64,"subsampling_factor":4,"max_tokens_per_step":3,"language_slots":{"auto":0,"ru":1,"en":2}}"#,
        );
        let suffix = if quantized { ".int8" } else { "" };
        touch(
            &dir.path()
                .join(format!("multilingual_v2_rnnt_encoder{suffix}.onnx")),
        );
        touch(
            &dir.path()
                .join(format!("multilingual_v2_rnnt_e2e_decoder{suffix}.onnx")),
        );
        touch(
            &dir.path()
                .join(format!("multilingual_v2_rnnt_e2e_joint{suffix}.onnx")),
        );
        touch(&dir.path().join("multilingual_v2_rnnt_e2e_vocab.txt"));
        dir
    }

    #[test]
    fn gigaam_ctc_bundle_is_detected() {
        let dir = gigaam_ctc_fixture(true);
        let set = prepare(dir.path(), true, false).unwrap();
        assert!(!set.is_rnnt());
        assert_eq!(set.head, GigaAmHead::E2e);
        assert_eq!(set.precision, Precision::Int8);
        assert_eq!(set.family(), "GigaAM-v4");
        assert_eq!(set.config.max_tokens_per_step, 10);
    }

    #[test]
    fn gigaam_rnnt_bundle_prefers_the_e2e_decoder_and_joint() {
        let dir = gigaam_rnnt_fixture(true);
        let set = prepare(dir.path(), true, false).unwrap();
        assert!(set.is_rnnt());
        assert_eq!(set.head, GigaAmHead::E2e);
        assert_eq!(set.family(), "GigaAM-Multilingual-v2");
        assert!(set.config.supports_language());
        assert_eq!(set.config.language_slots["ru"], 1);
        assert!(
            set.decoder
                .as_ref()
                .unwrap()
                .to_string_lossy()
                .contains("e2e")
        );
        assert!(
            set.joint
                .as_ref()
                .unwrap()
                .to_string_lossy()
                .contains("e2e")
        );
    }

    #[test]
    fn gigaam_without_graphs_is_a_clear_error() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"model_type":"gigaam"}"#);
        touch(&dir.path().join("v4_ctc_e2e_vocab.txt"));
        let err = prepare(dir.path(), true, false).unwrap_err();
        assert!(format!("{err:#}").contains("no usable GigaAM ONNX graphs"));
    }

    #[test]
    fn default_directory_names_follow_the_catalog_convention() {
        assert_eq!(
            default_model_names(GigaAmModel::V4, GigaAmDecoder::Ctc),
            ("gigaam-v4-ctc-batch-int8", "gigaam-v4-e2e-ctc-int8")
        );
        assert_eq!(
            default_model_names(GigaAmModel::V4, GigaAmDecoder::Rnnt),
            ("gigaam-v4-rnnt-batch-int8", "gigaam-v4-e2e-rnnt-int8")
        );
        assert_eq!(
            default_model_names(GigaAmModel::MultilingualV2, GigaAmDecoder::Ctc),
            (
                "gigaam-multilingual-v2-rnnt-batch-int8",
                "gigaam-multilingual-v2-e2e-rnnt-int8"
            )
        );
    }

    #[test]
    fn batch_models_are_local_only_and_never_hosted_in_the_catalog() {
        let catalog = crate::catalog::Catalog::embedded();
        assert!(catalog.batch_for("v4", "ctc").is_none());
        assert!(catalog.batch_for("v4", "rnnt").is_none());
        assert!(catalog.batch_for("multilingual-v2", "rnnt").is_none());
    }
}
