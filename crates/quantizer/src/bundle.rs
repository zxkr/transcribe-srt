//! Bundle writer: ONNX graphs, manifest JSON, model YAML, vocabulary and
//! provenance for a streaming GigaAM RNN-T bundle.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use asr_core::streaming::manifest::{FileRef, StateSpec, StatefulGraph, StreamingManifest};
use serde_yaml::{Mapping, Value as Yaml};
use sha2::{Digest, Sha256};

use crate::config::{ModelKind, ModelSpec};
use crate::encoder::{EncoderInfo, build_encoder_step};
use crate::frontend::{FrontendInfo, build_frontend};
use crate::heads::{build_decoder, build_joint};
use crate::tokenizer::SentencePieceModel;
use crate::weights::Weights;

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub head: String,
    pub future_context_ms: u32,
    pub int8: bool,
    pub int4: bool,
}

#[derive(Debug, Clone)]
pub struct ExportSummary {
    pub prefix: String,
    pub model_name: String,
    pub output_dir: PathBuf,
    pub files: Vec<PathBuf>,
    pub num_classes: usize,
    pub vocabulary_len: usize,
}

pub fn bundle_prefix(spec: &ModelSpec) -> &'static str {
    match spec.kind {
        ModelKind::V4Rnnt => "v4_rnnt_dynamic",
        ModelKind::MultilingualV2Rnnt => "multilingual_v2_rnnt_dynamic",
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut file =
        fs::File::open(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn state_specs(shapes: &[Vec<usize>]) -> Vec<StateSpec> {
    shapes
        .iter()
        .map(|shape| StateSpec {
            shape: shape.clone(),
            dtype: "float32".to_string(),
        })
        .collect()
}

fn yaml_str(value: &str) -> Yaml {
    Yaml::String(value.to_string())
}

fn yaml_seq<T: ToString>(values: &[T]) -> Yaml {
    Yaml::Sequence(values.iter().map(|v| Yaml::String(v.to_string())).collect())
}

fn yaml_encoder(spec: &ModelSpec) -> Result<Yaml> {
    let e = &spec.encoder;
    let mut map = Mapping::new();
    map.insert(
        yaml_str("in_channels"),
        serde_yaml::to_value(e.in_channels)?,
    );
    map.insert(
        yaml_str("frontend_channels"),
        yaml_str(
            &e.frontend_channels
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ),
    );
    map.insert(
        yaml_str("downsampling_factor"),
        yaml_str(
            &e.downsampling_factor
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ),
    );
    map.insert(
        yaml_str("encoder_dim"),
        yaml_str(
            &e.encoder_dim
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ),
    );
    map.insert(
        yaml_str("num_encoder_layers"),
        yaml_str(
            &e.num_encoder_layers
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ),
    );
    map.insert(
        yaml_str("query_head_dim"),
        yaml_str(
            &e.query_head_dim
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ),
    );
    map.insert(
        yaml_str("value_head_dim"),
        yaml_str(
            &e.value_head_dim
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ),
    );
    map.insert(
        yaml_str("num_heads"),
        yaml_str(
            &e.num_heads
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ),
    );
    map.insert(
        yaml_str("feedforward_multiple"),
        yaml_str(
            &e.feedforward_multiple
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ),
    );
    map.insert(
        yaml_str("conv_params"),
        yaml_str(
            &e.conv_params
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ),
    );
    map.insert(yaml_str("activation"), yaml_str(&e.activation));
    map.insert(yaml_str("causal_frontend"), Yaml::Bool(e.causal_frontend));
    map.insert(yaml_str("chunk_size"), serde_yaml::to_value(&e.chunk_size)?);
    map.insert(
        yaml_str("window_size"),
        serde_yaml::to_value(&e.window_size)?,
    );
    map.insert(
        yaml_str("_target_"),
        yaml_str("gigaam.encoder.ZapformerEncoder"),
    );
    map.insert(yaml_str("dual_mode"), Yaml::Bool(true));
    map.insert(yaml_str("flash_attn"), Yaml::Bool(false));
    Ok(Yaml::Mapping(map))
}

fn yaml_head(head: &crate::config::RnntHeadConfig) -> Yaml {
    let mut decoder = Mapping::new();
    decoder.insert(
        yaml_str("pred_hidden"),
        serde_yaml::to_value(head.pred_hidden).unwrap(),
    );
    decoder.insert(
        yaml_str("num_classes"),
        serde_yaml::to_value(head.num_classes).unwrap(),
    );
    decoder.insert(
        yaml_str("pred_rnn_layers"),
        serde_yaml::to_value(head.pred_rnn_layers).unwrap(),
    );
    let mut joint = Mapping::new();
    joint.insert(
        yaml_str("enc_hidden"),
        serde_yaml::to_value(head.enc_hidden).unwrap(),
    );
    joint.insert(
        yaml_str("pred_hidden"),
        serde_yaml::to_value(head.pred_hidden).unwrap(),
    );
    joint.insert(
        yaml_str("joint_hidden"),
        serde_yaml::to_value(head.joint_hidden).unwrap(),
    );
    joint.insert(
        yaml_str("num_classes"),
        serde_yaml::to_value(head.num_classes).unwrap(),
    );
    let mut map = Mapping::new();
    map.insert(yaml_str("_target_"), yaml_str("gigaam.decoder.RNNTHead"));
    map.insert(
        yaml_str("num_classes"),
        serde_yaml::to_value(head.num_classes).unwrap(),
    );
    map.insert(yaml_str("decoder"), Yaml::Mapping(decoder));
    map.insert(yaml_str("joint"), Yaml::Mapping(joint));
    Yaml::Mapping(map)
}

fn build_yaml(
    spec: &ModelSpec,
    prefix: &str,
    vocabulary: &[String],
    vocab_file: &str,
    tokenizer_file: &str,
    future_context_ms: u32,
) -> Result<String> {
    let mut root = Mapping::new();
    root.insert(yaml_str("model_name"), yaml_str(prefix));
    root.insert(yaml_str("encoder_autocast_dtype"), yaml_str("float32"));

    let mut pre = Mapping::new();
    pre.insert(
        yaml_str("_target_"),
        yaml_str("gigaam.preprocess.FeatureExtractor"),
    );
    pre.insert(yaml_str("sample_rate"), serde_yaml::to_value(16000)?);
    pre.insert(yaml_str("features"), serde_yaml::to_value(64)?);
    pre.insert(yaml_str("win_length"), serde_yaml::to_value(320)?);
    pre.insert(yaml_str("hop_length"), serde_yaml::to_value(160)?);
    pre.insert(yaml_str("n_fft"), serde_yaml::to_value(320)?);
    pre.insert(yaml_str("mel_scale"), yaml_str("htk"));
    pre.insert(yaml_str("mel_norm"), Yaml::Null);
    pre.insert(yaml_str("center"), Yaml::Bool(false));
    pre.insert(yaml_str("lowfreq"), serde_yaml::to_value(0)?);
    pre.insert(yaml_str("highfreq"), serde_yaml::to_value(8000)?);
    root.insert(yaml_str("preprocessor"), Yaml::Mapping(pre));

    root.insert(yaml_str("encoder"), yaml_encoder(spec)?);

    let mut heads = Mapping::new();
    if let Some(raw) = &spec.heads.raw {
        heads.insert(yaml_str("raw"), yaml_head(raw));
    }
    if let Some(e2e) = &spec.heads.e2e {
        heads.insert(yaml_str("e2e"), yaml_head(e2e));
    }
    root.insert(yaml_str("heads"), Yaml::Mapping(heads));

    let mut decodings = Mapping::new();
    for (name, head) in [("raw", &spec.heads.raw), ("e2e", &spec.heads.e2e)] {
        let Some(head) = head else { continue };
        let decoding = spec.decodings.e2e.as_ref().or(spec.decodings.raw.as_ref());
        let max_symbols = match name {
            "e2e" => spec.decodings.e2e.as_ref(),
            _ => spec.decodings.raw.as_ref().or(decoding),
        }
        .map(|d| d.max_symbols_per_step)
        .unwrap_or(10);
        let mut entry = Mapping::new();
        entry.insert(
            yaml_str("_target_"),
            yaml_str("gigaam.decoding.RNNTGreedyDecoding"),
        );
        entry.insert(
            yaml_str("model_path"),
            yaml_str(match name {
                "e2e" => tokenizer_file,
                _ => tokenizer_file,
            }),
        );
        entry.insert(
            yaml_str("max_symbols_per_step"),
            serde_yaml::to_value(max_symbols)?,
        );
        if name == "e2e" {
            entry.insert(
                yaml_str("vocabulary"),
                Yaml::Sequence(vocabulary.iter().map(|p| yaml_str(p)).collect()),
            );
            entry.insert(yaml_str("vocabulary_file"), yaml_str(vocab_file));
        }
        let _ = head;
        decodings.insert(yaml_str(name), Yaml::Mapping(entry));
    }
    root.insert(yaml_str("decodings"), Yaml::Mapping(decodings));

    let mut streaming = Mapping::new();
    let contexts = spec
        .streaming
        .contexts
        .iter()
        .map(|context| {
            let mut entry = Mapping::new();
            entry.insert(
                yaml_str("future_context_ms"),
                serde_yaml::to_value(context.future_context_ms).unwrap(),
            );
            entry.insert(
                yaml_str("left_context"),
                serde_yaml::to_value(context.left_context).unwrap(),
            );
            Yaml::Mapping(entry)
        })
        .collect::<Vec<_>>();
    streaming.insert(yaml_str("contexts"), Yaml::Sequence(contexts));
    root.insert(yaml_str("streaming"), Yaml::Mapping(streaming));

    if let Some(language) = &spec.language {
        let mut lang = Mapping::new();
        lang.insert(
            yaml_str("embedding_dim"),
            serde_yaml::to_value(language.embedding_dim)?,
        );
        lang.insert(
            yaml_str("num_slots"),
            serde_yaml::to_value(language.num_slots)?,
        );
        lang.insert(yaml_str("languages"), yaml_seq(&language.languages));
        let mut film = Mapping::new();
        film.insert(yaml_str("enabled"), Yaml::Bool(language.film_enabled));
        film.insert(
            yaml_str("every_n"),
            serde_yaml::to_value(language.film_every_n)?,
        );
        lang.insert(yaml_str("film"), Yaml::Mapping(film));
        let mut fusion = Mapping::new();
        fusion.insert(
            yaml_str("enabled"),
            Yaml::Bool(language.late_fusion_enabled),
        );
        fusion.insert(
            yaml_str("hidden"),
            serde_yaml::to_value(language.late_fusion_hidden)?,
        );
        lang.insert(yaml_str("late_fusion"), Yaml::Mapping(fusion));
        root.insert(yaml_str("language_conditioning"), Yaml::Mapping(lang));
    }

    root.insert(yaml_str("onnx_fc"), yaml_seq(&["e2e", "raw"]));
    root.insert(
        yaml_str("onnx_future_context_ms"),
        serde_yaml::to_value(future_context_ms)?,
    );
    root.insert(yaml_str("onnx_default_language"), Yaml::Null);

    Ok(serde_yaml::to_string(&Yaml::Mapping(root))?)
}

/// Export the FP32 bundle (frontend, step, RNN-T heads, vocabulary, YAML,
/// manifest and provenance). Quantized step graphs are produced by the caller
/// via the quantizer module so `--int8`/`--int4` share the same pipeline.
pub fn export_bundle(
    snapshot: &Path,
    output_dir: &Path,
    options: &ExportOptions,
) -> Result<ExportSummary> {
    let spec = ModelSpec::load(snapshot)?;
    if !matches!(options.head.as_str(), "e2e" | "raw") {
        bail!("--head must be e2e or raw");
    }
    spec.context(options.future_context_ms)?;
    let weights = Weights::open(&snapshot.join("model.safetensors"))?;
    let prefix = bundle_prefix(&spec).to_string();

    let head_config = match options.head.as_str() {
        "e2e" => spec
            .heads
            .e2e
            .as_ref()
            .context("snapshot has no e2e RNN-T head")?,
        _ => spec
            .heads
            .raw
            .as_ref()
            .context("snapshot has no raw RNN-T head")?,
    };
    let decoding = match options.head.as_str() {
        "e2e" => spec.decodings.e2e.as_ref(),
        _ => spec.decodings.raw.as_ref(),
    }
    .context("snapshot has no decoding config for the selected head")?;
    let tokenizer_path = snapshot.join(&decoding.model_path);
    let tokenizer = SentencePieceModel::load(&tokenizer_path).with_context(|| {
        format!(
            "cannot load tokenizer {} (from decodings.{}.model_path)",
            tokenizer_path.display(),
            options.head
        )
    })?;
    if tokenizer.len() + 1 != head_config.num_classes {
        bail!(
            "tokenizer {} has {} pieces but {} head declares {} classes (expected exactly one blank class)",
            tokenizer_path.display(),
            tokenizer.len(),
            options.head,
            head_config.num_classes
        );
    }

    fs::create_dir_all(output_dir)
        .with_context(|| format!("cannot create bundle directory {}", output_dir.display()))?;

    let frontend_file = format!("{prefix}_stream_frontend.onnx");
    let step_file = format!("{prefix}_stream_step.onnx");
    let decoder_file = format!("{prefix}_{}_decoder.onnx", options.head);
    let joint_file = format!("{prefix}_{}_joint.onnx", options.head);
    let vocab_file = format!("{prefix}_{}_vocabulary.txt", options.head);
    let tokenizer_name = format!("{prefix}_{}_tokenizer.model", options.head);
    let yaml_file = format!("{prefix}.yaml");
    let manifest_file = format!("{prefix}.streaming.json");
    let provenance_file = format!("{prefix}.provenance.json");

    let frontend_path = output_dir.join(&frontend_file);
    let FrontendInfo {
        state_shapes: front_states,
        ..
    } = build_frontend(&spec, &weights, &frontend_path)?;
    let step_path = output_dir.join(&step_file);
    let EncoderInfo {
        state_shapes: step_states,
        encoder_dim,
    } = build_encoder_step(&spec, &weights, &step_path)?;
    build_decoder(
        &spec,
        &options.head,
        &weights,
        &output_dir.join(&decoder_file),
    )?;
    build_joint(
        &spec,
        &options.head,
        &weights,
        &output_dir.join(&joint_file),
    )?;

    let vocabulary = tokenizer.vocabulary();
    let vocab_text = vocabulary.join("\n") + "\n";
    fs::write(output_dir.join(&vocab_file), vocab_text)?;
    fs::copy(&tokenizer_path, output_dir.join(&tokenizer_name))
        .with_context(|| format!("cannot copy tokenizer into {}", output_dir.display()))?;

    let yaml = build_yaml(
        &spec,
        &prefix,
        &vocabulary,
        &vocab_file,
        &tokenizer_name,
        options.future_context_ms,
    )?;
    fs::write(output_dir.join(&yaml_file), yaml)?;

    let manifest = StreamingManifest {
        model_name: prefix.clone(),
        future_context_ms: options.future_context_ms,
        batched: false,
        whole: None,
        subsampling_factor: 4,
        frame_shift_ms: 40.0,
        encoder_dim,
        frontend: StatefulGraph {
            file: frontend_file.clone(),
            states: state_specs(&front_states),
        },
        step: FileRef {
            file: step_file.clone(),
        },
        states: state_specs(&step_states),
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(output_dir.join(&manifest_file), manifest_json)?;

    let provenance = serde_json::json!({
        "tool": "transcribe-srt-quantizer",
        "tool_version": env!("CARGO_PKG_VERSION"),
        "model_kind": spec.kind.as_str(),
        "model_name": spec.model_name,
        "bundle_prefix": prefix,
        "head": options.head,
        "future_context_ms": options.future_context_ms,
        "snapshot_config_sha256": sha256_file(&snapshot.join("config.json"))?,
        "snapshot_weights_sha256": sha256_file(&snapshot.join("model.safetensors"))?,
        "tokenizer_source": decoding.model_path,
        "tokenizer_sha256": sha256_file(&tokenizer_path)?,
        "vocabulary_len": vocabulary.len(),
        "num_classes": head_config.num_classes,
    });
    fs::write(
        output_dir.join(&provenance_file),
        serde_json::to_string_pretty(&provenance)?,
    )?;

    let mut files = vec![
        frontend_path,
        step_path,
        output_dir.join(&decoder_file),
        output_dir.join(&joint_file),
        output_dir.join(&vocab_file),
        output_dir.join(&tokenizer_name),
        output_dir.join(&yaml_file),
        output_dir.join(&manifest_file),
        output_dir.join(&provenance_file),
    ];
    if spec.kind == ModelKind::MultilingualV2Rnnt {
        // Keep the file list sorted deterministically for callers.
        files.sort();
    }

    Ok(ExportSummary {
        prefix,
        model_name: spec.model_name,
        output_dir: output_dir.to_path_buf(),
        files,
        num_classes: head_config.num_classes,
        vocabulary_len: vocabulary.len(),
    })
}
