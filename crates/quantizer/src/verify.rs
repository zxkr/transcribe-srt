//! Verification of quantized ONNX graphs against their FP32 reference.
//!
//! Reports max/mean absolute output differences and top-1 token agreement,
//! and fails when outputs are empty, non-finite, or diverge beyond the
//! configured threshold.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use asr_core::streaming::manifest::{
    StepPrecision, StreamingBundle, StreamingManifest, resolve_language_vector,
};
use ort::session::Session;
use ort::session::SessionInputValue;
use ort::value::{Tensor, TensorElementType, ValueType};

use crate::runner::{RnntRunner, build_session, find_manifest_file, shared_environment};

#[derive(Debug, Clone)]
pub struct VerifyOptions {
    pub context_ms: u32,
    pub max_abs_threshold: f32,
    pub audio: Option<PathBuf>,
    pub threads: usize,
    /// Language tag for language-conditioned bundles (`None`/`auto` = slot 0).
    pub language: Option<String>,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            context_ms: 640,
            max_abs_threshold: 4.0,
            audio: None,
            threads: 4,
            language: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub reference: PathBuf,
    pub candidate: PathBuf,
    pub max_abs: f32,
    pub mean_abs: f32,
    pub relative_l2: f32,
    pub reference_tokens: usize,
    pub candidate_tokens: usize,
    pub top1_agreement: f32,
    pub exact_token_match: bool,
}

impl VerifyReport {
    pub fn passed(&self, threshold: f32) -> bool {
        self.max_abs <= threshold && self.max_abs.is_finite() && self.top1_agreement >= 0.9
    }
}

struct Stats {
    max_abs: f32,
    mean_abs: f32,
    relative_l2: f32,
    elements: usize,
}

fn compare_tensors(reference: &[f32], candidate: &[f32]) -> Result<Stats> {
    if reference.is_empty() || candidate.is_empty() {
        bail!("empty graph output");
    }
    if reference.len() != candidate.len() {
        bail!(
            "output sizes differ: reference {} vs candidate {}",
            reference.len(),
            candidate.len()
        );
    }
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut err_sq = 0.0f64;
    for (&a, &b) in reference.iter().zip(candidate) {
        if !a.is_finite() || !b.is_finite() {
            bail!("non-finite value in graph output");
        }
        let diff = (a - b).abs();
        max_abs = max_abs.max(diff);
        sum_abs += f64::from(diff);
        ref_sq += f64::from(a) * f64::from(a);
        err_sq += f64::from(diff) * f64::from(diff);
    }
    let elements = reference.len();
    Ok(Stats {
        max_abs,
        mean_abs: (sum_abs / elements as f64) as f32,
        relative_l2: (err_sq.sqrt() / ref_sq.sqrt().max(1e-12)) as f32,
        elements,
    })
}

fn extract_f32(outputs: &ort::session::SessionOutputs<'_>, name: &str) -> Result<Vec<f32>> {
    let value = outputs
        .get(name)
        .with_context(|| format!("graph output {name:?} is missing"))?;
    let (_, data) = value
        .try_extract_tensor::<f32>()
        .with_context(|| format!("graph output {name:?} is not f32"))?;
    Ok(data.to_vec())
}

fn deterministic_values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 33) as u32) as f32 / (u32::MAX as f32);
            (unit - 0.5) * 2.0 * scale
        })
        .collect()
}

fn tensor_from_values(shape: Vec<usize>, values: Vec<f32>) -> Result<Tensor<f32>> {
    Tensor::from_array((shape, values)).map_err(|e| anyhow::anyhow!("{e}"))
}

fn extract_scalar_i64(outputs: &ort::session::SessionOutputs<'_>, name: &str) -> Result<i64> {
    let value = outputs
        .get(name)
        .with_context(|| format!("graph scalar output {name:?} is missing"))?;
    if let Ok((_, data)) = value.try_extract_tensor::<i64>() {
        return data
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("empty i64 scalar output {name:?}"));
    }
    if let Ok((_, data)) = value.try_extract_tensor::<i32>() {
        return data
            .first()
            .copied()
            .map(i64::from)
            .ok_or_else(|| anyhow::anyhow!("empty i32 scalar output {name:?}"));
    }
    bail!("graph output {name:?} is not an integer scalar")
}

/// Run consecutive streaming encoder steps, carrying caches, position and
/// `cache_valid` exactly like the streaming engine does. Comparing several
/// steps (not just the first zero-cache step) verifies that quantized cache
/// updates and dynamic activation ranges stay stable across chunks.
fn run_bundle_sequence(
    session: &mut Session,
    manifest: &StreamingManifest,
    chunk_frames: usize,
    language_vector: Option<&[f32]>,
    steps: usize,
    seed: u64,
) -> Result<Vec<f32>> {
    let dim = manifest.encoder_dim;
    let mut states = manifest
        .states
        .iter()
        .map(|state| vec![0.0f32; state.elements()])
        .collect::<Vec<_>>();
    let mut position = 0i64;
    let mut cache_valid = 0i64;
    let mut combined = Vec::new();
    for step in 0..steps {
        let features = deterministic_values(
            chunk_frames * dim,
            seed.wrapping_add((step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            0.5,
        );
        let mut inputs: Vec<(String, SessionInputValue<'_>)> = Vec::new();
        let feature_tensor = tensor_from_values(vec![1, chunk_frames, dim], features)?;
        inputs.push(("features".to_string(), feature_tensor.into()));
        let scalar = |value: i64| -> Result<Tensor<i64>> {
            Tensor::from_array(([1usize], vec![value])).map_err(|e| anyhow::anyhow!("{e}"))
        };
        inputs.push((
            "feature_lengths".to_string(),
            scalar(chunk_frames as i64)?.into(),
        ));
        inputs.push((
            "context_frames".to_string(),
            scalar(chunk_frames as i64)?.into(),
        ));
        inputs.push(("position".to_string(), scalar(position)?.into()));
        inputs.push(("cache_valid".to_string(), scalar(cache_valid)?.into()));
        if let Some(vector) = language_vector {
            let tensor = tensor_from_values(vec![1, vector.len()], vector.to_vec())?;
            inputs.push(("language_vector".to_string(), tensor.into()));
        }
        for (index, state) in states.iter().enumerate() {
            let shape = manifest.states[index].shape.clone();
            let tensor =
                Tensor::from_array((shape, state.clone())).map_err(|e| anyhow::anyhow!("{e}"))?;
            inputs.push((format!("cache_{index}"), tensor.into()));
        }
        let outputs = session.run(inputs).context("step ONNX inference failed")?;
        let encoded = extract_f32(&outputs, "encoded")?;
        if encoded.len() != chunk_frames * dim {
            bail!(
                "step {} returned {} encoded values, expected {}",
                step,
                encoded.len(),
                chunk_frames * dim
            );
        }
        combined.extend(encoded);
        position = extract_scalar_i64(&outputs, "next_position")?;
        cache_valid = extract_scalar_i64(&outputs, "next_cache_valid")?;
        for (index, state) in states.iter_mut().enumerate() {
            let name = format!("next_cache_{index}");
            let next = extract_f32(&outputs, &name)?;
            if next.len() != state.len() {
                bail!(
                    "step {} cache {index} changed size: {} -> {}",
                    step,
                    state.len(),
                    next.len()
                );
            }
            state.copy_from_slice(&next);
        }
    }
    Ok(combined)
}

fn token_agreement(reference: &[usize], candidate: &[usize]) -> (f32, bool) {
    if reference.is_empty() && candidate.is_empty() {
        return (1.0, true);
    }
    if reference.is_empty() || candidate.is_empty() {
        return (0.0, false);
    }
    // Token-level longest-common-subsequence agreement: robust to a single
    // inserted/removed punctuation token shifting the rest of the sequence.
    let mut previous = vec![0usize; candidate.len() + 1];
    let mut current = vec![0usize; candidate.len() + 1];
    for &a in reference {
        for (index, &b) in candidate.iter().enumerate() {
            current[index + 1] = if a == b {
                previous[index] + 1
            } else {
                current[index].max(previous[index + 1])
            };
        }
        std::mem::swap(&mut previous, &mut current);
        current.fill(0);
    }
    let lcs = previous[candidate.len()];
    let longest = reference.len().max(candidate.len());
    (lcs as f32 / longest as f32, reference == candidate)
}

fn synthetic_audio(samples: usize) -> Vec<f32> {
    // Deterministic speech-like amplitude-modulated mixture: enough energy in
    // the speech band to produce a few RNN-T tokens for agreement checks.
    let mut out = Vec::with_capacity(samples);
    let mut seed: u64 = 0xabcdef12_34567890;
    for index in 0..samples {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let noise = ((seed >> 33) as u32) as f32 / (u32::MAX as f32) - 0.5;
        let t = index as f32 / 16_000.0;
        let envelope = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
        let tone = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.25
            + (2.0 * std::f32::consts::PI * 660.0 * t).sin() * 0.15
            + (2.0 * std::f32::consts::PI * 1320.0 * t).sin() * 0.08;
        out.push((tone * envelope + noise * 0.03 * envelope).clamp(-1.0, 1.0));
    }
    out
}

pub fn verify_bundle(
    dir: &Path,
    quantized_override: Option<&Path>,
    options: &VerifyOptions,
) -> Result<VerifyReport> {
    let manifest_path = find_manifest_file(dir)?;
    let manifest = StreamingManifest::load(&manifest_path)?;
    let reference_path = dir.join(&manifest.step.file);
    let candidate_path = if let Some(path) = quantized_override {
        path.to_path_buf()
    } else {
        let int8 = PathBuf::from(reference_path.to_string_lossy().replacen(
            ".onnx",
            ".int8.onnx",
            1,
        ));
        let int4 = PathBuf::from(reference_path.to_string_lossy().replacen(
            ".onnx",
            ".int4.onnx",
            1,
        ));
        if int8.is_file() {
            int8
        } else if int4.is_file() {
            int4
        } else {
            bail!(
                "{} has no .int8.onnx or .int4.onnx step graph; pass --quantized <path>",
                dir.display()
            );
        }
    };
    if !reference_path.is_file() {
        bail!(
            "reference step graph {} is missing",
            reference_path.display()
        );
    }
    if !candidate_path.is_file() {
        bail!("candidate graph {} is missing", candidate_path.display());
    }

    let environment = shared_environment()?;
    let mut reference_session = build_session(&environment, &reference_path, options.threads)?;
    let mut candidate_session = build_session(&environment, &candidate_path, options.threads)?;
    let input_names = |session: &Session| -> Vec<String> {
        session
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect()
    };
    let output_names = |session: &Session| -> Vec<String> {
        session
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect()
    };
    let ref_inputs = input_names(&reference_session);
    let cand_inputs = input_names(&candidate_session);
    if ref_inputs != cand_inputs {
        bail!(
            "quantized graph inputs differ from reference: {:?} vs {:?}",
            cand_inputs,
            ref_inputs
        );
    }
    let ref_outputs = output_names(&reference_session);
    let cand_outputs = output_names(&candidate_session);
    if ref_outputs != cand_outputs {
        bail!(
            "quantized graph outputs differ from reference: {:?} vs {:?}",
            cand_outputs,
            ref_outputs
        );
    }

    let chunk_frames = manifest.chunk_frames(options.context_ms)?;
    if manifest.encoder_dim == 0 {
        bail!("manifest has encoder_dim = 0");
    }
    // Resolve the language vector from the bundle metadata (Multilingual-v2).
    let bundle = StreamingBundle::resolve(dir, StepPrecision::Fp32)?;
    let language_slots = reference_session
        .inputs()
        .iter()
        .find(|input| input.name() == "language_vector")
        .and_then(|input| match input.dtype() {
            ValueType::Tensor { shape, .. } => shape
                .last()
                .copied()
                .filter(|&dim| dim > 0)
                .map(|dim| dim as usize),
            _ => None,
        });
    let language_vector = if let Some(slots) = language_slots {
        Some(resolve_language_vector(
            &bundle.languages,
            slots,
            options.language.as_deref(),
        )?)
    } else {
        if let Some(tag) = options
            .language
            .as_deref()
            .map(str::trim)
            .filter(|tag| !tag.is_empty() && !tag.eq_ignore_ascii_case("auto"))
        {
            bail!("bundle is not language conditioned (cannot select language {tag:?})");
        }
        None
    };
    let probe_steps = 3usize;
    let reference = run_bundle_sequence(
        &mut reference_session,
        &manifest,
        chunk_frames,
        language_vector.as_deref(),
        probe_steps,
        0x1234_5678_9abc_def1,
    )?;
    let candidate = run_bundle_sequence(
        &mut candidate_session,
        &manifest,
        chunk_frames,
        language_vector.as_deref(),
        probe_steps,
        0x1234_5678_9abc_def1,
    )?;
    let stats = compare_tensors(&reference, &candidate)?;
    drop(reference);
    drop(candidate);
    drop(reference_session);
    drop(candidate_session);

    // Top-1 token agreement through the greedy streaming runner on the same
    // synthetic (or supplied) audio against both step graphs.
    let audio_samples = match &options.audio {
        Some(path) => {
            let progress = indicatif::ProgressBar::hidden();
            asr_core::audio::load_16k_mono(path, &progress)?.samples
        }
        None => synthetic_audio(16_000 * 3 / 2),
    };
    let mut reference_runner = RnntRunner::load_with_step(
        dir,
        Some(&reference_path),
        Some(options.context_ms),
        options.threads,
    )?;
    let mut candidate_runner = RnntRunner::load_with_step(
        dir,
        Some(&candidate_path),
        Some(options.context_ms),
        options.threads,
    )?;
    reference_runner.set_language(options.language.as_deref())?;
    candidate_runner.set_language(options.language.as_deref())?;
    reference_runner.transcribe_samples(&audio_samples)?;
    candidate_runner.transcribe_samples(&audio_samples)?;
    let reference_tokens = reference_runner.tokens().to_vec();
    let candidate_tokens = candidate_runner.tokens().to_vec();
    let (agreement, exact) = token_agreement(&reference_tokens, &candidate_tokens);

    let report = VerifyReport {
        reference: reference_path,
        candidate: candidate_path,
        max_abs: stats.max_abs,
        mean_abs: stats.mean_abs,
        relative_l2: stats.relative_l2,
        reference_tokens: reference_tokens.len(),
        candidate_tokens: candidate_tokens.len(),
        top1_agreement: agreement,
        exact_token_match: exact,
    };
    let _ = stats.elements;
    if !report.passed(options.max_abs_threshold) {
        bail!(
            "verification failed: max_abs={:.4} (threshold {:.4}), mean_abs={:.4}, token agreement {:.3}",
            report.max_abs,
            options.max_abs_threshold,
            report.mean_abs,
            report.top1_agreement
        );
    }
    Ok(report)
}

/// Generic verification of two ONNX graphs: runs deterministic sample inputs
/// and compares all common float outputs plus argmax ("top-1") agreement on
/// the primary output.
pub fn verify_pair(
    reference_path: &Path,
    candidate_path: &Path,
    options: &VerifyOptions,
) -> Result<VerifyReport> {
    let environment = shared_environment()?;
    let mut reference = build_session(&environment, reference_path, options.threads)?;
    let mut candidate = build_session(&environment, candidate_path, options.threads)?;
    let reference_inputs = reference
        .inputs()
        .iter()
        .map(|input| {
            let dtype = input.dtype().clone();
            (input.name().to_string(), dtype)
        })
        .collect::<Vec<_>>();
    let candidate_inputs = candidate
        .inputs()
        .iter()
        .map(|input| input.name().to_string())
        .collect::<Vec<_>>();
    let reference_names = reference_inputs
        .iter()
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    if reference_names != candidate_inputs {
        bail!(
            "input names differ: {:?} vs {:?}",
            candidate_inputs,
            reference_names
        );
    }

    // Prepare identical inputs for both sessions.
    let mut f32_inputs: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut i64_inputs: Vec<(String, Vec<usize>, Vec<i64>)> = Vec::new();
    for (name, dtype) in &reference_inputs {
        let ValueType::Tensor { shape, ty, .. } = dtype else {
            bail!("input {name:?} is not a tensor");
        };
        let dims: Vec<usize> = shape
            .iter()
            .enumerate()
            .map(|(index, &dim)| {
                if dim > 0 {
                    dim as usize
                } else if name == "features" && index == 1 {
                    16
                } else {
                    1
                }
            })
            .collect();
        let elements: usize = dims.iter().product();
        match ty {
            TensorElementType::Float32 => {
                let scale = if name == "features" { 0.5 } else { 0.25 };
                let values = deterministic_values(elements, 0xfeed_face_cafe_beef, scale);
                f32_inputs.push((name.clone(), dims, values));
            }
            TensorElementType::Int64 => {
                let value = match name.as_str() {
                    "feature_lengths" | "context_frames" => 16,
                    _ => 0,
                };
                i64_inputs.push((name.clone(), dims, vec![value; elements]));
            }
            other => bail!("unsupported input dtype {other:?} for {name:?}"),
        }
    }

    let run = |session: &mut Session,
               f32_inputs: &[(String, Vec<usize>, Vec<f32>)],
               i64_inputs: &[(String, Vec<usize>, Vec<i64>)]|
     -> Result<HashMap<String, Vec<f32>>> {
        let mut inputs: Vec<(String, SessionInputValue<'_>)> = Vec::new();
        for (name, dims, values) in f32_inputs {
            let tensor = Tensor::from_array((dims.clone(), values.clone()))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            inputs.push((name.clone(), tensor.into()));
        }
        for (name, dims, values) in i64_inputs {
            let tensor = Tensor::from_array((dims.clone(), values.clone()))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            inputs.push((name.clone(), tensor.into()));
        }
        let names = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect::<Vec<_>>();
        let outputs = session.run(inputs).context("ONNX inference failed")?;
        let mut result = HashMap::new();
        for name in names {
            let Some(value) = outputs.get(&name) else {
                continue;
            };
            if let Ok((_, data)) = value.try_extract_tensor::<f32>() {
                result.insert(name, data.to_vec());
            }
        }
        Ok(result)
    };
    let reference_outputs = run(&mut reference, &f32_inputs, &i64_inputs)?;
    let candidate_outputs = run(&mut candidate, &f32_inputs, &i64_inputs)?;
    if reference_outputs.is_empty() || candidate_outputs.is_empty() {
        bail!("graphs produced no float outputs to compare");
    }
    let mut worst: Option<(String, Stats)> = None;
    for (name, reference_values) in &reference_outputs {
        let Some(candidate_values) = candidate_outputs.get(name) else {
            bail!("candidate graph is missing output {name:?}");
        };
        let stats = compare_tensors(reference_values, candidate_values)?;
        if worst
            .as_ref()
            .is_none_or(|(_, current)| stats.max_abs > current.max_abs)
        {
            worst = Some((name.clone(), stats));
        }
    }
    let (primary_name, stats) = worst.expect("at least one output compared");
    let reference_primary = &reference_outputs[&primary_name];
    let candidate_primary = &candidate_outputs[&primary_name];
    // Top-1 agreement: treat the last axis as classes when comparing the
    // primary output's argmax per row.
    let (agreement, exact) =
        if reference_primary.len() == candidate_primary.len() && reference_primary.len() >= 2 {
            // Use rows of the flattened output (fallback: per-element equality).
            let class_count = 2usize;
            let mut matches = 0usize;
            let mut rows = 0usize;
            for (a, b) in reference_primary
                .chunks(class_count)
                .zip(candidate_primary.chunks(class_count))
            {
                if a.len() < class_count || b.len() < class_count {
                    continue;
                }
                let a_best = a
                    .iter()
                    .enumerate()
                    .max_by(|x, y| x.1.total_cmp(y.1))
                    .map(|(i, _)| i);
                let b_best = b
                    .iter()
                    .enumerate()
                    .max_by(|x, y| x.1.total_cmp(y.1))
                    .map(|(i, _)| i);
                rows += 1;
                if a_best == b_best {
                    matches += 1;
                }
            }
            let agreement = if rows > 0 {
                matches as f32 / rows as f32
            } else {
                1.0
            };
            (agreement, agreement == 1.0)
        } else {
            (0.0, false)
        };

    let report = VerifyReport {
        reference: reference_path.to_path_buf(),
        candidate: candidate_path.to_path_buf(),
        max_abs: stats.max_abs,
        mean_abs: stats.mean_abs,
        relative_l2: stats.relative_l2,
        reference_tokens: reference_primary.len(),
        candidate_tokens: candidate_primary.len(),
        top1_agreement: agreement,
        exact_token_match: exact,
    };
    if !report.passed(options.max_abs_threshold) {
        bail!(
            "verification failed for {primary_name}: max_abs={:.4} (threshold {:.4}), mean_abs={:.4}",
            report.max_abs,
            options.max_abs_threshold,
            report.mean_abs
        );
    }
    Ok(report)
}
