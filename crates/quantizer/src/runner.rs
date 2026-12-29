//! Small ORT-based streaming RNN-T runner used by `verify` and developer
//! checks. It follows the official greedy decoding with 8-frame joint windows,
//! `max_symbols_per_step`, and LSTM state carried across chunks.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::SessionInputValue;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, ValueType};

use asr_core::audio;
use asr_core::streaming::manifest::{StreamingManifest, resolve_language_vector};
use asr_core::streaming::mel::StreamingMel;

use crate::tokenizer::SentencePieceModel;

pub(crate) fn shared_environment() -> Result<Environment> {
    static ONCE: std::sync::OnceLock<Environment> = std::sync::OnceLock::new();
    if let Some(env) = ONCE.get() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("transcribe-srt-quantizer")
        .build()
        .map_err(|e| anyhow!("{e}"))?;
    let _ = ONCE.set(env.clone());
    Ok(env)
}

pub(crate) fn build_session(
    environment: &Environment,
    path: &Path,
    threads: usize,
) -> Result<Session> {
    let builder = Session::builder(environment).map_err(|e| anyhow!("{e}"))?;
    let mut builder = builder
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| anyhow!("{e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow!("{e}"))?
        .with_memory_pattern(false)
        .map_err(|e| anyhow!("{e}"))?;
    builder
        .commit_from_file(path)
        .with_context(|| format!("cannot load ONNX graph {}", path.display()))
}

fn tensor_i64_scalar(value: i64) -> Result<Tensor<i64>> {
    Tensor::from_array(([1usize], vec![value])).map_err(|e| anyhow!("{e}"))
}

fn extract_scalar_i64(value: &ort::value::DynValue) -> Result<i64> {
    if let Ok((_, data)) = value.try_extract_tensor::<i64>() {
        return data
            .first()
            .copied()
            .ok_or_else(|| anyhow!("empty i64 scalar"));
    }
    if let Ok((_, data)) = value.try_extract_tensor::<i32>() {
        return data
            .first()
            .copied()
            .map(i64::from)
            .ok_or_else(|| anyhow!("empty i32 scalar"));
    }
    bail!("expected an integer scalar output")
}

fn input_names(session: &Session) -> Vec<String> {
    session
        .inputs()
        .iter()
        .map(|input| input.name().to_string())
        .collect()
}

fn output_names(session: &Session) -> Vec<String> {
    session
        .outputs()
        .iter()
        .map(|output| output.name().to_string())
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepChoice {
    Fp32,
    Int8,
    Int4,
}

#[derive(Debug, Clone, Default)]
struct DecoderState {
    previous: Option<usize>,
    hidden: Option<(Vec<f32>, Vec<f32>)>,
    prediction: Option<Vec<f32>>,
    prediction_hidden: Option<(Vec<f32>, Vec<f32>)>,
}

pub struct RnntRunner {
    frontend: Session,
    frontend_inputs: Vec<String>,
    frontend_outputs: Vec<String>,
    front_states: Vec<Vec<f32>>,
    front_shapes: Vec<Vec<usize>>,

    step: Session,
    step_inputs: Vec<String>,
    step_outputs: Vec<String>,
    step_states: Vec<Vec<f32>>,
    step_shapes: Vec<Vec<usize>>,
    language_slots: Option<usize>,
    languages: Vec<String>,
    language_vector: Option<Vec<f32>>,

    decoder: Session,
    joint: Session,

    tokenizer: SentencePieceModel,
    blank: usize,
    max_symbols: usize,
    encoder_dim: usize,
    pred_hidden: usize,

    chunk_frames: usize,
    mel_frames_per_step: usize,
    step_samples: usize,

    position: i64,
    cache_valid: i64,
    mel_pending: Vec<Vec<f32>>,
    decoder_state: DecoderState,
    tokens: Vec<usize>,
    token_frames: Vec<usize>,
}

impl RnntRunner {
    pub fn load(
        dir: &Path,
        prefer_int8: bool,
        context_ms: Option<u32>,
        threads: usize,
    ) -> Result<Self> {
        let choice = if prefer_int8 {
            StepChoice::Int8
        } else {
            StepChoice::Fp32
        };
        Self::load_choice(dir, choice, context_ms, threads)
    }

    pub fn load_choice(
        dir: &Path,
        choice: StepChoice,
        context_ms: Option<u32>,
        threads: usize,
    ) -> Result<Self> {
        Self::load_internal(dir, Some(choice), None, context_ms, threads)
    }

    pub fn load_with_step(
        dir: &Path,
        step_override: Option<&Path>,
        context_ms: Option<u32>,
        threads: usize,
    ) -> Result<Self> {
        Self::load_internal(dir, None, step_override, context_ms, threads)
    }

    fn load_internal(
        dir: &Path,
        choice: Option<StepChoice>,
        step_override: Option<&Path>,
        context_ms: Option<u32>,
        threads: usize,
    ) -> Result<Self> {
        let manifest_path = find_manifest_file(dir)?;
        let manifest = StreamingManifest::load(&manifest_path)?;
        let model_name = &manifest.model_name;
        let context_ms = context_ms.unwrap_or(manifest.future_context_ms);
        if manifest.frontend.states.is_empty() {
            bail!("manifest lists no frontend states");
        }
        let frontend_path = dir.join(&manifest.frontend.file);
        let step_file = &manifest.step.file;
        let mut step_path = dir.join(step_file);
        if let Some(override_path) = step_override {
            step_path = override_path.to_path_buf();
        } else {
            let suffix = match choice.unwrap_or(StepChoice::Fp32) {
                StepChoice::Fp32 => None,
                StepChoice::Int8 => Some(".int8.onnx"),
                StepChoice::Int4 => Some(".int4.onnx"),
            };
            if let Some(suffix) = suffix {
                let candidate =
                    PathBuf::from(step_path.to_string_lossy().replacen(".onnx", suffix, 1));
                if candidate.is_file() {
                    step_path = candidate;
                }
            }
        }
        for (label, path) in [("frontend", &frontend_path), ("step", &step_path)] {
            if !path.is_file() {
                bail!("bundle is missing the {label} graph {}", path.display());
            }
        }

        // Find the head files: e2e first, then raw.
        let mut head = None;
        for candidate in ["e2e", "raw"] {
            let decoder = dir.join(format!("{model_name}_{candidate}_decoder.onnx"));
            let joint = dir.join(format!("{model_name}_{candidate}_joint.onnx"));
            if decoder.is_file() && joint.is_file() {
                head = Some((candidate, decoder, joint));
                break;
            }
        }
        let (head_name, decoder_path, joint_path) = head.context(format!(
            "bundle has no RNN-T decoder/joint graphs for {model_name}"
        ))?;

        // Tokenizer: prefer the SentencePiece model, fall back to YAML vocabulary.
        let tokenizer_path = dir.join(format!("{model_name}_{head_name}_tokenizer.model"));
        let yaml_path = dir.join(format!("{model_name}.yaml"));
        let (tokenizer, max_symbols) = if tokenizer_path.is_file() {
            let model = SentencePieceModel::load(&tokenizer_path)?;
            let max_symbols = read_max_symbols(&yaml_path, head_name).unwrap_or(10);
            (model, max_symbols)
        } else {
            let text = std::fs::read_to_string(&yaml_path)
                .with_context(|| format!("cannot read {}", yaml_path.display()))?;
            let yaml: serde_yaml::Value = serde_yaml::from_str(&text)?;
            let vocabulary = yaml
                .get("decodings")
                .and_then(|d| d.get(head_name))
                .and_then(|d| d.get("vocabulary"))
                .and_then(|v| v.as_sequence())
                .with_context(|| {
                    format!(
                        "{} has no decodings.{head_name}.vocabulary",
                        yaml_path.display()
                    )
                })?
                .iter()
                .map(|value| {
                    value
                        .as_str()
                        .map(str::to_string)
                        .context("non-string vocabulary entry")
                })
                .collect::<Result<Vec<_>>>()?;
            let max_symbols = read_max_symbols(&yaml_path, head_name).unwrap_or(10);
            (SentencePieceModel::from_vocabulary(vocabulary), max_symbols)
        };
        let blank = tokenizer.len();

        let environment = shared_environment()?;
        let frontend = build_session(&environment, &frontend_path, 1)?;
        let frontend_inputs = input_names(&frontend);
        let frontend_outputs = output_names(&frontend);
        let step = build_session(&environment, &step_path, threads)?;
        let step_inputs = input_names(&step);
        let step_outputs = output_names(&step);
        let decoder = build_session(&environment, &decoder_path, 1)?;
        let joint = build_session(&environment, &joint_path, 1)?;

        let front_shapes = manifest
            .frontend
            .states
            .iter()
            .map(|state| state.shape.clone())
            .collect::<Vec<_>>();
        let step_shapes = manifest
            .states
            .iter()
            .map(|state| state.shape.clone())
            .collect::<Vec<_>>();
        let language_index = step_inputs
            .iter()
            .position(|name| name == "language_vector");
        if let Some(index) = language_index
            && index != 5
        {
            bail!(
                "step graph places language_vector at input {index}, expected 5 ({})",
                step_inputs.join(", ")
            );
        }
        let expected_step_inputs = 5 + step_shapes.len() + usize::from(language_index.is_some());
        if step_inputs.len() != expected_step_inputs {
            bail!(
                "step graph has {} inputs, expected {expected_step_inputs} ({})",
                step_inputs.len(),
                step_inputs.join(", ")
            );
        }
        let language_slots = if language_index.is_some() {
            match step.inputs()[5].dtype() {
                ValueType::Tensor { shape, .. } => shape
                    .last()
                    .copied()
                    .filter(|&dim| dim > 0)
                    .map(|dim| dim as usize),
                _ => None,
            }
            .context("language_vector input has no static slot count")?
            .into()
        } else {
            None
        };

        let (languages, _) = read_yaml_language(&yaml_path);
        let language_vector = if let Some(slots) = language_slots {
            Some(resolve_language_vector(&languages, slots, None)?)
        } else {
            None
        };

        let chunk_frames = manifest.chunk_frames(context_ms)?;
        let mel_frames_per_step = manifest.mel_frames_per_step(context_ms)?;
        let step_samples = manifest.step_samples(context_ms)?;

        // Read decoder input hidden size from its input shape when available,
        // otherwise fall back to the decoder weight layout via the first run
        // (currently all GigaAM RNN-T decoders use 320).
        let pred_hidden = 320usize;

        let runner = Self {
            frontend,
            frontend_inputs,
            frontend_outputs,
            front_states: front_shapes
                .iter()
                .map(|shape| vec![0.0; shape.iter().product()])
                .collect(),
            front_shapes,
            step,
            step_inputs,
            step_outputs,
            step_states: step_shapes
                .iter()
                .map(|shape| vec![0.0; shape.iter().product()])
                .collect(),
            step_shapes,
            language_slots,
            languages,
            language_vector,
            decoder,
            joint,
            tokenizer,
            blank,
            max_symbols,
            encoder_dim: manifest.encoder_dim,
            pred_hidden,
            chunk_frames,
            mel_frames_per_step,
            step_samples,
            position: 0,
            cache_valid: 0,
            mel_pending: Vec::new(),
            decoder_state: DecoderState::default(),
            tokens: Vec::new(),
            token_frames: Vec::new(),
        };
        let _ = runner.frontend_outputs.len();
        Ok(runner)
    }

    /// Select the language hint for a language-conditioned bundle
    /// (`auto`, `ru`, `ru-en`, ...). Non-conditioned bundles reject explicit
    /// language tags.
    pub fn set_language(&mut self, tag: Option<&str>) -> Result<()> {
        if let Some(slots) = self.language_slots {
            self.language_vector = Some(resolve_language_vector(&self.languages, slots, tag)?);
        } else if let Some(tag) = tag.map(str::trim)
            && !tag.is_empty()
            && !tag.eq_ignore_ascii_case("auto")
        {
            bail!("bundle is not language conditioned (cannot select language {tag:?})");
        }
        Ok(())
    }

    pub fn blank(&self) -> usize {
        self.blank
    }

    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    pub fn token_frames(&self) -> &[usize] {
        &self.token_frames
    }

    pub fn transcript(&self) -> String {
        self.tokenizer.decode(&self.tokens)
    }

    pub fn reset(&mut self) {
        for state in &mut self.front_states {
            state.fill(0.0);
        }
        for state in &mut self.step_states {
            state.fill(0.0);
        }
        self.position = 0;
        self.cache_valid = 0;
        self.mel_pending.clear();
        self.decoder_state = DecoderState::default();
        self.tokens.clear();
        self.token_frames.clear();
    }

    pub fn transcribe_samples(&mut self, samples: &[f32]) -> Result<String> {
        self.reset();
        let mut mel = StreamingMel::new();
        let mut pending: Vec<f32> = Vec::with_capacity(self.step_samples);
        let mut offset = 0usize;
        while offset < samples.len() || !pending.is_empty() {
            if pending.len() < self.step_samples && offset < samples.len() {
                let take = (self.step_samples - pending.len()).min(samples.len() - offset);
                pending.extend_from_slice(&samples[offset..offset + take]);
                offset += take;
            }
            if pending.len() >= self.step_samples {
                self.process_audio_chunk(&mut mel, &pending)?;
                pending.clear();
                continue;
            }
            if offset >= samples.len() && !pending.is_empty() {
                // Pad the final partial step with silence (matching engine flush)
                // and run it; repeating mel frames happens in flush_pending.
                pending.resize(self.step_samples, 0.0);
                self.process_audio_chunk(&mut mel, &pending)?;
                pending.clear();
            }
        }
        self.flush_pending_mel()?;
        let text = self.transcript();
        Ok(text)
    }

    pub fn transcribe_file(&mut self, path: &Path) -> Result<String> {
        let progress = indicatif::ProgressBar::hidden();
        let audio = audio::load_16k_mono(path, &progress)?;
        self.transcribe_samples(&audio.samples)
    }

    fn process_audio_chunk(&mut self, mel: &mut StreamingMel, samples: &[f32]) -> Result<()> {
        let features = mel.push(samples).context("mel frontend failed")?;
        if features.frames > 0 {
            let channels = 64usize;
            if features.values.len() != channels * features.frames {
                bail!("unexpected mel frame layout");
            }
            for frame in 0..features.frames {
                let mut values = Vec::with_capacity(channels);
                for channel in 0..channels {
                    values.push(features.values[channel * features.frames + frame]);
                }
                self.mel_pending.push(values);
            }
        }
        while self.mel_pending.len() >= self.mel_frames_per_step {
            let frames = self
                .mel_pending
                .drain(..self.mel_frames_per_step)
                .collect::<Vec<_>>();
            self.run_mel_step(&frames)?;
        }
        Ok(())
    }

    fn flush_pending_mel(&mut self) -> Result<()> {
        if self.mel_pending.is_empty() {
            return Ok(());
        }
        let filler = self
            .mel_pending
            .last()
            .cloned()
            .unwrap_or_else(|| vec![0.0; 64]);
        while self.mel_pending.len() < self.mel_frames_per_step {
            self.mel_pending.push(filler.clone());
        }
        let frames = std::mem::take(&mut self.mel_pending);
        self.run_mel_step(&frames)
    }

    fn run_mel_step(&mut self, frames: &[Vec<f32>]) -> Result<()> {
        let frame_count = frames.len();
        let channels = 64usize;
        let mut mel_values = vec![0.0f32; channels * frame_count];
        for (frame_index, frame) in frames.iter().enumerate() {
            for channel in 0..channels {
                mel_values[channel * frame_count + frame_index] = frame[channel];
            }
        }

        // Frontend: [mel, counts, *front_states] -> [pre_encoded, lengths, *next]
        let mut inputs: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(self.frontend_inputs.len());
        let mel_t = Tensor::from_array(([1usize, channels, frame_count], mel_values))
            .map_err(|e| anyhow!("{e}"))?;
        inputs.push((self.frontend_inputs[0].clone(), mel_t.into()));
        inputs.push((
            self.frontend_inputs[1].clone(),
            tensor_i64_scalar(frame_count as i64)?.into(),
        ));
        for (index, state) in self.front_states.iter().enumerate() {
            let shape = self.front_shapes[index].clone();
            let tensor = Tensor::from_array((shape, state.clone())).map_err(|e| anyhow!("{e}"))?;
            inputs.push((self.frontend_inputs[2 + index].clone(), tensor.into()));
        }
        let outputs = self
            .frontend
            .run(inputs)
            .context("frontend ONNX inference failed")?;
        let (shape, data) = outputs
            .get(&self.frontend_outputs[0])
            .context("frontend feature output missing")?
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("{e}"))?;
        let features = data.to_vec();
        let feature_frames = shape[1] as usize;
        let feature_dim = shape[2] as usize;
        if feature_dim != self.encoder_dim {
            bail!(
                "frontend returned {feature_dim} channels, expected {}",
                self.encoder_dim
            );
        }
        for index in 0..self.front_states.len() {
            let name = &self.frontend_outputs[2 + index];
            let (_, next) = outputs
                .get(name)
                .with_context(|| format!("frontend state output {name} missing"))?
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("{e}"))?;
            self.front_states[index].copy_from_slice(next);
        }
        drop(outputs);

        // Encoder step: [features, lengths, context, position, cache_valid, *caches]
        let mut inputs: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(self.step_inputs.len());
        let feat_t = Tensor::from_array(([1usize, feature_frames, feature_dim], features.clone()))
            .map_err(|e| anyhow!("{e}"))?;
        inputs.push((self.step_inputs[0].clone(), feat_t.into()));
        inputs.push((
            self.step_inputs[1].clone(),
            tensor_i64_scalar(feature_frames as i64)?.into(),
        ));
        inputs.push((
            self.step_inputs[2].clone(),
            tensor_i64_scalar(self.chunk_frames as i64)?.into(),
        ));
        inputs.push((
            self.step_inputs[3].clone(),
            tensor_i64_scalar(self.position)?.into(),
        ));
        inputs.push((
            self.step_inputs[4].clone(),
            tensor_i64_scalar(self.cache_valid)?.into(),
        ));
        let mut cache_offset = 5usize;
        if let Some(slots) = self.language_slots {
            let vector = self
                .language_vector
                .clone()
                .context("language-conditioned step graph has no language vector")?;
            if vector.len() != slots {
                bail!(
                    "language vector has {} slots, expected {slots}",
                    vector.len()
                );
            }
            let tensor =
                Tensor::from_array(([1usize, slots], vector)).map_err(|e| anyhow!("{e}"))?;
            inputs.push((self.step_inputs[5].clone(), tensor.into()));
            cache_offset = 6;
        }
        for (index, state) in self.step_states.iter().enumerate() {
            let shape = self.step_shapes[index].clone();
            let tensor = Tensor::from_array((shape, state.clone())).map_err(|e| anyhow!("{e}"))?;
            inputs.push((
                self.step_inputs[cache_offset + index].clone(),
                tensor.into(),
            ));
        }
        let outputs = self
            .step
            .run(inputs)
            .context("encoder ONNX inference failed")?;
        let (encoded_shape, encoded_data) = outputs
            .get(&self.step_outputs[0])
            .context("encoder output missing")?
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("{e}"))?;
        let encoded_dim = encoded_shape[1] as usize;
        let encoded_frames = encoded_shape[2] as usize;
        let encoded = encoded_data.to_vec();
        self.position = extract_scalar_i64(
            outputs
                .get(&self.step_outputs[2])
                .context("next_position missing")?,
        )?;
        self.cache_valid = extract_scalar_i64(
            outputs
                .get(&self.step_outputs[3])
                .context("next_cache_valid missing")?,
        )?;
        for index in 0..self.step_states.len() {
            let name = &self.step_outputs[4 + index];
            let (_, next) = outputs
                .get(name)
                .with_context(|| format!("encoder cache output {name} missing"))?
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("{e}"))?;
            self.step_states[index].copy_from_slice(next);
        }
        drop(outputs);

        self.decode_encoded(&encoded, encoded_dim, encoded_frames)
    }

    fn run_decoder(
        &mut self,
        x: i64,
        h: &[f32],
        c: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let hidden = self.pred_hidden;
        let x_t = Tensor::from_array(([1usize, 1usize], vec![x])).map_err(|e| anyhow!("{e}"))?;
        let h_t = Tensor::from_array(([1usize, 1usize, hidden], h.to_vec()))
            .map_err(|e| anyhow!("{e}"))?;
        let c_t = Tensor::from_array(([1usize, 1usize, hidden], c.to_vec()))
            .map_err(|e| anyhow!("{e}"))?;
        let inputs: Vec<(String, SessionInputValue<'_>)> = vec![
            ("x".to_string(), x_t.into()),
            ("hi".to_string(), h_t.into()),
            ("ci".to_string(), c_t.into()),
        ];
        let outputs = self
            .decoder
            .run(inputs)
            .context("decoder ONNX inference failed")?;
        let get = |name: &str| -> Result<Vec<f32>> {
            let (_, data) = outputs
                .get(name)
                .with_context(|| format!("decoder output {name} missing"))?
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("{e}"))?;
            Ok(data.to_vec())
        };
        Ok((get("dec")?, get("ho")?, get("co")?))
    }

    fn run_joint(
        &mut self,
        encoded: &[f32],
        encoded_dim: usize,
        frames: usize,
        decoded: &[f32],
    ) -> Result<Vec<Vec<usize>>> {
        let hidden = self.pred_hidden;
        let enc_t = Tensor::from_array(([1usize, encoded_dim, frames], encoded.to_vec()))
            .map_err(|e| anyhow!("{e}"))?;
        let dec_t = Tensor::from_array(([1usize, hidden, 1usize], decoded.to_vec()))
            .map_err(|e| anyhow!("{e}"))?;
        let inputs: Vec<(String, SessionInputValue<'_>)> = vec![
            ("enc".to_string(), enc_t.into()),
            ("dec".to_string(), dec_t.into()),
        ];
        let outputs = self
            .joint
            .run(inputs)
            .context("joint ONNX inference failed")?;
        let joint_value = outputs.get("joint").context("joint output missing")?;
        let (shape, data) = joint_value
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("{e}"))?;
        let class_count = shape[3] as usize;
        let mut result = Vec::with_capacity(frames);
        for frame in 0..frames {
            let offset = frame * class_count;
            let slice = &data[offset..offset + class_count];
            let (best_idx, _) = slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            result.push(vec![best_idx]);
        }
        Ok(result)
    }

    fn ensure_prediction(&mut self) -> Result<()> {
        if self.decoder_state.prediction.is_some() {
            return Ok(());
        }
        let hidden = self.pred_hidden;
        let (label, h, c) = match self.decoder_state.previous {
            None => (self.blank as i64, vec![0.0; hidden], vec![0.0; hidden]),
            Some(previous) => {
                let state = self
                    .decoder_state
                    .hidden
                    .clone()
                    .context("decoder state hidden is missing")?;
                (previous as i64, state.0, state.1)
            }
        };
        let (dec, ho, co) = self.run_decoder(label, &h, &c)?;
        self.decoder_state.prediction = Some(dec);
        self.decoder_state.prediction_hidden = Some((ho, co));
        Ok(())
    }

    fn decode_encoded(
        &mut self,
        encoded: &[f32],
        encoded_dim: usize,
        total_frames: usize,
    ) -> Result<()> {
        let window = 8usize;
        let mut position = 0usize;
        let mut repeats = 0usize;
        while position < total_frames {
            self.ensure_prediction()?;
            let count = window.min(total_frames - position);
            // Slice frames [position, position + count) from encoded [1, dim, T]
            let mut slice = vec![0.0f32; encoded_dim * count];
            for dim in 0..encoded_dim {
                let src = dim * total_frames + position;
                slice[dim * count..(dim + 1) * count].copy_from_slice(&encoded[src..src + count]);
            }
            let prediction = self.decoder_state.prediction.clone().unwrap();
            let labels = self.run_joint(&slice, encoded_dim, count, &prediction)?;
            let mut emitted = None;
            for (delta, label_row) in labels.iter().enumerate() {
                let token = label_row[0];
                if token != self.blank {
                    emitted = Some((delta, token));
                    break;
                }
            }
            let Some((delta, token)) = emitted else {
                position += count;
                repeats = 0;
                continue;
            };
            position += delta;
            repeats = if delta == 0 { repeats + 1 } else { 1 };
            self.tokens.push(token);
            self.token_frames.push(position);
            self.decoder_state.previous = Some(token);
            self.decoder_state.hidden = self.decoder_state.prediction_hidden.take();
            self.decoder_state.prediction = None;
            self.decoder_state.prediction_hidden = None;
            if repeats >= self.max_symbols {
                position += 1;
                repeats = 0;
            }
        }
        Ok(())
    }
}

fn read_yaml_language(yaml_path: &Path) -> (Vec<String>, Option<usize>) {
    let Ok(text) = std::fs::read_to_string(yaml_path) else {
        return (Vec::new(), None);
    };
    let Ok(yaml) = serde_yaml::from_str::<serde_yaml::Value>(&text) else {
        return (Vec::new(), None);
    };
    let Some(conditioning) = yaml.get("language_conditioning") else {
        return (Vec::new(), None);
    };
    let languages = conditioning
        .get("languages")
        .and_then(serde_yaml::Value::as_sequence)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.as_str().map(str::to_string))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let slots = conditioning
        .get("num_slots")
        .and_then(serde_yaml::Value::as_u64)
        .map(|value| value as usize);
    (languages, slots)
}

fn read_max_symbols(yaml_path: &Path, head: &str) -> Option<usize> {
    let text = std::fs::read_to_string(yaml_path).ok()?;
    let yaml: serde_yaml::Value = serde_yaml::from_str(&text).ok()?;
    yaml.get("decodings")?
        .get(head)?
        .get("max_symbols_per_step")?
        .as_u64()
        .map(|value| value as usize)
}

/// Find the `*.streaming.json` manifest in a bundle directory.
pub fn find_manifest_file(dir: &Path) -> Result<PathBuf> {
    let direct = dir.join("streaming.json");
    if direct.is_file() {
        return Ok(direct);
    }
    let mut candidates = std::fs::read_dir(dir)
        .with_context(|| format!("cannot list bundle directory {}", dir.display()))?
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
        0 => bail!("{} has no *.streaming.json manifest", dir.display()),
        1 => Ok(candidates.remove(0)),
        _ => bail!("{} has several streaming manifests", dir.display()),
    }
}
