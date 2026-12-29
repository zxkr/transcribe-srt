//! In-memory streaming GigaAM-v4 E2E CTC engine.
//!
//! The engine follows the ONNX contract of the official
//! `GigaAMStreaming.to_onnx(dynamic_context=True)` export:
//!
//! ```text
//! frontend: [mel, counts, *frontend_states] -> [features, valid, *next_frontend]
//! encoder:  [features, valid, context_frames, position, state_valid, *caches]
//!           -> [encoded, valid, position, cache_valid, *next_caches]
//! ctc:      [encoded, lengths] -> [logits]
//! ```
//!
//! All tensors live in memory. The batch [`crate::gigaam::GigaAmEngine`] is
//! unaffected because its graphs have no cache inputs.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow, bail};
use ort::environment::Environment;
use ort::session::Session as OrtSession;
use ort::session::SessionInputValue;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, ValueType};

use crate::frontend::{MelFeatures, N_MELS};
use crate::streaming::endpoint::EndpointDetector;
use crate::streaming::manifest::{StateSpec, StepPrecision, StreamingBundle};
use crate::streaming::mel::StreamingMel;
use crate::streaming::text::TextAssembler;
use crate::streaming::vocab::CtcVocabulary;

#[derive(Debug, Clone)]
pub struct StreamingConfig {
    /// 160, 320 or 640 ms of future context per encoder step.
    pub future_context_ms: u32,
    /// Intra-op CPU threads for the encoder step graph.
    pub threads: usize,
    /// Encoder step precision (`*.int8.onnx`, `*.int4.onnx` or FP32).
    pub precision: StepPrecision,
    /// Optional language tag for Multilingual-v2 bundles (`None`/`auto` = slot 0).
    pub language: Option<String>,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            future_context_ms: 640,
            threads: 4,
            precision: StepPrecision::Int8,
            language: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamingOutput {
    /// Newly finalized text since the previous call.
    pub committed: String,
    /// Current uncommitted hypothesis for the active segment.
    pub partial: String,
    /// True when a pause ended a segment and `committed` is non-empty.
    pub endpoint: bool,
}

pub struct StreamingGigaAm {
    frontend: StatefulGraph,
    encoder: EncoderGraph,
    ctc: Option<CtcGraph>,
    rnnt: Option<RnntHead>,
    rnnt_state: RnntState,
    vocabulary: CtcVocabulary,
    mel: StreamingMel,

    future_context_ms: u32,
    chunk_frames: usize,
    mel_frames_per_step: usize,
    step_samples: usize,

    audio_pending: Vec<f32>,
    mel_pending: Vec<Vec<f32>>,
    assembler: TextAssembler,
    endpoint: EndpointDetector,
    previous_token: usize,
    language_vector: Option<Vec<f32>>,
    label: String,
}

impl StreamingGigaAm {
    pub fn load(dir: &Path, config: &StreamingConfig) -> Result<Self> {
        if config.threads == 0 {
            bail!("streaming inference needs at least one thread");
        }

        let bundle = StreamingBundle::resolve(dir, config.precision)?;
        if !bundle.contexts.contains(&config.future_context_ms) {
            bail!(
                "this streaming bundle supports future_context_ms {:?}, not {}",
                bundle.contexts,
                config.future_context_ms
            );
        }
        let chunk_frames = bundle.manifest.chunk_frames(config.future_context_ms)?;
        let mel_frames_per_step = bundle
            .manifest
            .mel_frames_per_step(config.future_context_ms)?;
        let step_samples = bundle.manifest.step_samples(config.future_context_ms)?;
        let vocabulary = CtcVocabulary::new(bundle.vocabulary.clone(), bundle.num_classes)?;

        let environment = shared_environment()?;

        let frontend = StatefulGraph::load(
            &environment,
            &bundle.frontend,
            1,
            &bundle.manifest.frontend.states,
            "frontend",
        )?;
        let encoder = EncoderGraph::load(
            &environment,
            &bundle.step,
            config.threads,
            &bundle.manifest.states,
        )?;

        // Resolve the language slot vector when the step graph is language
        // conditioned (Multilingual-v2). Slot 0 is `auto`, languages follow
        // the model YAML order starting at slot 1.
        let language_vector = if let Some(expected_slots) = encoder.language_input_len() {
            let slots = bundle.language_slots.unwrap_or(expected_slots);
            if slots != expected_slots {
                bail!(
                    "model YAML declares {slots} language slots but the encoder graph expects {expected_slots}"
                );
            }
            Some(crate::streaming::manifest::resolve_language_vector(
                &bundle.languages,
                slots,
                config.language.as_deref(),
            )?)
        } else {
            if let Some(language) = config.language.as_deref()
                && !language.trim().is_empty()
                && !language.eq_ignore_ascii_case("auto")
            {
                bail!(
                    "this streaming model is not language conditioned (cannot select language {language:?})"
                );
            }
            None
        };

        let (ctc, rnnt) = if let Some(ctc_path) = bundle.ctc.as_ref() {
            let ctc = CtcGraph::load(&environment, ctc_path)?;
            if vocabulary.blank() >= ctc.classes {
                bail!(
                    "CTC vocabulary blank {} does not fit the head's {} classes",
                    vocabulary.blank(),
                    ctc.classes
                );
            }
            (Some(ctc), None)
        } else {
            let decoder_path = bundle
                .decoder
                .as_ref()
                .context("RNN-T bundle is missing its decoder graph")?;
            let joint_path = bundle
                .joint
                .as_ref()
                .context("RNN-T bundle is missing its joint graph")?;
            let rnnt = RnntHead::load(
                &environment,
                decoder_path,
                joint_path,
                bundle.max_symbols_per_step,
            )?;
            if rnnt.classes != bundle.num_classes || vocabulary.blank() + 1 != rnnt.classes {
                bail!(
                    "RNN-T joint has {} classes but vocabulary has {} pieces ({} classes)",
                    rnnt.classes,
                    vocabulary.len(),
                    bundle.num_classes
                );
            }
            if rnnt.blank != vocabulary.blank() {
                bail!(
                    "RNN-T blank id {} differs from vocabulary blank {}",
                    rnnt.blank,
                    vocabulary.blank()
                );
            }
            (None, Some(rnnt))
        };

        let precision = config.precision.as_str().to_ascii_uppercase();
        let label = if rnnt.is_some() {
            if bundle
                .manifest
                .model_name
                .to_ascii_lowercase()
                .contains("multilingual")
            {
                format!(
                    "GigaAM-Multilingual-v2 RNN-T streaming ({} ms, {precision})",
                    config.future_context_ms
                )
            } else {
                format!(
                    "GigaAM-v4 RNN-T streaming ({} ms, {precision})",
                    config.future_context_ms
                )
            }
        } else {
            format!(
                "GigaAM-v4 E2E CTC streaming ({} ms, {precision})",
                config.future_context_ms
            )
        };

        let mut engine = Self {
            frontend,
            encoder,
            ctc,
            rnnt,
            rnnt_state: RnntState::default(),
            vocabulary,
            mel: StreamingMel::new(),
            future_context_ms: config.future_context_ms,
            chunk_frames,
            mel_frames_per_step,
            step_samples,
            audio_pending: Vec::with_capacity(step_samples),
            mel_pending: Vec::with_capacity(mel_frames_per_step),
            assembler: TextAssembler::new(),
            endpoint: EndpointDetector::default(),
            previous_token: 0,
            language_vector,
            label,
        };
        engine.reset_state();
        Ok(engine)
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn future_context_ms(&self) -> u32 {
        self.future_context_ms
    }

    /// Feed 16 kHz mono f32 samples. Arbitrary lengths are accepted; whole
    /// model steps are processed as soon as enough audio is available.
    pub fn push_samples(&mut self, samples: &[f32]) -> Result<StreamingOutput> {
        if samples.is_empty() {
            return Ok(StreamingOutput {
                committed: String::new(),
                partial: self.current_partial(),
                endpoint: false,
            });
        }

        self.audio_pending.extend_from_slice(samples);
        while self.audio_pending.len() >= self.step_samples {
            let mut chunk = self
                .audio_pending
                .drain(..self.step_samples)
                .collect::<Vec<_>>();
            let result = self.process_audio_chunk(&chunk);
            chunk.fill(0.0);
            result?;
        }

        let endpoint = self.endpoint.push(samples);
        let mut committed = String::new();
        if endpoint {
            committed = self.take_segment_text();
        }

        Ok(StreamingOutput {
            endpoint,
            partial: self.current_partial(),
            committed,
        })
    }

    /// Finalize the current utterance, commit all remaining text, and reset
    /// the streaming state for the next session.
    pub fn flush(&mut self) -> Result<String> {
        if !self.audio_pending.is_empty() {
            let remaining = self.audio_pending.len();
            self.audio_pending.resize(self.step_samples, 0.0);
            let mut chunk = self
                .audio_pending
                .drain(..self.step_samples)
                .collect::<Vec<_>>();
            if remaining > 0 {
                let result = self.process_audio_chunk(&chunk);
                chunk.fill(0.0);
                result?;
            } else {
                chunk.fill(0.0);
            }
        }

        if !self.mel_pending.is_empty() {
            let filler = self
                .mel_pending
                .last()
                .cloned()
                .unwrap_or_else(|| vec![0.0; N_MELS]);
            while self.mel_pending.len() < self.mel_frames_per_step {
                self.mel_pending.push(filler.clone());
            }
            let frames = std::mem::take(&mut self.mel_pending);
            self.run_mel_step(&frames)?;
        }

        let text = self.take_segment_text();
        self.reset_state();
        Ok(text)
    }

    fn current_partial(&self) -> String {
        if self.ctc.is_some() {
            self.assembler.partial().to_string()
        } else {
            self.vocabulary
                .decode_rnnt_tokens(&self.rnnt_state.tokens)
                .trim()
                .to_string()
        }
    }

    fn take_segment_text(&mut self) -> String {
        if self.ctc.is_some() {
            self.assembler.take_segment()
        } else {
            let text = self.vocabulary.decode_rnnt_tokens(&self.rnnt_state.tokens);
            self.rnnt_state.tokens.clear();
            text.trim().to_string()
        }
    }

    /// Clear audio buffers, text, endpoint state and all encoder caches.
    pub fn reset(&mut self) {
        self.reset_state();
    }

    fn reset_state(&mut self) {
        self.audio_pending.fill(0.0);
        self.audio_pending.clear();
        for frame in &mut self.mel_pending {
            frame.fill(0.0);
        }
        self.mel_pending.clear();
        self.mel.reset();
        self.assembler.clear();
        self.endpoint.reset();
        self.frontend.reset_states();
        self.encoder.reset_states();
        self.previous_token = self.vocabulary.blank();
        self.rnnt_state = RnntState::default();
    }

    fn process_audio_chunk(&mut self, samples: &[f32]) -> Result<()> {
        let mel = self
            .mel
            .push(samples)
            .context("streaming mel frontend failed")?;
        self.push_mel_frames(&mel)?;
        while self.mel_pending.len() >= self.mel_frames_per_step {
            let frames = self
                .mel_pending
                .drain(..self.mel_frames_per_step)
                .collect::<Vec<_>>();
            self.run_mel_step(&frames)?;
        }
        Ok(())
    }

    fn push_mel_frames(&mut self, mel: &MelFeatures) -> Result<()> {
        if mel.frames == 0 {
            return Ok(());
        }
        let channels = mel.values.len() / mel.frames;
        if channels != N_MELS {
            bail!("streaming mel produced {channels} channels, expected {N_MELS}");
        }
        for frame in 0..mel.frames {
            let mut values = Vec::with_capacity(N_MELS);
            for channel in 0..N_MELS {
                values.push(mel.values[channel * mel.frames + frame]);
            }
            self.mel_pending.push(values);
        }
        Ok(())
    }

    fn run_mel_step(&mut self, frames: &[Vec<f32>]) -> Result<()> {
        let frame_count = frames.len();
        if frame_count == 0 {
            return Ok(());
        }
        let channels = frames[0].len();
        let mut mel_values = vec![0.0f32; channels * frame_count];
        for (frame_index, frame) in frames.iter().enumerate() {
            for channel in 0..channels {
                mel_values[channel * frame_count + frame_index] = frame[channel];
            }
        }

        let features = self.frontend.run(&mel_values, channels, frame_count)?;
        let language_vector = self.language_vector.as_deref();
        let (encoded, encoded_channels, encoded_frames) = self.encoder.run(
            &features.data,
            features.frames,
            features.dim,
            self.chunk_frames,
            language_vector,
        )?;

        if let Some(ctc) = self.ctc.as_mut() {
            let logits = ctc.run(&encoded, encoded_channels, encoded_frames)?;
            let tokens = self.vocabulary.decode_greedy(
                &logits.data,
                logits.frames,
                logits.classes,
                &mut self.previous_token,
            );
            for token in tokens {
                if let Some(piece) = self.vocabulary.piece(token) {
                    self.assembler.push_piece(piece);
                }
            }
        } else if let Some(head) = self.rnnt.as_mut() {
            decode_rnnt_chunk(
                head,
                &mut self.rnnt_state,
                &encoded,
                encoded_channels,
                encoded_frames,
            )?;
        }
        Ok(())
    }
}

struct Features {
    data: Vec<f32>,
    /// Number of encoder-input frames (the frontend output's middle axis).
    frames: usize,
    /// Feature dimension (the frontend output's last axis).
    dim: usize,
}

/// A session whose only state is its manifest-declared cache tensors.
struct StatefulGraph {
    session: OrtSession,
    input_names: Vec<String>,
    output_names: Vec<String>,
    states: Vec<Vec<f32>>,
    state_specs: Vec<StateSpec>,
}

impl StatefulGraph {
    fn load(
        environment: &Environment,
        path: &Path,
        threads: usize,
        state_specs: &[StateSpec],
        role: &str,
    ) -> Result<Self> {
        let session = build_session(environment, path, threads)?;
        let input_names = session
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect::<Vec<_>>();
        let output_names = session
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect::<Vec<_>>();
        if input_names.len() != 2 + state_specs.len() {
            bail!(
                "streaming {role} graph {} has {} inputs, expected 2 fixed inputs + {} states (inputs: {})",
                path.display(),
                input_names.len(),
                state_specs.len(),
                input_names.join(", ")
            );
        }
        if output_names.len() != 2 + state_specs.len() {
            bail!(
                "streaming {role} graph {} has {} outputs, expected features, valid and {} states (outputs: {})",
                path.display(),
                output_names.len(),
                state_specs.len(),
                output_names.join(", ")
            );
        }
        let states = state_specs
            .iter()
            .map(StateSpec::zeros)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            session,
            input_names,
            output_names,
            states,
            state_specs: state_specs.to_vec(),
        })
    }

    fn reset_states(&mut self) {
        for (state, spec) in self.states.iter_mut().zip(&self.state_specs) {
            if state.len() == spec.elements() {
                state.fill(0.0);
            } else {
                *state = vec![0.0; spec.elements()];
            }
        }
    }

    /// Run the frontend: `[mel, counts, *states] -> [features, valid, *states]`.
    fn run(&mut self, mel: &[f32], channels: usize, frames: usize) -> Result<Features> {
        let mut inputs: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(self.input_names.len());
        let mel_tensor = Tensor::from_array(([1usize, channels, frames], mel.to_vec()))
            .map_err(|error| anyhow!("streaming frontend mel tensor: {error}"))?;
        inputs.push((self.input_names[0].clone(), mel_tensor.into()));
        let counts = Tensor::from_array(([1usize], vec![frames as i64]))
            .map_err(|error| anyhow!("streaming frontend counts tensor: {error}"))?;
        inputs.push((self.input_names[1].clone(), counts.into()));
        for (index, state) in self.states.iter().enumerate() {
            let spec = &self.state_specs[index];
            let tensor = Tensor::from_array((spec.shape.clone(), state.clone()))
                .map_err(|error| anyhow!("streaming frontend state {index}: {error}"))?;
            inputs.push((self.input_names[2 + index].clone(), tensor.into()));
        }

        let outputs = self
            .session
            .run(inputs)
            .context("streaming frontend ONNX inference failed")?;
        let (shape, data) = outputs
            .get(&self.output_names[0])
            .context("streaming frontend feature output disappeared")?
            .try_extract_tensor::<f32>()
            .context("streaming frontend features are not f32")?;
        if shape.len() != 3 {
            bail!("streaming frontend returned an unexpected feature shape");
        }
        let feature_frames = shape[1] as usize;
        let feature_dim = shape[2] as usize;
        let features = data.to_vec();
        if features.len() < feature_frames * feature_dim {
            bail!(
                "streaming frontend returned {} values for {feature_frames} x {feature_dim} features",
                features.len()
            );
        }

        for index in 0..self.states.len() {
            let name = &self.output_names[2 + index];
            let (_, next) = outputs
                .get(name)
                .with_context(|| format!("streaming frontend state output {name} disappeared"))?
                .try_extract_tensor::<f32>()
                .with_context(|| format!("streaming frontend state {name} is not f32"))?;
            if next.len() != self.states[index].len() {
                bail!(
                    "streaming frontend state {index} changed size: {} -> {}",
                    self.states[index].len(),
                    next.len()
                );
            }
            self.states[index].copy_from_slice(next);
        }

        Ok(Features {
            data: features,
            frames: feature_frames,
            dim: feature_dim,
        })
    }
}

struct EncoderGraph {
    session: OrtSession,
    input_names: Vec<String>,
    output_names: Vec<String>,
    states: Vec<Vec<f32>>,
    state_specs: Vec<StateSpec>,
    position: i64,
    cache_valid: i64,
    language_input_len: Option<usize>,
    expected_feature_dim: Option<usize>,
}

impl EncoderGraph {
    fn load(
        environment: &Environment,
        path: &Path,
        threads: usize,
        state_specs: &[StateSpec],
    ) -> Result<Self> {
        let session = build_session(environment, path, threads)?;
        let input_names = session
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect::<Vec<_>>();
        let output_names = session
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect::<Vec<_>>();
        let language_index = input_names
            .iter()
            .position(|name| name == "language_vector");
        let expected_inputs = 5 + state_specs.len() + usize::from(language_index.is_some());
        if input_names.len() != expected_inputs {
            bail!(
                "streaming encoder graph {} has {} inputs, expected 5 fixed inputs{} + {} caches (inputs: {})",
                path.display(),
                input_names.len(),
                if language_index.is_some() {
                    " + language_vector"
                } else {
                    ""
                },
                state_specs.len(),
                input_names.join(", ")
            );
        }
        let language_input_len = if let Some(index) = language_index {
            if index != 5 {
                bail!(
                    "streaming encoder graph {} places language_vector at input {index}, expected 5 ({})",
                    path.display(),
                    input_names.join(", ")
                );
            }
            match session.inputs()[index].dtype() {
                ValueType::Tensor { shape, .. } => {
                    shape.last().copied().filter(|&dim| dim > 0).map(|dim| dim as usize)
                }
                _ => None,
            }
            .with_context(|| {
                format!(
                    "streaming encoder graph {} has a language_vector input with an unknown slot count",
                    path.display()
                )
            })?
            .into()
        } else {
            None
        };
        if output_names.len() != 4 + state_specs.len() {
            bail!(
                "streaming encoder graph {} has {} outputs, expected encoded, valid, position, cache_valid + {} caches (outputs: {})",
                path.display(),
                output_names.len(),
                state_specs.len(),
                output_names.join(", ")
            );
        }
        let expected_feature_dim = match session.inputs()[0].dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 3 => {
                let dim = shape[2];
                (dim > 0).then_some(dim as usize)
            }
            _ => None,
        };
        let states = state_specs
            .iter()
            .map(StateSpec::zeros)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            session,
            input_names,
            output_names,
            states,
            state_specs: state_specs.to_vec(),
            position: 0,
            cache_valid: 0,
            language_input_len,
            expected_feature_dim,
        })
    }

    fn language_input_len(&self) -> Option<usize> {
        self.language_input_len
    }

    fn reset_states(&mut self) {
        for (state, spec) in self.states.iter_mut().zip(&self.state_specs) {
            if state.len() == spec.elements() {
                state.fill(0.0);
            } else {
                *state = vec![0.0; spec.elements()];
            }
        }
        self.position = 0;
        self.cache_valid = 0;
    }

    fn run(
        &mut self,
        features: &[f32],
        frames: usize,
        dim: usize,
        context_frames: usize,
        language_vector: Option<&[f32]>,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let mut inputs: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(self.input_names.len());
        if let Some(expected) = self.expected_feature_dim
            && dim != expected
        {
            bail!(
                "streaming frontend produced {dim} feature channels but the encoder graph expects {expected}"
            );
        }
        if features.len() < frames.saturating_mul(dim) {
            bail!(
                "streaming encoder received {} values for {frames} frames x {dim} channels",
                features.len()
            );
        }
        // The frontend emits channels-last features `[1, frames, dim]`, and
        // the encoder graph takes the same layout with `feature_lengths`
        // counting frames (not the feature dimension).
        let feature_tensor = Tensor::from_array(([1usize, frames, dim], features.to_vec()))
            .map_err(|error| anyhow!("streaming encoder feature tensor: {error}"))?;
        inputs.push((self.input_names[0].clone(), feature_tensor.into()));

        let scalar = |value: i64| -> Result<Tensor<i64>> {
            Tensor::from_array(([1usize], vec![value]))
                .map_err(|error| anyhow!("streaming encoder scalar tensor: {error}"))
        };
        inputs.push((self.input_names[1].clone(), scalar(frames as i64)?.into()));
        inputs.push((
            self.input_names[2].clone(),
            scalar(context_frames as i64)?.into(),
        ));
        inputs.push((self.input_names[3].clone(), scalar(self.position)?.into()));
        inputs.push((
            self.input_names[4].clone(),
            scalar(self.cache_valid)?.into(),
        ));
        let mut cache_input_offset = 5usize;
        if let Some(expected_slots) = self.language_input_len {
            let vector = language_vector
                .filter(|vector| !vector.is_empty())
                .with_context(|| "streaming encoder requires a language_vector input")?;
            if vector.len() != expected_slots {
                bail!(
                    "streaming encoder language_vector has {} slots, expected {expected_slots}",
                    vector.len()
                );
            }
            let tensor = Tensor::from_array(([1usize, expected_slots], vector.to_vec()))
                .map_err(|error| anyhow!("streaming encoder language tensor: {error}"))?;
            inputs.push((self.input_names[5].clone(), tensor.into()));
            cache_input_offset = 6;
        }

        for (index, state) in self.states.iter().enumerate() {
            let spec = &self.state_specs[index];
            let tensor = Tensor::from_array((spec.shape.clone(), state.clone()))
                .map_err(|error| anyhow!("streaming encoder cache {index}: {error}"))?;
            inputs.push((
                self.input_names[cache_input_offset + index].clone(),
                tensor.into(),
            ));
        }

        let outputs = self
            .session
            .run(inputs)
            .context("streaming encoder ONNX inference failed")?;

        let (shape, data) = outputs
            .get(&self.output_names[0])
            .context("streaming encoder output disappeared")?
            .try_extract_tensor::<f32>()
            .context("streaming encoder output is not f32")?;
        if shape.len() != 3 {
            bail!("streaming encoder returned an unexpected output shape");
        }
        let encoded_channels = shape[1] as usize;
        let encoded_frames = shape[2] as usize;
        let encoded = data.to_vec();
        if encoded.len() < encoded_channels * encoded_frames {
            bail!(
                "streaming encoder returned {} values for {encoded_channels} x {encoded_frames}",
                encoded.len()
            );
        }

        self.position = extract_scalar(
            outputs
                .get(&self.output_names[2])
                .context("streaming encoder position output disappeared")?,
        )?;
        self.cache_valid = extract_scalar(
            outputs
                .get(&self.output_names[3])
                .context("streaming encoder cache_valid output disappeared")?,
        )?;

        for index in 0..self.states.len() {
            let name = &self.output_names[4 + index];
            let (_, next) = outputs
                .get(name)
                .with_context(|| format!("streaming encoder cache output {name} disappeared"))?
                .try_extract_tensor::<f32>()
                .with_context(|| format!("streaming encoder cache {name} is not f32"))?;
            if next.len() != self.states[index].len() {
                bail!(
                    "streaming encoder cache {index} changed size: {} -> {}",
                    self.states[index].len(),
                    next.len()
                );
            }
            self.states[index].copy_from_slice(next);
        }

        Ok((encoded, encoded_channels, encoded_frames))
    }
}

#[derive(Default)]
struct RnntState {
    previous: Option<usize>,
    hidden: Option<(Vec<f32>, Vec<f32>)>,
    prediction: Option<Vec<f32>>,
    prediction_hidden: Option<(Vec<f32>, Vec<f32>)>,
    tokens: Vec<usize>,
}

struct RnntHead {
    decoder: OrtSession,
    joint: OrtSession,
    decoder_inputs: Vec<String>,
    decoder_outputs: Vec<String>,
    joint_inputs: Vec<String>,
    joint_output: String,
    hidden: usize,
    classes: usize,
    blank: usize,
    max_symbols: usize,
}

fn session_input_last_dim(session: &OrtSession, name: &str) -> Option<usize> {
    let input = session.inputs().iter().find(|input| input.name() == name)?;
    match input.dtype() {
        ValueType::Tensor { shape, .. } => shape
            .last()
            .copied()
            .filter(|&dim| dim > 0)
            .map(|dim| dim as usize),
        _ => None,
    }
}

fn session_output_last_dim(session: &OrtSession, name: &str) -> Option<usize> {
    let output = session
        .outputs()
        .iter()
        .find(|output| output.name() == name)?;
    match output.dtype() {
        ValueType::Tensor { shape, .. } => shape
            .last()
            .copied()
            .filter(|&dim| dim > 0)
            .map(|dim| dim as usize),
        _ => None,
    }
}

impl RnntHead {
    fn load(
        environment: &Environment,
        decoder_path: &Path,
        joint_path: &Path,
        max_symbols: usize,
    ) -> Result<Self> {
        let decoder = build_session(environment, decoder_path, 1)?;
        let joint = build_session(environment, joint_path, 1)?;
        let decoder_inputs = decoder
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect::<Vec<_>>();
        let decoder_outputs = decoder
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect::<Vec<_>>();
        let joint_inputs = joint
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect::<Vec<_>>();
        let joint_outputs = joint
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect::<Vec<_>>();
        if decoder_inputs.len() != 3 || decoder_outputs.len() != 3 {
            bail!(
                "RNN-T decoder {} has {} inputs and {} outputs, expected x, hi, ci -> dec, ho, co",
                decoder_path.display(),
                decoder_inputs.len(),
                decoder_outputs.len()
            );
        }
        if joint_inputs.len() != 2 || joint_outputs.len() != 1 {
            bail!(
                "RNN-T joint {} has {} inputs and {} outputs, expected enc, dec -> joint",
                joint_path.display(),
                joint_inputs.len(),
                joint_outputs.len()
            );
        }
        let decoder_out_name = decoder_outputs
            .iter()
            .find(|name| name.as_str() == "dec")
            .cloned()
            .unwrap_or_else(|| decoder_outputs[0].clone());
        let hidden = session_input_last_dim(&decoder, "hi")
            .or_else(|| session_output_last_dim(&decoder, &decoder_out_name))
            .with_context(|| {
                format!(
                    "RNN-T decoder {} has no static hidden dimension",
                    decoder_path.display()
                )
            })?;
        let joint_out_name = joint_outputs
            .iter()
            .find(|name| name.as_str() == "joint")
            .cloned()
            .unwrap_or_else(|| joint_outputs[0].clone());
        let classes = session_output_last_dim(&joint, &joint_out_name).with_context(|| {
            format!(
                "RNN-T joint {} has no static class dimension",
                joint_path.display()
            )
        })?;
        if classes == 0 || hidden == 0 {
            bail!("RNN-T head has an empty hidden or class dimension");
        }
        Ok(Self {
            decoder,
            joint,
            decoder_inputs,
            decoder_outputs,
            joint_inputs,
            joint_output: joint_out_name,
            hidden,
            classes,
            blank: classes - 1,
            max_symbols,
        })
    }

    fn run_decoder(
        &mut self,
        x: i64,
        h: &[f32],
        c: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let hidden = self.hidden;
        let x_name = self.decoder_inputs[0].clone();
        let h_name = self.decoder_inputs[1].clone();
        let c_name = self.decoder_inputs[2].clone();
        let dec_name = self.decoder_outputs[0].clone();
        let ho_name = self.decoder_outputs[1].clone();
        let co_name = self.decoder_outputs[2].clone();
        let x_tensor = Tensor::from_array(([1usize, 1usize], vec![x]))
            .map_err(|error| anyhow!("RNN-T decoder x tensor: {error}"))?;
        let h_tensor = Tensor::from_array(([1usize, 1usize, hidden], h.to_vec()))
            .map_err(|error| anyhow!("RNN-T decoder h tensor: {error}"))?;
        let c_tensor = Tensor::from_array(([1usize, 1usize, hidden], c.to_vec()))
            .map_err(|error| anyhow!("RNN-T decoder c tensor: {error}"))?;
        let inputs: Vec<(String, SessionInputValue<'_>)> = vec![
            (x_name, x_tensor.into()),
            (h_name, h_tensor.into()),
            (c_name, c_tensor.into()),
        ];
        let outputs = self
            .decoder
            .run(inputs)
            .context("RNN-T decoder ONNX inference failed")?;
        let extract = |name: &str| -> Result<Vec<f32>> {
            let (_, data) = outputs
                .get(name)
                .with_context(|| format!("RNN-T decoder output {name} disappeared"))?
                .try_extract_tensor::<f32>()
                .with_context(|| format!("RNN-T decoder output {name} is not f32"))?;
            Ok(data.to_vec())
        };
        Ok((extract(&dec_name)?, extract(&ho_name)?, extract(&co_name)?))
    }

    fn run_joint(
        &mut self,
        encoded: &[f32],
        encoded_dim: usize,
        frames: usize,
        decoded: &[f32],
    ) -> Result<Vec<usize>> {
        let hidden = self.hidden;
        let enc_name = self.joint_inputs[0].clone();
        let dec_name = self.joint_inputs[1].clone();
        let out_name = self.joint_output.clone();
        let classes = self.classes;
        let enc_tensor = Tensor::from_array(([1usize, encoded_dim, frames], encoded.to_vec()))
            .map_err(|error| anyhow!("RNN-T joint enc tensor: {error}"))?;
        let dec_tensor = Tensor::from_array(([1usize, hidden, 1usize], decoded.to_vec()))
            .map_err(|error| anyhow!("RNN-T joint dec tensor: {error}"))?;
        let inputs: Vec<(String, SessionInputValue<'_>)> =
            vec![(enc_name, enc_tensor.into()), (dec_name, dec_tensor.into())];
        let outputs = self
            .joint
            .run(inputs)
            .context("RNN-T joint ONNX inference failed")?;
        let (_, data) = outputs
            .get(&out_name)
            .with_context(|| format!("RNN-T joint output {out_name} disappeared"))?
            .try_extract_tensor::<f32>()
            .with_context(|| "RNN-T joint output is not f32")?;
        if data.len() < frames * classes {
            bail!(
                "RNN-T joint returned {} values for {frames} frames x {classes} classes",
                data.len()
            );
        }
        let mut tokens = Vec::with_capacity(frames);
        for frame in 0..frames {
            let row = &data[frame * classes..(frame + 1) * classes];
            let (best, _) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("non-empty class row");
            tokens.push(best);
        }
        Ok(tokens)
    }
}

fn decode_rnnt_chunk(
    head: &mut RnntHead,
    state: &mut RnntState,
    encoded: &[f32],
    encoded_dim: usize,
    total_frames: usize,
) -> Result<()> {
    if head.max_symbols == 0 {
        return Ok(());
    }
    let window = 8usize;
    let mut position = 0usize;
    let mut repeats = 0usize;
    while position < total_frames {
        if state.prediction.is_none() {
            let (label, h, c) = match state.previous {
                None => (
                    head.blank as i64,
                    vec![0.0f32; head.hidden],
                    vec![0.0f32; head.hidden],
                ),
                Some(previous) => {
                    let (h, c) = state
                        .hidden
                        .clone()
                        .context("RNN-T decoder hidden state is missing")?;
                    (previous as i64, h, c)
                }
            };
            let (dec, ho, co) = head.run_decoder(label, &h, &c)?;
            state.prediction = Some(dec);
            state.prediction_hidden = Some((ho, co));
        }
        let count = window.min(total_frames - position);
        let mut slice = vec![0.0f32; encoded_dim * count];
        for dim in 0..encoded_dim {
            let source = dim * total_frames + position;
            slice[dim * count..(dim + 1) * count].copy_from_slice(&encoded[source..source + count]);
        }
        let prediction = state
            .prediction
            .clone()
            .expect("prediction was ensured above");
        let labels = head.run_joint(&slice, encoded_dim, count, &prediction)?;
        let emitted = labels
            .iter()
            .copied()
            .enumerate()
            .find(|(_, token)| *token != head.blank);
        match emitted {
            None => {
                position += count;
                repeats = 0;
            }
            Some((delta, token)) => {
                position += delta;
                repeats = if delta == 0 { repeats + 1 } else { 1 };
                state.tokens.push(token);
                state.previous = Some(token);
                state.hidden = state.prediction_hidden.take();
                state.prediction = None;
                state.prediction_hidden = None;
                if repeats >= head.max_symbols {
                    position += 1;
                    repeats = 0;
                }
            }
        }
    }
    Ok(())
}

struct CtcGraph {
    session: OrtSession,
    input_names: Vec<String>,
    output_name: String,
    has_lengths: bool,
    lengths_first: bool,
    classes: usize,
}

struct Logits {
    data: Vec<f32>,
    frames: usize,
    classes: usize,
}

impl CtcGraph {
    fn load(environment: &Environment, path: &Path) -> Result<Self> {
        let session = build_session(environment, path, 1)?;
        let input_names = session
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect::<Vec<_>>();
        let output_names = session
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect::<Vec<_>>();
        if !(1..=2).contains(&input_names.len()) || output_names.len() != 1 {
            bail!(
                "streaming CTC head {} has {} inputs and {} outputs, expected 1 or 2 inputs and 1 output (inputs: {}; outputs: {})",
                path.display(),
                input_names.len(),
                output_names.len(),
                input_names.join(", "),
                output_names.join(", ")
            );
        }
        let has_lengths = input_names.len() == 2;
        let lengths_first = has_lengths && input_names[0].to_ascii_lowercase().contains("len");
        // The output vocabulary size is only known after the first run, but
        // the graph metadata carries the static class dimension when present.
        let classes = output_shape_last_dim(&session).unwrap_or(0);
        Ok(Self {
            session,
            input_names,
            output_name: output_names[0].clone(),
            has_lengths,
            lengths_first,
            classes,
        })
    }

    fn run(&mut self, encoded: &[f32], channels: usize, frames: usize) -> Result<Logits> {
        let encoded_tensor = Tensor::from_array(([1usize, channels, frames], encoded.to_vec()))
            .map_err(|error| anyhow!("streaming CTC encoded tensor: {error}"))?;
        let lengths = Tensor::from_array(([1usize], vec![frames as i64]))
            .map_err(|error| anyhow!("streaming CTC lengths tensor: {error}"))?;
        let inputs: Vec<(String, SessionInputValue<'_>)> = if !self.has_lengths {
            vec![(self.input_names[0].clone(), encoded_tensor.into())]
        } else if self.lengths_first {
            vec![
                (self.input_names[0].clone(), lengths.into()),
                (self.input_names[1].clone(), encoded_tensor.into()),
            ]
        } else {
            vec![
                (self.input_names[0].clone(), encoded_tensor.into()),
                (self.input_names[1].clone(), lengths.into()),
            ]
        };
        let outputs = self
            .session
            .run(inputs)
            .context("streaming CTC ONNX inference failed")?;
        let (shape, data) = outputs
            .get(&self.output_name)
            .context("streaming CTC output disappeared")?
            .try_extract_tensor::<f32>()
            .context("streaming CTC output is not f32")?;
        if shape.len() != 3 {
            bail!("streaming CTC returned an unexpected logits shape");
        }
        let frames = shape[1] as usize;
        let classes = shape[2] as usize;
        if classes == 0 {
            bail!("streaming CTC returned an empty vocabulary dimension");
        }
        if self.classes != 0 && self.classes != classes {
            bail!(
                "streaming CTC class count changed between steps: {} -> {classes}",
                self.classes
            );
        }
        self.classes = classes;
        let data = data.to_vec();
        if data.len() < frames * classes {
            bail!(
                "streaming CTC returned {} values for {frames} frames x {classes} classes",
                data.len()
            );
        }
        Ok(Logits {
            data,
            frames,
            classes,
        })
    }
}

/// ONNX Runtime allows only one environment per process. Reuse it so a
/// model or context-size change can reload sessions in place.
fn shared_environment() -> Result<Environment> {
    static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);
    let mut guard = ENVIRONMENT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(environment) = guard.as_ref() {
        return Ok(environment.clone());
    }
    let environment = ort::init()
        .with_name("gigaam-streaming")
        .build()
        .context("could not initialize ONNX Runtime")?;
    *guard = Some(environment.clone());
    Ok(environment)
}

fn build_session(environment: &Environment, path: &Path, threads: usize) -> Result<OrtSession> {
    OrtSession::builder(environment)
        .map_err(|error| anyhow!("could not create a streaming session builder: {error}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|error| anyhow!("could not set streaming graph optimization: {error}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|error| anyhow!("could not set streaming intra-op threads: {error}"))?
        .with_inter_threads(1)
        .map_err(|error| anyhow!("could not set streaming inter-op threads: {error}"))?
        .with_memory_pattern(false)
        .map_err(|error| anyhow!("could not disable streaming memory pattern: {error}"))?
        .commit_from_file(path)
        .with_context(|| format!("could not load streaming ONNX graph {}", path.display()))
}

fn extract_scalar(value: &ort::value::DynValue) -> Result<i64> {
    if let Ok((_, data)) = value.try_extract_tensor::<i64>() {
        return data
            .first()
            .copied()
            .ok_or_else(|| anyhow!("streaming encoder returned an empty i64 scalar"));
    }
    if let Ok((_, data)) = value.try_extract_tensor::<i32>() {
        return data
            .first()
            .copied()
            .map(i64::from)
            .ok_or_else(|| anyhow!("streaming encoder returned an empty i32 scalar"));
    }
    bail!("streaming encoder returned a non-integer position/state tensor")
}

fn output_shape_last_dim(session: &OrtSession) -> Option<usize> {
    let output = session.outputs().first()?;
    match output.dtype() {
        ValueType::Tensor { shape, .. } => shape
            .last()
            .copied()
            .filter(|dim| *dim > 0)
            .map(|dim| dim as usize),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_to_640ms() {
        let config = StreamingConfig::default();
        assert_eq!(config.future_context_ms, 640);
        assert_eq!(config.precision, StepPrecision::Int8);
    }
}
