use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use ort::environment::Environment;
use ort::session::Session as OrtSession;
use ort::session::SessionInputValue;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, TensorElementType, TensorRef, ValueType};

use crate::audio::TARGET_RATE;
use crate::frontend::{MelFeatures, MelFrontend};
use crate::model::{GigaAmHead, GigaAmSet};
use crate::pipeline::{AsrBackend, LocalWord};

/// GigaAM's prediction-network hidden size; the RNN-T decoder LSTM state is
/// `[1, 1, 320]` for every GigaAM generation.
const RNNT_PRED_HIDDEN: usize = 320;
/// Language-conditioning slot width for GigaAM-Multilingual-v2.
const LANGUAGE_VECTOR_DIM: usize = 32;

/// A token emitted at a specific encoder frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenFrame {
    pub id: usize,
    pub frame: usize,
}

/// GigaAM CTC / RNN-T vocabulary loaded from a `*vocab*.txt` file.
#[derive(Debug, Clone)]
pub struct Vocab {
    pieces: Vec<String>,
    blank: usize,
}

impl Vocab {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("could not read GigaAM vocabulary {}", path.display()))?;
        let mut entries =
            text.lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| {
                    let (piece, id) = line.rsplit_once(' ').with_context(|| {
                        format!("malformed vocabulary line in {}: {line:?}", path.display())
                    })?;
                    let id: usize = id.trim().parse().with_context(|| {
                        format!("invalid token id in {}: {line:?}", path.display())
                    })?;
                    Ok((id, piece.to_string()))
                })
                .collect::<Result<Vec<_>>>()?;
        if entries.is_empty() {
            bail!("GigaAM vocabulary {} is empty", path.display());
        }
        entries.sort_by_key(|(id, _)| *id);

        let max_id = entries.last().map(|(id, _)| *id).unwrap_or(0);
        let mut pieces = vec![String::new(); max_id + 1];
        let mut blank = None;
        for (id, piece) in entries {
            if piece == "<blk>" {
                blank = Some(id);
            }
            pieces[id] = piece;
        }

        Ok(Self {
            blank: blank.unwrap_or(pieces.len()),
            pieces,
        })
    }

    pub fn blank(&self) -> usize {
        self.blank
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn piece(&self, id: usize) -> Option<&str> {
        self.pieces.get(id).map(String::as_str)
    }
}

pub struct GigaAmEngine {
    graph: Graph,
    frontend: MelFrontend,
    vocab: Vocab,
    max_audio_samples: Option<usize>,
    threads: usize,
    label: String,
}

impl GigaAmEngine {
    pub fn load(
        set: &GigaAmSet,
        environment: Environment,
        threads: usize,
        language: Option<&str>,
    ) -> Result<Self> {
        if set.config.features_size != crate::frontend::N_MELS {
            bail!(
                "unsupported GigaAM feature size {} (expected {})",
                set.config.features_size,
                crate::frontend::N_MELS
            );
        }
        let vocab = Vocab::load(&set.vocab)?;
        let language_vector = resolve_language(set, language)?;

        let encoder = build_session(&environment, &set.graph, threads)?;
        let graph = if set.is_rnnt() {
            let decoder_path = set.decoder.as_ref().expect("checked by is_rnnt");
            let joint_path = set.joint.as_ref().expect("checked by is_rnnt");
            let decoder = build_session(&environment, decoder_path, 1)?;
            let joint = build_session(&environment, joint_path, 1)?;
            Graph::Rnnt(Box::new(RnntGraph::resolve(
                encoder,
                decoder,
                joint,
                language_vector.clone(),
                set.config.max_tokens_per_step,
            )?))
        } else {
            Graph::Ctc(CtcGraph::resolve(encoder, set.head)?)
        };

        let mut label = set.label();
        if language_vector.is_some() {
            let display =
                language.unwrap_or(set.config.default_language.as_deref().unwrap_or("auto"));
            label = format!("{label} [{display}]");
        }

        Ok(Self {
            graph,
            frontend: MelFrontend::new(),
            vocab,
            max_audio_samples: set.config.max_audio_samples,
            threads,
            label,
        })
    }

    fn transcribe_pcm(&mut self, pcm: &[f32], sample_rate: u32) -> Result<Vec<LocalWord>> {
        if sample_rate != TARGET_RATE {
            bail!("GigaAM expects {TARGET_RATE} Hz audio, got {sample_rate} Hz");
        }
        if let Some(max) = self.max_audio_samples
            && pcm.len() > max
        {
            bail!(
                "GigaAM chunk is {} samples long, above the model limit of {max}",
                pcm.len()
            );
        }

        let features = self
            .frontend
            .compute(pcm)
            .context("GigaAM feature extraction failed")?;
        if features.is_empty() {
            return Ok(Vec::new());
        }

        let blank = self.vocab.blank();
        let (tokens, encoded_len) = match &mut self.graph {
            Graph::Ctc(graph) => graph.decode(&features, blank)?,
            Graph::Rnnt(graph) => graph.decode(&features, blank)?,
        };
        if encoded_len == 0 || tokens.is_empty() {
            return Ok(Vec::new());
        }

        let duration_s = pcm.len() as f64 / f64::from(sample_rate);
        let frame_shift = duration_s / encoded_len as f64;
        Ok(group_tokens(&self.vocab, &tokens, frame_shift, duration_s))
    }
}

impl AsrBackend for GigaAmEngine {
    fn transcribe(&mut self, pcm: &[f32], sample_rate: u32) -> Result<Vec<LocalWord>> {
        self.transcribe_pcm(pcm, sample_rate)
    }

    fn label(&self) -> &str {
        &self.label
    }

    fn threads(&self) -> usize {
        self.threads
    }
}

fn build_session(environment: &Environment, path: &Path, threads: usize) -> Result<OrtSession> {
    OrtSession::builder(environment)
        .map_err(|error| anyhow!("could not create a GigaAM session builder: {error}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|error| anyhow!("could not set GigaAM graph optimization: {error}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|error| anyhow!("could not set GigaAM intra-op threads: {error}"))?
        .with_inter_threads(1)
        .map_err(|error| anyhow!("could not set GigaAM inter-op threads: {error}"))?
        .with_memory_pattern(false)
        .map_err(|error| anyhow!("could not disable GigaAM memory pattern: {error}"))?
        .commit_from_file(path)
        .with_context(|| format!("could not load GigaAM ONNX graph {}", path.display()))
}

enum Graph {
    Ctc(CtcGraph),
    Rnnt(Box<RnntGraph>),
}

struct CtcGraph {
    session: OrtSession,
    features_input: String,
    lengths_input: LengthInput,
    logits_output: String,
    lengths_output: Option<String>,
}

struct LengthInput {
    name: String,
    int64: bool,
}

/// Length tensors borrow stack storage, so callers keep the buffers alive across
/// `Session::run`.
struct LengthBuffers {
    int64: [i64; 1],
    int32: [i32; 1],
}

impl LengthBuffers {
    fn new(frames: usize) -> Self {
        Self {
            int64: [frames as i64],
            int32: [frames as i32],
        }
    }
}

fn push_length<'a>(
    inputs: &mut Vec<(String, SessionInputValue<'a>)>,
    input: &LengthInput,
    buffers: &'a LengthBuffers,
) -> Result<()> {
    if input.int64 {
        let tensor = TensorRef::from_array_view(([1usize], &buffers.int64[..]))
            .map_err(|error| anyhow!("GigaAM length tensor: {error}"))?;
        inputs.push((input.name.clone(), tensor.into()));
    } else {
        let tensor = TensorRef::from_array_view(([1usize], &buffers.int32[..]))
            .map_err(|error| anyhow!("GigaAM length tensor: {error}"))?;
        inputs.push((input.name.clone(), tensor.into()));
    }
    Ok(())
}

impl CtcGraph {
    fn resolve(session: OrtSession, head: GigaAmHead) -> Result<Self> {
        let features_input = pick_input(&session, &["features", "audio_signal"])
            .context("GigaAM CTC graph has no features input")?;
        let lengths_input = length_input(&session)?;
        let head_output = format!("{}_log_probs", head.as_str());
        let logits_output = pick_output(&session, &[head_output.as_str(), "log_probs"])
            .with_context(|| {
                format!(
                    "GigaAM CTC graph has no {} head output; available outputs: {}",
                    head.label(),
                    output_names(&session).join(", ")
                )
            })?;
        let lengths_output = find_output(&session, &["encoded_length", "encoded_len"]);

        Ok(Self {
            session,
            features_input,
            lengths_input,
            logits_output,
            lengths_output,
        })
    }

    fn decode(&mut self, features: &MelFeatures, blank: usize) -> Result<(Vec<TokenFrame>, usize)> {
        let frames = features.frames;
        let mels = features.values.len() / frames;
        let feature_tensor =
            TensorRef::from_array_view(([1usize, mels, frames], features.values.as_slice()))
                .map_err(|error| anyhow!("GigaAM feature tensor: {error}"))?;
        let buffers = LengthBuffers::new(frames);
        let mut inputs: Vec<(String, SessionInputValue<'_>)> = Vec::with_capacity(2);
        inputs.push((self.features_input.clone(), feature_tensor.into()));
        push_length(&mut inputs, &self.lengths_input, &buffers)?;

        let outputs = self
            .session
            .run(inputs)
            .context("GigaAM CTC ONNX inference failed")?;
        let logits = outputs
            .get(&self.logits_output)
            .context("GigaAM CTC output disappeared")?;
        let (shape, data) = logits
            .try_extract_tensor::<f32>()
            .context("GigaAM CTC logits are not f32")?;
        if shape.len() != 3 {
            bail!("GigaAM CTC graph returned an unexpected logits shape");
        }
        let output_frames = shape[1] as usize;
        let classes = shape[2] as usize;
        if classes == 0 {
            bail!("GigaAM CTC graph returned an empty vocabulary dimension");
        }
        if data.len() < output_frames * classes {
            bail!(
                "GigaAM CTC graph returned {} values for {output_frames} frames x {classes} classes",
                data.len()
            );
        }

        let encoded_len = match &self.lengths_output {
            Some(name) => outputs
                .get(name)
                .map(extract_lengths)
                .transpose()?
                .and_then(|lengths| lengths.first().copied())
                .unwrap_or(output_frames as i64),
            None => output_frames as i64,
        }
        .clamp(0, output_frames as i64) as usize;

        // Decode only the valid frames; batch-1 exports usually have no padding,
        // but the mask costs nothing and protects against padded graphs.
        Ok((ctc_collapse(data, encoded_len, classes, blank), encoded_len))
    }
}

struct RnntGraph {
    encoder: OrtSession,
    decoder: OrtSession,
    joint: OrtSession,
    features_input: String,
    lengths_input: LengthInput,
    language_input: Option<String>,
    language_vector: Option<Vec<f32>>,
    encoded_output: String,
    encoded_len_output: String,
    decoder_token_input: String,
    decoder_h_input: String,
    decoder_c_input: String,
    decoder_output: String,
    decoder_h_output: String,
    decoder_c_output: String,
    joint_enc_input: String,
    joint_dec_input: String,
    joint_output: String,
    max_tokens_per_step: usize,
}

impl RnntGraph {
    fn resolve(
        encoder: OrtSession,
        decoder: OrtSession,
        joint: OrtSession,
        language_vector: Option<Vec<f32>>,
        max_tokens_per_step: usize,
    ) -> Result<Self> {
        let features_input = pick_input(&encoder, &["audio_signal", "features"])
            .context("GigaAM RNN-T encoder has no audio_signal input")?;
        let lengths_input = length_input(&encoder)?;
        let language_input = find_input(&encoder, &["language_vector"]);
        if language_input.is_some() && language_vector.is_none() {
            bail!(
                "this GigaAM bundle requires a language_vector input but no language slots are configured"
            );
        }

        let encoded_output = pick_output(&encoder, &["encoded"]).with_context(|| {
            format!(
                "GigaAM RNN-T encoder has no encoded output; available outputs: {}",
                output_names(&encoder).join(", ")
            )
        })?;
        let encoded_len_output = pick_output(&encoder, &["encoded_len", "encoded_lengths"])
            .context("GigaAM RNN-T encoder has no encoded length output")?;

        let decoder_token_input =
            pick_input(&decoder, &["x"]).context("GigaAM RNN-T decoder has no token input")?;
        let decoder_h_input = pick_input(&decoder, &["h.1", "hi", "h_in"])
            .context("GigaAM RNN-T decoder has no hidden-state input")?;
        let decoder_c_input = pick_input(&decoder, &["c.1", "ci", "c_in"])
            .context("GigaAM RNN-T decoder has no cell-state input")?;
        let decoder_output =
            pick_output(&decoder, &["dec"]).context("GigaAM RNN-T decoder has no dec output")?;
        let decoder_h_output = pick_output(&decoder, &["h", "ho"])
            .context("GigaAM RNN-T decoder has no hidden-state output")?;
        let decoder_c_output = pick_output(&decoder, &["c", "co"])
            .context("GigaAM RNN-T decoder has no cell-state output")?;

        let joint_enc_input =
            pick_input(&joint, &["enc"]).context("GigaAM RNN-T joint has no encoder input")?;
        let joint_dec_input =
            pick_input(&joint, &["dec"]).context("GigaAM RNN-T joint has no decoder input")?;
        let joint_output =
            pick_output(&joint, &["joint"]).context("GigaAM RNN-T joint has no joint output")?;

        Ok(Self {
            encoder,
            decoder,
            joint,
            features_input,
            lengths_input,
            language_input,
            language_vector,
            encoded_output,
            encoded_len_output,
            decoder_token_input,
            decoder_h_input,
            decoder_c_input,
            decoder_output,
            decoder_h_output,
            decoder_c_output,
            joint_enc_input,
            joint_dec_input,
            joint_output,
            max_tokens_per_step: max_tokens_per_step.max(1),
        })
    }

    fn decode(&mut self, features: &MelFeatures, blank: usize) -> Result<(Vec<TokenFrame>, usize)> {
        let (encoded, dim, frames_out, encoded_len) = self.run_encoder(features)?;
        if encoded_len == 0 || dim == 0 {
            return Ok((Vec::new(), 0));
        }

        let mut tokens = Vec::new();
        let mut hidden = vec![0.0f32; RNNT_PRED_HIDDEN];
        let mut cell = vec![0.0f32; RNNT_PRED_HIDDEN];
        let mut prediction = self.run_decoder(blank as i64, &mut hidden, &mut cell)?;
        let mut frame_features = vec![0.0f32; dim];

        'frames: for frame in 0..encoded_len {
            for (channel, value) in frame_features.iter_mut().enumerate() {
                // `encoded` is [1, D, T]; channel stride is the raw frame count,
                // which can exceed `encoded_len` for causal/padded graphs.
                *value = encoded[channel * frames_out + frame];
            }
            let mut emitted = 0usize;
            loop {
                let logits = self.run_joint(&frame_features, &prediction)?;
                let token = argmax(&logits);
                if token == blank {
                    continue 'frames;
                }
                tokens.push(TokenFrame { id: token, frame });
                emitted += 1;
                prediction = self.run_decoder(token as i64, &mut hidden, &mut cell)?;
                if emitted >= self.max_tokens_per_step {
                    continue 'frames;
                }
            }
        }

        Ok((tokens, encoded_len))
    }

    fn run_encoder(&mut self, features: &MelFeatures) -> Result<(Vec<f32>, usize, usize, usize)> {
        let frames = features.frames;
        let mels = features.values.len() / frames;
        let feature_tensor =
            TensorRef::from_array_view(([1usize, mels, frames], features.values.as_slice()))
                .map_err(|error| anyhow!("GigaAM feature tensor: {error}"))?;
        let buffers = LengthBuffers::new(frames);
        let mut inputs: Vec<(String, SessionInputValue<'_>)> = Vec::with_capacity(3);
        inputs.push((self.features_input.clone(), feature_tensor.into()));
        push_length(&mut inputs, &self.lengths_input, &buffers)?;

        if let (Some(name), Some(vector)) = (&self.language_input, &self.language_vector) {
            let language_tensor =
                TensorRef::from_array_view(([1usize, vector.len()], vector.as_slice()))
                    .map_err(|error| anyhow!("GigaAM language tensor: {error}"))?;
            inputs.push((name.clone(), language_tensor.into()));
        }

        let outputs = self
            .encoder
            .run(inputs)
            .context("GigaAM RNN-T encoder inference failed")?;
        let encoded = outputs
            .get(&self.encoded_output)
            .context("GigaAM RNN-T encoded output disappeared")?;
        let (shape, data) = encoded
            .try_extract_tensor::<f32>()
            .context("GigaAM RNN-T encoder output is not f32")?;
        if shape.len() != 3 {
            bail!("GigaAM RNN-T encoder returned an unexpected shape");
        }
        let dim = shape[1] as usize;
        let frames_out = shape[2] as usize;
        if data.len() < dim * frames_out {
            bail!(
                "GigaAM RNN-T encoder returned {} values for {dim} x {frames_out} frames",
                data.len()
            );
        }
        let encoded_len = outputs
            .get(&self.encoded_len_output)
            .map(extract_lengths)
            .transpose()?
            .and_then(|lengths| lengths.first().copied())
            .unwrap_or(frames_out as i64)
            .clamp(0, frames_out as i64) as usize;

        Ok((data.to_vec(), dim, frames_out, encoded_len))
    }

    fn run_decoder(
        &mut self,
        token: i64,
        hidden: &mut Vec<f32>,
        cell: &mut Vec<f32>,
    ) -> Result<Vec<f32>> {
        let hidden_size = hidden.len();
        let (prediction, next_hidden, next_cell) = {
            let token_tensor =
                TensorRef::from_array_view(([1usize, 1], std::slice::from_ref(&token)))
                    .map_err(|error| anyhow!("GigaAM decoder token tensor: {error}"))?;
            let hidden_tensor =
                TensorRef::from_array_view(([1usize, 1, hidden_size], hidden.as_slice()))
                    .map_err(|error| anyhow!("GigaAM decoder hidden tensor: {error}"))?;
            let cell_tensor =
                TensorRef::from_array_view(([1usize, 1, hidden_size], cell.as_slice()))
                    .map_err(|error| anyhow!("GigaAM decoder cell tensor: {error}"))?;

            let inputs: Vec<(String, SessionInputValue<'_>)> = vec![
                (self.decoder_token_input.clone(), token_tensor.into()),
                (self.decoder_h_input.clone(), hidden_tensor.into()),
                (self.decoder_c_input.clone(), cell_tensor.into()),
            ];
            let outputs = self
                .decoder
                .run(inputs)
                .context("GigaAM RNN-T decoder inference failed")?;
            let prediction = extract_f32(
                outputs
                    .get(&self.decoder_output)
                    .context("GigaAM decoder output disappeared")?,
            )?;
            let hidden = extract_f32(
                outputs
                    .get(&self.decoder_h_output)
                    .context("GigaAM decoder hidden output disappeared")?,
            )?;
            let cell = extract_f32(
                outputs
                    .get(&self.decoder_c_output)
                    .context("GigaAM decoder cell output disappeared")?,
            )?;
            (prediction, hidden, cell)
        };
        if next_hidden.len() != hidden.len() || next_cell.len() != cell.len() {
            bail!(
                "GigaAM decoder returned states of {} / {} values, expected {}",
                next_hidden.len(),
                next_cell.len(),
                hidden.len()
            );
        }
        *hidden = next_hidden;
        *cell = next_cell;
        Ok(prediction)
    }

    fn run_joint(&mut self, encoder_frame: &[f32], prediction: &[f32]) -> Result<Vec<f32>> {
        let enc_tensor =
            TensorRef::from_array_view(([1usize, encoder_frame.len(), 1], encoder_frame))
                .map_err(|error| anyhow!("GigaAM joint encoder tensor: {error}"))?;
        let dec_tensor = TensorRef::from_array_view(([1usize, prediction.len(), 1], prediction))
            .map_err(|error| anyhow!("GigaAM joint decoder tensor: {error}"))?;
        let inputs: Vec<(String, SessionInputValue<'_>)> = vec![
            (self.joint_enc_input.clone(), enc_tensor.into()),
            (self.joint_dec_input.clone(), dec_tensor.into()),
        ];
        let outputs = self
            .joint
            .run(inputs)
            .context("GigaAM RNN-T joint inference failed")?;
        extract_f32(
            outputs
                .get(&self.joint_output)
                .context("GigaAM joint output disappeared")?,
        )
    }
}

fn resolve_language(set: &GigaAmSet, language: Option<&str>) -> Result<Option<Vec<f32>>> {
    if !set.config.supports_language() {
        if let Some(language) = language {
            bail!(
                "--language {language} is only supported by GigaAM-Multilingual-v2; \
                 this bundle has no language conditioning"
            );
        }
        return Ok(None);
    }

    let requested = language
        .or(set.config.default_language.as_deref())
        .unwrap_or("auto");
    Ok(Some(language_vector(
        &set.config.language_slots,
        requested,
        LANGUAGE_VECTOR_DIM,
    )?))
}

/// Build the 32-dim language conditioning vector: a one-hot slot, averaged over
/// hyphen-separated codes (`ru-en`).
pub fn language_vector(
    slots: &BTreeMap<String, usize>,
    requested: &str,
    dimensions: usize,
) -> Result<Vec<f32>> {
    let codes = requested
        .split('-')
        .map(|code| code.trim().to_ascii_lowercase())
        .filter(|code| !code.is_empty())
        .collect::<Vec<_>>();
    if codes.is_empty() {
        bail!("empty --language value");
    }

    let mut vector = vec![0.0f32; dimensions];
    for code in &codes {
        let Some(slot) = slots.get(code) else {
            let mut supported = slots.keys().cloned().collect::<Vec<_>>();
            supported.sort();
            bail!(
                "unsupported language {code}; supported values: {}",
                supported.join(", ")
            );
        };
        if *slot >= dimensions {
            bail!("language slot {slot} for {code} exceeds the {dimensions}-dim language vector");
        }
        vector[*slot] += 1.0;
    }
    let count = codes.len() as f32;
    for value in &mut vector {
        *value /= count;
    }
    Ok(vector)
}

/// Greedy CTC collapse: `argmax` per frame, drop blanks, collapse repeats.
pub fn ctc_collapse(
    logits: &[f32],
    frames: usize,
    classes: usize,
    blank: usize,
) -> Vec<TokenFrame> {
    let mut tokens = Vec::new();
    let mut previous = blank;
    for frame in 0..frames {
        let row = &logits[frame * classes..(frame + 1) * classes];
        let mut best = 0usize;
        let mut best_value = f32::NEG_INFINITY;
        for (index, value) in row.iter().copied().enumerate() {
            if value > best_value {
                best_value = value;
                best = index;
            }
        }
        if best != blank && best != previous {
            tokens.push(TokenFrame { id: best, frame });
        }
        previous = best;
    }
    tokens
}

/// Group token frames into words on `▁`/space boundaries, using GigaAM's
/// per-utterance frame shift (`duration / encoded_len`).
#[allow(unused_assignments)]
pub fn group_tokens(
    vocab: &Vocab,
    tokens: &[TokenFrame],
    frame_shift: f64,
    duration_s: f64,
) -> Vec<LocalWord> {
    let mut words = Vec::new();
    let mut text = String::new();
    let mut first: Option<usize> = None;
    let mut last: Option<usize> = None;

    macro_rules! commit {
        () => {
            let trimmed = text.trim();
            if let (Some(start_frame), Some(end_frame)) = (first, last)
                && !trimmed.is_empty()
            {
                let start_s = (start_frame as f64 * frame_shift).min(duration_s);
                let end_s = (((end_frame + 1) as f64) * frame_shift)
                    .min(duration_s)
                    .max(start_s);
                words.push(LocalWord {
                    start_s: start_s as f32,
                    end_s: end_s as f32,
                    text: trimmed.to_string(),
                });
            }
            text.clear();
            first = None;
            last = None;
        };
    }

    for token in tokens {
        let Some(piece) = vocab.piece(token.id) else {
            continue;
        };
        let mut piece = piece;
        if let Some(rest) = piece.strip_prefix('▁') {
            commit!();
            piece = rest;
        } else if piece == " " {
            commit!();
            continue;
        }
        if piece.is_empty() {
            continue;
        }
        text.push_str(piece);
        first.get_or_insert(token.frame);
        last = Some(token.frame);
    }
    commit!();

    words
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in values.iter().copied().enumerate() {
        if value > best_value {
            best_value = value;
            best = index;
        }
    }
    best
}

fn extract_f32(value: &DynValue) -> Result<Vec<f32>> {
    let (_, data) = value
        .try_extract_tensor::<f32>()
        .context("GigaAM graph returned a non-f32 tensor")?;
    Ok(data.to_vec())
}

fn extract_lengths(value: &DynValue) -> Result<Vec<i64>> {
    if let Ok((_, data)) = value.try_extract_tensor::<i64>() {
        return Ok(data.to_vec());
    }
    if let Ok((_, data)) = value.try_extract_tensor::<i32>() {
        return Ok(data.iter().map(|value| i64::from(*value)).collect());
    }
    bail!("GigaAM graph returned a non-integer length tensor")
}

fn input_names(session: &OrtSession) -> Vec<String> {
    session
        .inputs()
        .iter()
        .map(|input| input.name().to_string())
        .collect()
}

fn output_names(session: &OrtSession) -> Vec<String> {
    session
        .outputs()
        .iter()
        .map(|output| output.name().to_string())
        .collect()
}

fn find_input(session: &OrtSession, candidates: &[&str]) -> Option<String> {
    pick_name(&input_names(session), candidates)
}

fn pick_input(session: &OrtSession, candidates: &[&str]) -> Option<String> {
    find_input(session, candidates)
}

fn find_output(session: &OrtSession, candidates: &[&str]) -> Option<String> {
    pick_name(&output_names(session), candidates)
}

fn pick_output(session: &OrtSession, candidates: &[&str]) -> Option<String> {
    find_output(session, candidates)
}

fn pick_name(names: &[String], candidates: &[&str]) -> Option<String> {
    for candidate in candidates {
        if let Some(name) = names
            .iter()
            .find(|name| name.eq_ignore_ascii_case(candidate))
        {
            return Some(name.clone());
        }
    }
    for candidate in candidates {
        let candidate = candidate.to_ascii_lowercase();
        if let Some(name) = names
            .iter()
            .find(|name| name.to_ascii_lowercase().contains(&candidate))
        {
            return Some(name.clone());
        }
    }
    None
}

fn length_input(session: &OrtSession) -> Result<LengthInput> {
    let Some((name, int64)) = session.inputs().iter().find_map(|input| {
        let lowered = input.name().to_ascii_lowercase();
        if !(lowered.contains("length") || lowered == "len") {
            return None;
        }
        let int64 = matches!(
            input.dtype(),
            ValueType::Tensor {
                ty: TensorElementType::Int64,
                ..
            }
        );
        Some((input.name().to_string(), int64))
    }) else {
        bail!("GigaAM graph has no feature length input")
    };
    Ok(LengthInput { name, int64 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab_from(lines: &[&str]) -> Vocab {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vocab.txt");
        std::fs::write(&path, lines.join("\n")).unwrap();
        Vocab::load(&path).unwrap()
    }

    #[test]
    fn vocab_parses_pieces_and_marks_blank() {
        let vocab = vocab_from(&["▁ 0", "a 1", "b 2", "<blk> 3"]);
        assert_eq!(vocab.len(), 4);
        assert_eq!(vocab.blank(), 3);
        assert_eq!(vocab.piece(1), Some("a"));
        assert_eq!(vocab.piece(9), None);
    }

    #[test]
    fn vocab_without_blank_uses_the_vocabulary_size() {
        let vocab = vocab_from(&["▁ 0", "a 1"]);
        assert_eq!(vocab.blank(), 2);
    }

    #[test]
    fn ctc_collapses_repeats_and_blanks() {
        // Classes: 0 = a, 1 = b, 2 = blank.
        let logits = [
            0.1, 0.8, 0.1, // frame 0: a
            0.1, 0.8, 0.1, // frame 1: a -> collapsed
            0.1, 0.1, 0.8, // frame 2: blank
            0.1, 0.1, 0.8, // frame 3: blank
            0.8, 0.1, 0.1, // frame 4: a
        ];
        let tokens = ctc_collapse(&logits, 5, 3, 2);
        assert_eq!(
            tokens,
            vec![
                TokenFrame { id: 1, frame: 0 },
                TokenFrame { id: 0, frame: 4 },
            ]
        );
    }

    #[test]
    fn ctc_ignores_repeats_without_an_intervening_blank() {
        let logits = [
            0.1, 0.8, 0.1, //
            0.1, 0.8, 0.1, //
            0.1, 0.8, 0.1,
        ];
        assert_eq!(
            ctc_collapse(&logits, 3, 3, 2),
            vec![TokenFrame { id: 1, frame: 0 }]
        );
    }

    #[test]
    fn words_split_on_sentencepiece_boundaries() {
        let vocab = vocab_from(&["▁ 0", "Hel 1", "lo 2", "▁world 3", ", 4", "<blk> 5"]);
        let tokens = vec![
            TokenFrame { id: 1, frame: 0 },
            TokenFrame { id: 2, frame: 1 },
            TokenFrame { id: 3, frame: 2 },
            TokenFrame { id: 4, frame: 3 },
        ];
        let words = group_tokens(&vocab, &tokens, 0.04, 1.0);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "Hello");
        assert!((words[0].start_s - 0.0).abs() < 1e-6);
        assert!((words[0].end_s - 0.08).abs() < 1e-6);
        assert_eq!(words[1].text, "world,");
        assert!((words[1].start_s - 0.08).abs() < 1e-6);
        assert!((words[1].end_s - 0.16).abs() < 1e-6);
    }

    #[test]
    fn words_are_clamped_to_the_chunk_duration() {
        let vocab = vocab_from(&["▁ 0", "word 1", "<blk> 2"]);
        let tokens = vec![TokenFrame { id: 1, frame: 100 }];
        let words = group_tokens(&vocab, &tokens, 0.5, 1.0);
        assert_eq!(words.len(), 1);
        assert!(words[0].start_s <= 1.0);
        assert!(words[0].end_s <= 1.0);
        assert!(words[0].end_s >= words[0].start_s);
    }

    #[test]
    fn language_vectors_use_slots_and_average_combos() {
        let slots = BTreeMap::from([
            ("auto".to_string(), 0),
            ("ru".to_string(), 1),
            ("en".to_string(), 2),
        ]);
        let auto = language_vector(&slots, "auto", 4).unwrap();
        assert_eq!(auto, vec![1.0, 0.0, 0.0, 0.0]);
        let combo = language_vector(&slots, "ru-en", 4).unwrap();
        assert_eq!(combo, vec![0.0, 0.5, 0.5, 0.0]);
        assert!(language_vector(&slots, "de", 4).is_err());
    }

    #[test]
    fn argmax_picks_the_largest_value() {
        assert_eq!(argmax(&[0.1, 0.9, 0.2]), 1);
        assert_eq!(argmax(&[]), 0);
    }
}
