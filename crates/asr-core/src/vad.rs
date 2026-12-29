use anyhow::{Context, Result, bail};
use ort;
use ort::environment::Environment;
use ort::session::Session as OrtSession;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;

use crate::audio::TARGET_RATE;

const MODEL_BYTES: &[u8] = include_bytes!("../resources/silero_vad.onnx");
const FRAME_SAMPLES: usize = 512;
const CONTEXT_SAMPLES: usize = 64;
const STATE_LAYERS: usize = 2;
const STATE_HIDDEN_DIM: usize = 128;
const STATE_VALUES: usize = STATE_LAYERS * STATE_HIDDEN_DIM;

const START_THRESHOLD: f32 = 0.5;
const END_THRESHOLD: f32 = 0.35;
const MIN_SPEECH_SAMPLES: usize = TARGET_RATE as usize / 4; // 250 ms
const MIN_SILENCE_SAMPLES: usize = 3 * TARGET_RATE as usize / 10; // 300 ms
const SPEECH_PAD_SAMPLES: usize = TARGET_RATE as usize / 10; // 100 ms
pub const MAX_CHUNK_SECONDS: usize = 24;
pub const MAX_CHUNK_SAMPLES: usize = TARGET_RATE as usize * MAX_CHUNK_SECONDS;
const FORCE_SPLIT_SEARCH: usize = TARGET_RATE as usize * 2;
const MIN_ENERGY_CHUNK: usize = TARGET_RATE as usize * 5;
const ENERGY_SEARCH: usize = TARGET_RATE as usize * 5;
const ENERGY_WINDOW: usize = TARGET_RATE as usize / 10;
const ENERGY_HOP: usize = TARGET_RATE as usize / 100;

/// A speech region on the 16 kHz timeline. Bounds are half-open `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechChunk {
    pub start: usize,
    pub end: usize,
}

impl SpeechChunk {
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn duration_ms(&self) -> u64 {
        (self.len() as u128 * 1000 / TARGET_RATE as u128) as u64
    }

    pub fn offset_ms(&self) -> u64 {
        ((self.start as u128 * 1000 + (TARGET_RATE as u128 / 2)) / TARGET_RATE as u128) as u64
    }
}

/// Run Silero VAD over the full 16 kHz mono buffer.
///
/// The model is stateful: each 512-sample frame is prefixed with the previous
/// frame's trailing 64 samples, and the two-layer LSTM state is carried forward.
/// We segment probabilities locally instead of depending on a wrapper crate whose
/// `ort` API version no longer matches the pinned `ort`.
pub fn detect_speech(environment: &Environment, samples: &[f32]) -> Result<Vec<SpeechChunk>> {
    let mut vad = SileroVad::new(environment)?;
    let mut probabilities = Vec::with_capacity(samples.len().div_ceil(FRAME_SAMPLES));
    let mut frame = [0.0f32; FRAME_SAMPLES];

    for chunk in samples.chunks(FRAME_SAMPLES) {
        frame.fill(0.0);
        frame[..chunk.len()].copy_from_slice(chunk);
        probabilities.push(vad.probability(&frame)?);
    }

    Ok(segment_probabilities(&probabilities, samples.len()))
}

struct SileroVad {
    session: OrtSession,
    state: Vec<f32>,
    context: Vec<f32>,
    input: Vec<f32>,
    sample_rate: [i64; 1],
}

impl SileroVad {
    fn new(environment: &Environment) -> Result<Self> {
        let session = OrtSession::builder(environment)
            .map_err(|error| {
                anyhow::anyhow!("could not create Silero VAD session builder: {error}")
            })?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|error| anyhow::anyhow!("could not set Silero optimization level: {error}"))?
            .with_intra_threads(1)
            .map_err(|error| anyhow::anyhow!("could not set Silero intra-op threads: {error}"))?
            .with_inter_threads(1)
            .map_err(|error| anyhow::anyhow!("could not set Silero inter-op threads: {error}"))?
            .commit_from_memory(MODEL_BYTES)
            .map_err(|error| {
                anyhow::anyhow!("could not load the bundled Silero VAD model: {error}")
            })?;

        Ok(Self {
            session,
            state: vec![0.0; STATE_VALUES],
            context: vec![0.0; CONTEXT_SAMPLES],
            input: vec![0.0; CONTEXT_SAMPLES + FRAME_SAMPLES],
            sample_rate: [i64::from(TARGET_RATE)],
        })
    }

    fn probability(&mut self, frame: &[f32; FRAME_SAMPLES]) -> Result<f32> {
        self.input[..CONTEXT_SAMPLES].copy_from_slice(&self.context);
        self.input[CONTEXT_SAMPLES..].copy_from_slice(frame);

        let input_len = self.input.len();
        let scalar_shape: [i64; 0] = [];
        let outputs = self
            .session
            .run(ort::inputs![
                "input" => TensorRef::from_array_view(([1usize, input_len], self.input.as_slice()))
                    .map_err(|error| anyhow::anyhow!("Silero input tensor: {error}"))?,
                "state" => TensorRef::from_array_view((
                    [STATE_LAYERS, 1usize, STATE_HIDDEN_DIM],
                    self.state.as_slice(),
                ))
                .map_err(|error| anyhow::anyhow!("Silero state tensor: {error}"))?,
                "sr" => TensorRef::from_array_view((scalar_shape, &self.sample_rate[..]))
                    .map_err(|error| anyhow::anyhow!("Silero sample-rate tensor: {error}"))?,
            ])
            .map_err(|error| anyhow::anyhow!("Silero VAD ONNX inference failed: {error}"))?;

        let (_, probability) = outputs["output"]
            .try_extract_tensor::<f32>()
            .context("Silero VAD returned a non-f32 probability tensor")?;
        let probability = *probability
            .first()
            .context("Silero VAD returned an empty probability tensor")?;

        let (_, next_state) = outputs["stateN"]
            .try_extract_tensor::<f32>()
            .context("Silero VAD returned a non-f32 state tensor")?;
        if next_state.len() != STATE_VALUES {
            bail!(
                "Silero VAD returned {} state values, expected {STATE_VALUES}",
                next_state.len()
            );
        }
        self.state.copy_from_slice(next_state);
        self.context
            .copy_from_slice(&frame[FRAME_SAMPLES - CONTEXT_SAMPLES..]);

        Ok(probability.clamp(0.0, 1.0))
    }
}

#[derive(Debug, Clone, Copy)]
struct RawChunk {
    start: usize,
    end: usize,
    pad_left: bool,
    pad_right: bool,
}

#[derive(Debug, Clone, Copy)]
struct FrameRun {
    start_frame: usize,
    end_frame: usize,
}

fn segment_probabilities(probabilities: &[f32], total_samples: usize) -> Vec<SpeechChunk> {
    let runs = probability_runs(probabilities);
    let mut raw = Vec::new();
    for run in runs {
        split_run(run, probabilities, total_samples, &mut raw);
    }
    apply_padding(raw, total_samples)
}

fn probability_runs(probabilities: &[f32]) -> Vec<FrameRun> {
    let mut runs = Vec::new();
    let mut active_start: Option<usize> = None;
    let mut last_speech = 0usize;
    let mut silence_samples = 0usize;

    for (frame_index, probability) in probabilities.iter().copied().enumerate() {
        if let Some(start_frame) = active_start {
            if probability >= END_THRESHOLD {
                last_speech = frame_index;
                silence_samples = 0;
            } else {
                silence_samples += FRAME_SAMPLES;
                if silence_samples >= MIN_SILENCE_SAMPLES {
                    push_run_if_long_enough(&mut runs, start_frame, last_speech + 1);
                    active_start = None;
                    silence_samples = 0;
                }
            }
        } else if probability >= START_THRESHOLD {
            active_start = Some(frame_index);
            last_speech = frame_index;
            silence_samples = 0;
        }
    }

    if let Some(start_frame) = active_start {
        push_run_if_long_enough(&mut runs, start_frame, last_speech + 1);
    }

    runs
}

fn push_run_if_long_enough(runs: &mut Vec<FrameRun>, start_frame: usize, end_frame: usize) {
    let samples = end_frame.saturating_sub(start_frame) * FRAME_SAMPLES;
    if samples >= MIN_SPEECH_SAMPLES {
        runs.push(FrameRun {
            start_frame,
            end_frame,
        });
    }
}

fn split_run(
    run: FrameRun,
    probabilities: &[f32],
    total_samples: usize,
    output: &mut Vec<RawChunk>,
) {
    let run_start = (run.start_frame * FRAME_SAMPLES).min(total_samples);
    let run_end = (run.end_frame * FRAME_SAMPLES).min(total_samples);
    if run_end <= run_start {
        return;
    }

    let mut cursor = run_start;
    let mut first = true;
    while run_end.saturating_sub(cursor) > MAX_CHUNK_SAMPLES {
        let target = cursor + MAX_CHUNK_SAMPLES;
        let split = lowest_probability_split(probabilities, cursor, target)
            .unwrap_or(target)
            .min(run_end);
        if split <= cursor {
            break;
        }
        output.push(RawChunk {
            start: cursor,
            end: split,
            pad_left: first,
            pad_right: false,
        });
        cursor = split;
        first = false;
    }
    if cursor < run_end {
        output.push(RawChunk {
            start: cursor,
            end: run_end,
            pad_left: first,
            pad_right: true,
        });
    }
}

fn lowest_probability_split(probabilities: &[f32], cursor: usize, target: usize) -> Option<usize> {
    let search_start = target.saturating_sub(FORCE_SPLIT_SEARCH);
    let search_start = search_start.max(cursor + MIN_ENERGY_CHUNK);
    let first_frame = search_start.div_ceil(FRAME_SAMPLES);
    let end_frame = (target / FRAME_SAMPLES).min(probabilities.len());
    if first_frame >= end_frame {
        return None;
    }

    let mut best = None;
    for (frame, probability) in probabilities
        .iter()
        .enumerate()
        .take(end_frame)
        .skip(first_frame)
    {
        let sample = frame * FRAME_SAMPLES;
        if sample <= cursor + MIN_ENERGY_CHUNK {
            continue;
        }
        match best {
            None => best = Some((sample, *probability)),
            Some((_, best_probability)) if *probability < best_probability => {
                best = Some((sample, *probability));
            }
            _ => {}
        }
    }
    best.map(|(sample, _)| sample)
}

fn apply_padding(raw: Vec<RawChunk>, total_samples: usize) -> Vec<SpeechChunk> {
    let mut chunks = Vec::with_capacity(raw.len());
    let mut previous_end = 0usize;
    for chunk in raw {
        let mut start = if chunk.pad_left {
            chunk.start.saturating_sub(SPEECH_PAD_SAMPLES)
        } else {
            chunk.start
        };
        let end = if chunk.pad_right {
            chunk.end.saturating_add(SPEECH_PAD_SAMPLES)
        } else {
            chunk.end
        }
        .min(total_samples);

        start = start.max(previous_end).min(total_samples);
        if end > start {
            chunks.push(SpeechChunk { start, end });
            previous_end = end;
        }
    }
    chunks
}

/// Split at the lowest-energy 100 ms window near each 24 s boundary. Used for --no-vad
/// and as a safety net if VAD finds no speech in a non-silent file.
pub fn energy_chunks(samples: &[f32]) -> Vec<SpeechChunk> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < samples.len() {
        let remaining = samples.len() - start;
        if remaining <= MAX_CHUNK_SAMPLES {
            chunks.push(SpeechChunk {
                start,
                end: samples.len(),
            });
            break;
        }

        let target = start + MAX_CHUNK_SAMPLES;
        let search_start = target
            .saturating_sub(ENERGY_SEARCH)
            .max(start + MIN_ENERGY_CHUNK);
        let split = lowest_energy_split(samples, search_start, target)
            .max(start + MIN_ENERGY_CHUNK)
            .min(target)
            .min(samples.len());
        let split = if split <= start {
            target.min(samples.len())
        } else {
            split
        };

        chunks.push(SpeechChunk { start, end: split });
        start = split;
    }
    chunks
}

fn lowest_energy_split(samples: &[f32], start: usize, end: usize) -> usize {
    if end <= start + ENERGY_WINDOW {
        return (start + end) / 2;
    }

    let mut best_start = start;
    let mut best_energy = f64::INFINITY;
    let mut cursor = start;
    while cursor + ENERGY_WINDOW <= end {
        let window = &samples[cursor..cursor + ENERGY_WINDOW];
        let energy = window
            .iter()
            .map(|sample| {
                let value = f64::from(*sample);
                value * value
            })
            .sum::<f64>();
        if energy < best_energy {
            best_energy = energy;
            best_start = cursor;
        }
        cursor += ENERGY_HOP;
    }
    best_start + ENERGY_WINDOW / 2
}

pub fn audio_is_effectively_silent(samples: &[f32]) -> bool {
    if samples.is_empty() {
        return true;
    }
    let sum = samples
        .iter()
        .map(|sample| {
            let value = f64::from(*sample);
            value * value
        })
        .sum::<f64>();
    (sum / samples.len() as f64).sqrt() < 1e-5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_splitter_covers_timeline_without_overlap() {
        let samples = vec![0.01f32; TARGET_RATE as usize * 61];
        let chunks = energy_chunks(&samples);
        assert!(chunks.len() >= 3);
        assert_eq!(chunks.first().unwrap().start, 0);
        assert_eq!(chunks.last().unwrap().end, samples.len());
        for pair in chunks.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }
        for chunk in &chunks {
            assert!(chunk.len() <= MAX_CHUNK_SAMPLES);
        }
    }

    #[test]
    fn energy_splitter_prefers_silence() {
        let rate = TARGET_RATE as usize;
        let mut samples = vec![0.2f32; rate * 30];
        for sample in &mut samples[rate * 23..rate * 25] {
            *sample = 0.0;
        }
        let chunks = energy_chunks(&samples);
        assert_eq!(chunks.len(), 2);
        let split = chunks[0].end;
        assert!(
            (rate * 23..=rate * 25).contains(&split),
            "split at {split} was not in the silent gap"
        );
    }

    #[test]
    fn hysteresis_ignores_short_dip_and_closes_on_long_silence() {
        let mut probabilities = vec![0.0; 80];
        for probability in &mut probabilities[10..20] {
            *probability = 0.9;
        }
        for probability in &mut probabilities[20..24] {
            *probability = 0.2;
        }
        for probability in &mut probabilities[24..30] {
            *probability = 0.9;
        }
        for probability in &mut probabilities[30..45] {
            *probability = 0.2;
        }
        for probability in &mut probabilities[45..55] {
            *probability = 0.9;
        }

        let runs = probability_runs(&probabilities);
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].start_frame, 10);
        assert_eq!(runs[0].end_frame, 30);
        assert_eq!(runs[1].start_frame, 45);
        assert_eq!(runs[1].end_frame, 55);
    }

    #[test]
    fn short_blips_are_dropped() {
        let mut probabilities = vec![0.0; 30];
        for probability in &mut probabilities[10..15] {
            *probability = 0.9;
        }
        assert!(probability_runs(&probabilities).is_empty());
    }

    #[test]
    fn speech_run_is_padded_and_bounded() {
        let mut probabilities = vec![0.0; 100];
        for probability in &mut probabilities[20..30] {
            *probability = 0.9;
        }
        let total = 100 * FRAME_SAMPLES;
        let chunks = segment_probabilities(&probabilities, total);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start, 20 * FRAME_SAMPLES - SPEECH_PAD_SAMPLES);
        assert_eq!(chunks[0].end, 30 * FRAME_SAMPLES + SPEECH_PAD_SAMPLES);
    }

    #[test]
    fn long_speech_is_force_split_below_model_limit() {
        let total = TARGET_RATE as usize * 61;
        let probabilities = vec![0.9f32; total.div_ceil(FRAME_SAMPLES)];
        let chunks = segment_probabilities(&probabilities, total);
        assert!(chunks.len() >= 3);
        for pair in chunks.windows(2) {
            assert!(pair[0].end <= pair[1].start);
        }
        for chunk in &chunks {
            assert!(chunk.len() <= MAX_CHUNK_SAMPLES + SPEECH_PAD_SAMPLES * 2);
            assert!(chunk.end > chunk.start);
        }
    }

    #[test]
    fn sample_offsets_round_to_nearest_millisecond() {
        assert_eq!(
            SpeechChunk {
                start: 800,
                end: 1600
            }
            .offset_ms(),
            50
        );
        assert_eq!(
            SpeechChunk {
                start: 1600,
                end: 3200
            }
            .duration_ms(),
            100
        );
        assert_eq!(SpeechChunk { start: 8, end: 24 }.offset_ms(), 1);
    }

    #[test]
    fn silent_energy_is_detected() {
        assert!(audio_is_effectively_silent(&vec![0.0; 1600]));
        assert!(!audio_is_effectively_silent(&vec![0.1; 1600]));
    }
}
