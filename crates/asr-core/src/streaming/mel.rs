//! Incremental log-mel frontend for streaming.
//!
//! GigaAM uses `n_fft = win_length = 320`, `hop_length = 160`, `center = false`,
//! 64 HTK mel filters and `log(clamp(power, 1e-9, 1e9))`. This type keeps the
//! samples needed for the next overlapping window so it produces exactly the
//! same frames as the batch [`crate::frontend::MelFrontend`].

use std::sync::Arc;

use anyhow::{Result, anyhow};
use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

use crate::audio::TARGET_RATE;
use crate::frontend::{
    CLAMP_MAX, CLAMP_MIN, F_MAX, F_MIN, HOP_LENGTH, MelFeatures, N_FFT, N_MELS, mel_filterbank,
    periodic_hann,
};

type Spectrum = Complex<f32>;

pub struct StreamingMel {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    mel_basis: Vec<f32>,
    bins: usize,
    frame: Vec<f32>,
    spectrum: Vec<Spectrum>,
    scratch: Vec<Spectrum>,
    power: Vec<f32>,
    /// Samples from the start of the next unprocessed window.
    tail: Vec<f32>,
}

impl StreamingMel {
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let bins = N_FFT / 2 + 1;
        Self {
            spectrum: fft.make_output_vec(),
            scratch: fft.make_scratch_vec(),
            fft,
            window: periodic_hann(N_FFT),
            mel_basis: mel_filterbank(bins, N_MELS, TARGET_RATE, F_MIN, F_MAX),
            bins,
            frame: vec![0.0; N_FFT],
            power: vec![0.0; bins],
            tail: Vec::with_capacity(N_FFT),
        }
    }

    pub fn reset(&mut self) {
        self.tail.fill(0.0);
        self.tail.clear();
    }

    /// Append samples and return the newly completed frames.
    pub fn push(&mut self, samples: &[f32]) -> Result<MelFeatures> {
        if samples.is_empty() {
            return Ok(MelFeatures {
                values: Vec::new(),
                frames: 0,
            });
        }

        let mut buffer = Vec::with_capacity(self.tail.len() + samples.len());
        buffer.extend_from_slice(&self.tail);
        buffer.extend_from_slice(samples);

        let frames = if buffer.len() >= N_FFT {
            (buffer.len() - N_FFT) / HOP_LENGTH + 1
        } else {
            0
        };

        if frames == 0 {
            self.tail = buffer;
            return Ok(MelFeatures {
                values: Vec::new(),
                frames: 0,
            });
        }

        let mut values = vec![0.0f32; N_MELS * frames];
        for frame_index in 0..frames {
            let start = frame_index * HOP_LENGTH;
            for (dst, (sample, window)) in self
                .frame
                .iter_mut()
                .zip(buffer[start..start + N_FFT].iter().zip(self.window.iter()))
            {
                *dst = sample * window;
            }

            self.fft
                .process_with_scratch(&mut self.frame, &mut self.spectrum, &mut self.scratch)
                .map_err(|error| anyhow!("GigaAM streaming mel FFT failed: {error}"))?;

            for (power, spectrum) in self.power.iter_mut().zip(self.spectrum.iter()) {
                *power = spectrum.re * spectrum.re + spectrum.im * spectrum.im;
            }

            for mel in 0..N_MELS {
                let basis = &self.mel_basis[mel * self.bins..(mel + 1) * self.bins];
                let energy = basis
                    .iter()
                    .zip(self.power.iter())
                    .map(|(weight, power)| f64::from(*weight) * f64::from(*power))
                    .sum::<f64>();
                values[mel * frames + frame_index] =
                    (energy as f32).clamp(CLAMP_MIN, CLAMP_MAX).ln();
            }
        }

        self.tail.clear();
        let consumed = frames * HOP_LENGTH;
        self.tail.extend_from_slice(&buffer[consumed..]);

        Ok(MelFeatures { values, frames })
    }
}

impl Default for StreamingMel {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::MelFrontend;

    fn test_audio(len: usize) -> Vec<f32> {
        let pi = std::f64::consts::PI as f32;
        (0..len)
            .map(|index| {
                let t = index as f32 / TARGET_RATE as f32;
                (t * 440.0 * 2.0 * pi).sin() * 0.3 + (t * 110.0 * 2.0 * pi).cos() * 0.1
            })
            .collect()
    }

    fn concat_frames(chunks: &[MelFeatures]) -> Vec<f32> {
        let frames: usize = chunks.iter().map(|chunk| chunk.frames).sum();
        let mut values = vec![0.0f32; N_MELS * frames];
        let mut offset = 0;
        for chunk in chunks {
            for mel in 0..N_MELS {
                let source = &chunk.values[mel * chunk.frames..(mel + 1) * chunk.frames];
                values[mel * frames + offset..mel * frames + offset + chunk.frames]
                    .copy_from_slice(source);
            }
            offset += chunk.frames;
        }
        values
    }

    #[test]
    fn streaming_mel_matches_batch_for_irregular_chunks() {
        let audio = test_audio(TARGET_RATE as usize * 2 + 137);
        let batch = MelFrontend::new().compute(&audio).unwrap();

        let mut mel = StreamingMel::new();
        let mut chunks = Vec::new();
        for chunk in audio.chunks(997) {
            chunks.push(mel.push(chunk).unwrap());
        }
        let streamed = concat_frames(&chunks);

        assert_eq!(
            batch.frames,
            chunks.iter().map(|chunk| chunk.frames).sum::<usize>()
        );
        assert_eq!(batch.values.len(), streamed.len());
        for (a, b) in batch.values.iter().zip(streamed.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn short_input_buffers_until_a_window_is_complete() {
        let mut mel = StreamingMel::new();
        let mut frames = 0;
        for sample in test_audio(400) {
            frames += mel.push(&[sample]).unwrap().frames;
        }
        // (400 - 320) / 160 + 1 = 1
        assert_eq!(frames, 1);
    }

    #[test]
    fn reset_discards_the_tail() {
        let mut mel = StreamingMel::new();
        assert_eq!(mel.push(&vec![0.1; 200]).unwrap().frames, 0);
        mel.reset();
        assert_eq!(mel.push(&vec![0.1; 319]).unwrap().frames, 0);
    }
}
