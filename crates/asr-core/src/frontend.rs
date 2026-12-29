use std::f64::consts::PI;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

use crate::audio::TARGET_RATE;

/// GigaAM log-mel frontend constants (v3, v4 and Multilingual-v2 share them).
///
/// GigaAM uses `n_fft = win_length = 320` (20 ms), a 10 ms hop and `center = false`,
/// so frame `t` starts at sample `t * 160` and the frame count is
/// `(samples - 320) / 160 + 1`.
pub const N_FFT: usize = 320;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 64;
pub(crate) const F_MIN: f64 = 0.0;
pub(crate) const F_MAX: f64 = 8_000.0;
pub(crate) const CLAMP_MIN: f32 = 1e-9;
pub(crate) const CLAMP_MAX: f32 = 1e9;

type Spectrum = Complex<f32>;

/// Log-mel features in GigaAM's `[channels, frames]` (channel-major) layout.
pub struct MelFeatures {
    pub values: Vec<f32>,
    pub frames: usize,
}

impl MelFeatures {
    pub fn is_empty(&self) -> bool {
        self.frames == 0
    }
}

/// Pure-Rust replica of GigaAM's `FeatureExtractor`: power spectrogram -> HTK mel
/// filterbank -> `log(clamp(x, 1e-9, 1e9))`, with no CMVN or other normalization.
pub struct MelFrontend {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    /// `[N_MELS * bins]` row-major triangular filters.
    mel_basis: Vec<f32>,
    bins: usize,
    frame: Vec<f32>,
    spectrum: Vec<Spectrum>,
    scratch: Vec<Spectrum>,
    power: Vec<f32>,
}

impl Default for MelFrontend {
    fn default() -> Self {
        Self::new()
    }
}

impl MelFrontend {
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
        }
    }

    /// Compute features for 16 kHz mono `samples`.
    ///
    /// Returns no frames when the input is shorter than one analysis window;
    /// callers skip such chunks.
    pub fn compute(&mut self, samples: &[f32]) -> Result<MelFeatures> {
        if samples.len() < N_FFT {
            return Ok(MelFeatures {
                values: Vec::new(),
                frames: 0,
            });
        }

        let frames = (samples.len() - N_FFT) / HOP_LENGTH + 1;
        let mut values = vec![0.0f32; N_MELS * frames];

        for frame_index in 0..frames {
            let start = frame_index * HOP_LENGTH;
            for (dst, (sample, window)) in self
                .frame
                .iter_mut()
                .zip(samples[start..start + N_FFT].iter().zip(self.window.iter()))
            {
                *dst = sample * window;
            }

            self.fft
                .process_with_scratch(&mut self.frame, &mut self.spectrum, &mut self.scratch)
                .map_err(|error| anyhow!("GigaAM mel FFT failed: {error}"))?;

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

        Ok(MelFeatures { values, frames })
    }
}

/// Periodic Hann window of `length` (equivalent to `np.hanning(length + 1)[:-1]`
/// and torchaudio's default `hann_window`).
pub(crate) fn periodic_hann(length: usize) -> Vec<f32> {
    (0..length)
        .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / length as f64).cos()) as f32)
        .collect()
}

fn hz_to_mel(frequency: f64) -> f64 {
    2595.0 * (1.0 + frequency / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// HTK-scale triangular filters over `bins` one-sided FFT frequencies,
/// matching torchaudio's `melscale_fbanks(..., mel_scale="htk", norm=None)`.
pub(crate) fn mel_filterbank(
    bins: usize,
    n_mels: usize,
    sample_rate: u32,
    f_min: f64,
    f_max: f64,
) -> Vec<f32> {
    let nyquist = f64::from(sample_rate) / 2.0;
    let all_freqs = (0..bins)
        .map(|index| {
            if bins <= 1 {
                0.0
            } else {
                nyquist * index as f64 / (bins - 1) as f64
            }
        })
        .collect::<Vec<f64>>();

    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mel_points = (0..n_mels + 2)
        .map(|index| mel_min + (mel_max - mel_min) * index as f64 / (n_mels + 1) as f64)
        .map(mel_to_hz)
        .collect::<Vec<f64>>();

    let mut basis = vec![0.0f32; n_mels * bins];
    for mel in 0..n_mels {
        let lower = mel_points[mel];
        let center = mel_points[mel + 1];
        let upper = mel_points[mel + 2];
        for (bin, frequency) in all_freqs.iter().copied().enumerate() {
            let down = (frequency - lower) / (center - lower);
            let up = (upper - frequency) / (upper - center);
            basis[mel * bins + bin] = down.min(up).max(0.0) as f32;
        }
    }
    basis
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_count_matches_gigaam_formula() {
        let mut frontend = MelFrontend::new();
        assert_eq!(frontend.compute(&vec![0.0; N_FFT - 1]).unwrap().frames, 0);
        assert_eq!(frontend.compute(&vec![0.0; N_FFT]).unwrap().frames, 1);
        assert_eq!(
            frontend
                .compute(&vec![0.0; N_FFT + HOP_LENGTH])
                .unwrap()
                .frames,
            2
        );
        let samples = vec![0.0; 16_000];
        assert_eq!(frontend.compute(&samples).unwrap().frames, 99);
    }

    #[test]
    fn features_are_channel_major_and_finite() {
        let mut frontend = MelFrontend::new();
        let samples = (0..16_000)
            .map(|index| (index as f32 * 0.05).sin() * 0.3)
            .collect::<Vec<f32>>();
        let features = frontend.compute(&samples).unwrap();
        assert_eq!(features.values.len(), N_MELS * features.frames);
        assert!(features.values.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn htk_mel_round_trip() {
        for frequency in [0.0, 300.0, 1_000.0, 4_000.0, 8_000.0] {
            let mel = hz_to_mel(frequency);
            assert!((mel_to_hz(mel) - frequency).abs() < 1e-6);
        }
    }

    #[test]
    fn filterbank_is_triangular_and_nyquist_bounded() {
        let basis = mel_filterbank(161, N_MELS, 16_000, 0.0, 8_000.0);
        assert_eq!(basis.len(), N_MELS * 161);
        assert!(basis.iter().all(|weight| (0.0..=1.0).contains(weight)));
        for mel in 0..N_MELS {
            let row = &basis[mel * 161..(mel + 1) * 161];
            assert!(
                row.iter().any(|weight| *weight > 0.0),
                "empty mel band {mel}"
            );
        }
        // The highest bin (8 kHz) is the Nyquist edge of the last band.
        assert!(basis[(N_MELS - 1) * 161 + 160] < 1e-3);
    }

    #[test]
    fn a_sine_peaks_near_its_frequency() {
        let mut frontend = MelFrontend::new();
        let rate = TARGET_RATE as f32;
        let samples = (0..16_000)
            .map(|index| (2.0 * std::f32::consts::PI * 1_000.0 * index as f32 / rate).sin())
            .collect::<Vec<f32>>();
        let features = frontend.compute(&samples).unwrap();
        let frames = features.frames;
        let mut peak = 0usize;
        let mut peak_value = f32::NEG_INFINITY;
        for mel in 0..N_MELS {
            let value = features.values[mel * frames + frames / 2];
            if value > peak_value {
                peak_value = value;
                peak = mel;
            }
        }
        // 1 kHz on an HTK scale is band ~23 of 64.
        assert!((18..=28).contains(&peak), "1 kHz peaked at mel band {peak}");
    }
}
