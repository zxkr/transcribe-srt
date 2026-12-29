//! Lightweight energy endpointing for committed dictation segments.
//!
//! This is deliberately not Silero: it runs on every 16 kHz sample in the
//! inference path, needs no model, and only has to notice a pause after
//! speech. A short silence commits the current segment without resetting the
//! encoder.

use crate::audio::TARGET_RATE;

const FRAME_MS: u32 = 20;
const FRAME_SAMPLES: usize = (TARGET_RATE as usize * FRAME_MS as usize) / 1000;

#[derive(Debug, Clone)]
pub struct EndpointConfig {
    /// Silence required after speech before committing a segment.
    pub silence_ms: u32,
    /// Speech required before silence can end a segment.
    pub min_speech_ms: u32,
    /// Absolute floor for the speech threshold (RMS of f32 samples).
    pub min_threshold: f32,
    /// How many times above the noise floor a frame must be to count as speech.
    pub noise_multiplier: f32,
}

impl Default for EndpointConfig {
    fn default() -> Self {
        Self {
            silence_ms: 600,
            min_speech_ms: 200,
            min_threshold: 0.0025,
            noise_multiplier: 3.5,
        }
    }
}

pub struct EndpointDetector {
    config: EndpointConfig,
    pending: Vec<f32>,
    noise_rms: f32,
    initialized: bool,
    speech_ms: u32,
    silence_ms: u32,
    speaking: bool,
}

impl EndpointDetector {
    pub fn new(config: EndpointConfig) -> Self {
        Self {
            config,
            pending: Vec::with_capacity(FRAME_SAMPLES),
            noise_rms: 0.0,
            initialized: false,
            speech_ms: 0,
            silence_ms: 0,
            speaking: false,
        }
    }

    pub fn reset(&mut self) {
        self.pending.clear();
        self.noise_rms = 0.0;
        self.initialized = false;
        self.speech_ms = 0;
        self.silence_ms = 0;
        self.speaking = false;
    }

    /// Feed samples and return true if a pause just ended a spoken segment.
    pub fn push(&mut self, samples: &[f32]) -> bool {
        let mut endpoint = false;
        for &sample in samples {
            self.pending.push(sample);
            if self.pending.len() < FRAME_SAMPLES {
                continue;
            }
            endpoint |= self.process_frame();
            self.pending.clear();
        }
        endpoint
    }

    fn process_frame(&mut self) -> bool {
        let energy = self
            .pending
            .iter()
            .map(|sample| f64::from(*sample) * f64::from(*sample))
            .sum::<f64>()
            / self.pending.len() as f64;
        let rms = (energy as f32).sqrt();

        if !self.initialized {
            // Start at the absolute floor instead of the first frame: the
            // user may start speaking immediately.
            self.noise_rms = 0.0;
            self.initialized = true;
        }

        let threshold =
            (self.noise_rms * self.config.noise_multiplier).max(self.config.min_threshold);
        let is_speech = rms > threshold;

        if is_speech {
            self.speech_ms = self.speech_ms.saturating_add(FRAME_MS);
            self.silence_ms = 0;
            self.speaking = true;
            false
        } else {
            // Adapt slowly to background noise while there is no speech.
            if !self.speaking {
                self.noise_rms = self.noise_rms * 0.95 + rms * 0.05;
            }
            if self.speaking {
                self.silence_ms = self.silence_ms.saturating_add(FRAME_MS);
                if self.speech_ms >= self.config.min_speech_ms
                    && self.silence_ms >= self.config.silence_ms
                {
                    self.speech_ms = 0;
                    self.silence_ms = 0;
                    self.speaking = false;
                    return true;
                }
            }
            false
        }
    }
}

impl Default for EndpointDetector {
    fn default() -> Self {
        Self::new(EndpointConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(ms: usize, amplitude: f32) -> Vec<f32> {
        (0..(TARGET_RATE as usize * ms / 1000))
            .map(|index| {
                let t = index as f32 / TARGET_RATE as f32;
                (t * 300.0 * std::f32::consts::TAU).sin() * amplitude
            })
            .collect()
    }

    #[test]
    fn silence_after_speech_triggers_an_endpoint() {
        let mut detector = EndpointDetector::default();
        assert!(!detector.push(&tone(200, 0.0001)));
        assert!(!detector.push(&tone(400, 0.05)));
        assert!(detector.push(&tone(700, 0.0001)));
    }

    #[test]
    fn speech_at_the_very_start_is_detected() {
        let mut detector = EndpointDetector::default();
        assert!(!detector.push(&tone(400, 0.05)));
        assert!(detector.push(&tone(700, 0.0001)));
    }

    #[test]
    fn silence_alone_does_not_trigger() {
        let mut detector = EndpointDetector::default();
        for _ in 0..20 {
            assert!(!detector.push(&tone(100, 0.0001)));
        }
    }

    #[test]
    fn short_pause_does_not_trigger() {
        let mut detector = EndpointDetector::default();
        let mut triggered = detector.push(&tone(400, 0.05));
        triggered |= detector.push(&tone(200, 0.0001));
        assert!(!triggered);
    }
}
