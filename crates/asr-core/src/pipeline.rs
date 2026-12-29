use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use indicatif::ProgressBar;

use crate::srt::Word;
use crate::vad::SpeechChunk;

/// A word with timestamps local to the transcribed chunk, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalWord {
    pub start_s: f32,
    pub end_s: f32,
    pub text: String,
}

/// A speech recognizer that can transcribe one bounded chunk of 16 kHz audio.
pub trait AsrBackend {
    fn transcribe(&mut self, pcm: &[f32], sample_rate: u32) -> Result<Vec<LocalWord>>;

    /// Human-readable model description, e.g. `GigaAM-v4 E2E CTC INT8`.
    fn label(&self) -> &str;

    fn threads(&self) -> usize;
}

#[derive(Debug)]
pub struct TranscribeStats {
    pub wall: Duration,
    pub speech_ms: u64,
    pub words: usize,
}

/// Transcribe every speech chunk sequentially and map local timestamps onto the
/// original file timeline with integer millisecond arithmetic.
pub fn transcribe_chunks(
    backend: &mut dyn AsrBackend,
    audio: &[f32],
    chunks: &[SpeechChunk],
    progress: &ProgressBar,
) -> Result<(Vec<Word>, TranscribeStats)> {
    let started = Instant::now();
    let mut words = Vec::new();
    let mut speech_ms = 0u64;

    for chunk in chunks {
        if chunk.start >= chunk.end || chunk.end > audio.len() {
            continue;
        }
        let duration_ms = chunk.duration_ms();
        speech_ms = speech_ms.saturating_add(duration_ms);
        progress.set_message(format!(
            "chunk {}/{} | {:.1}s speech | {:.1}s wall",
            progress.position() + 1,
            progress.length().unwrap_or(0),
            speech_ms as f64 / 1000.0,
            started.elapsed().as_secs_f64()
        ));

        let pcm = &audio[chunk.start..chunk.end];
        let local = backend
            .transcribe(pcm, crate::audio::TARGET_RATE)
            .with_context(|| {
                format!(
                    "failed while transcribing {:.2}s at {:+.3}s",
                    duration_ms as f64 / 1000.0,
                    chunk.offset_ms() as f64 / 1000.0
                )
            })?;

        let offset_ms = chunk.offset_ms();
        let chunk_end_ms = offset_ms.saturating_add(duration_ms);
        words.extend(globalize_words(local, offset_ms, chunk_end_ms));

        let elapsed = started.elapsed().as_secs_f64();
        let rtf = if speech_ms == 0 {
            0.0
        } else {
            elapsed / (speech_ms as f64 / 1000.0)
        };
        progress.set_message(format!(
            "chunk {}/{} | {:.1}s speech | RTF {:.3}",
            progress.position() + 1,
            progress.length().unwrap_or(0),
            speech_ms as f64 / 1000.0,
            rtf
        ));
        progress.inc(1);
    }

    let word_count = words.len();
    Ok((
        words,
        TranscribeStats {
            wall: started.elapsed(),
            speech_ms,
            words: word_count,
        },
    ))
}

/// Map chunk-local timestamps onto the original file timeline. Words are clamped
/// to the chunk so model overshoot cannot create negative or out-of-range times.
fn globalize_words(words: Vec<LocalWord>, offset_ms: u64, chunk_end_ms: u64) -> Vec<Word> {
    if chunk_end_ms <= offset_ms {
        return Vec::new();
    }

    words
        .into_iter()
        .filter_map(|word| {
            let text = word.text.trim().to_string();
            if text.is_empty() {
                return None;
            }
            let start = offset_ms
                .saturating_add(seconds_to_ms(word.start_s))
                .min(chunk_end_ms.saturating_sub(1))
                .max(offset_ms);
            let end = offset_ms
                .saturating_add(seconds_to_ms(word.end_s))
                .min(chunk_end_ms)
                .max(start.saturating_add(1))
                .min(chunk_end_ms);
            Some(Word {
                start_ms: start,
                end_ms: end,
                text,
            })
        })
        .collect()
}

fn seconds_to_ms(seconds: f32) -> u64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 0;
    }
    (f64::from(seconds) * 1000.0).round() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seconds_are_rounded_not_truncated() {
        assert_eq!(seconds_to_ms(1.2344), 1234);
        assert_eq!(seconds_to_ms(1.2346), 1235);
        assert_eq!(seconds_to_ms(-1.0), 0);
        assert_eq!(seconds_to_ms(f32::NAN), 0);
    }

    #[test]
    fn chunk_local_timestamps_map_to_exact_global_offsets() {
        let words = vec![
            LocalWord {
                start_s: 0.0,
                end_s: 0.48,
                text: " Hello".into(),
            },
            LocalWord {
                start_s: 0.48,
                end_s: 1.12,
                text: " world.".into(),
            },
        ];
        let words = globalize_words(words, 30_000, 42_000);
        assert_eq!(words[0].start_ms, 30_000);
        assert_eq!(words[0].end_ms, 30_480);
        assert_eq!(words[1].start_ms, 30_480);
        assert_eq!(words[1].end_ms, 31_120);
    }

    #[test]
    fn out_of_range_words_are_clamped_to_the_chunk() {
        let words = vec![
            LocalWord {
                start_s: 10.0,
                end_s: 11.0,
                text: "late".into(),
            },
            LocalWord {
                start_s: -1.0,
                end_s: -0.5,
                text: "negative".into(),
            },
        ];
        let words = globalize_words(words, 4_000, 5_000);
        assert_eq!(words[0].end_ms, 5_000);
        assert!(words[0].start_ms < words[0].end_ms);
        assert_eq!(words[1].start_ms, 4_000);
        assert_eq!(words[1].end_ms, 4_001);
    }
}
