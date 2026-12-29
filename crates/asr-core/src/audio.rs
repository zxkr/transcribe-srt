use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use indicatif::ProgressBar;
use rubato::audioadapter_buffers::owned::InterleavedOwned;
use rubato::{Fft, FixedSync, Resampler};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia_opus::OpusDecoder;

pub const TARGET_RATE: u32 = 16_000;

/// Mono 16 kHz audio plus enough source metadata for reporting.
pub struct Audio16k {
    pub samples: Vec<f32>,
    pub source_rate: u32,
    pub source_channels: usize,
    pub resampled: bool,
    /// The container ended with a partial packet/page; complete decoded audio was kept.
    pub truncated: bool,
}

impl Audio16k {
    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / TARGET_RATE as f64
    }
}

/// Decode any Symphonia-supported file to mono `f32`, then resample to 16 kHz.
pub fn load_16k_mono(path: &Path, progress: &ProgressBar) -> Result<Audio16k> {
    let file = File::open(path)
        .with_context(|| format!("could not open input audio {}", path.display()))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|extension| extension.to_str()) {
        // Symphonia's Ogg demuxer handles both `.ogg` and bare Opus streams; the
        // registry below supplies the Opus decoder.
        let extension = if extension.eq_ignore_ascii_case("opus") {
            "ogg"
        } else {
            extension
        };
        hint.with_extension(extension);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .with_context(|| {
            format!(
                "unsupported or corrupt media container: {}. \
                 Supported containers include WAV, FLAC, MP3, OGG/Vorbis, OGG/Opus, M4A/MP4, \
                 MKV/WebM, AIFF and CAF.",
                path.display()
            )
        })?;

    let track = format
        .default_track(TrackType::Audio)
        .context("the file has no decodable audio track")?;
    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .cloned()
        .context("the audio track has no codec parameters")?;

    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);

    let mut decoder = codecs
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
        .with_context(|| {
            format!(
                "unsupported audio codec {:?}; rebuild with the corresponding Symphonia codec feature",
                audio_params.codec
            )
        })?;

    let mut mono = Vec::<f32>::new();
    let mut interleaved = Vec::<f32>::new();
    let mut source_rate = None;
    let mut source_channels = 0usize;
    let mut packets = 0u64;
    let mut truncated = false;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::IoError(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                // Recorders can leave the final Ogg page unfinished (or the file can be
                // copied while still being written). Keep every complete packet already
                // decoded instead of discarding the whole recording.
                truncated = true;
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                bail!("the media stream changed tracks mid-file; this is not supported")
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("failed while reading packets from {}", path.display())
                });
            }
        };

        if packet.track_id != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(buffer) => {
                let spec = buffer.spec();
                let channels = spec.channels().count();
                let rate = spec.rate();
                if channels == 0 {
                    continue;
                }
                if let Some(expected) = source_rate {
                    if rate != expected {
                        bail!(
                            "audio sample rate changed mid-stream ({} Hz -> {} Hz); \
                             this is not supported",
                            expected,
                            rate
                        );
                    }
                } else {
                    source_rate = Some(rate);
                    source_channels = channels;
                }

                interleaved.resize(buffer.samples_interleaved(), 0.0);
                buffer.copy_to_slice_interleaved(&mut interleaved);
                downmix_into(&interleaved, channels, &mut mono);

                packets += 1;
                if packets.is_multiple_of(64) {
                    let seconds = mono.len() as f64 / rate as f64;
                    progress.set_message(format!(
                        "decoding {} | {:.1}s decoded | {} ch @ {} Hz",
                        path.file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or("audio"),
                        seconds,
                        channels,
                        rate
                    ));
                }
            }
            Err(SymphoniaError::DecodeError(_)) | Err(SymphoniaError::IoError(_)) => continue,
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "audio decode failed after {} packets in {}",
                        packets,
                        path.display()
                    )
                });
            }
        }
    }

    let source_rate = source_rate.context("no audio samples were decoded")?;
    if mono.is_empty() {
        bail!("the audio track decoded to zero samples");
    }

    let source_seconds = mono.len() as f64 / source_rate as f64;
    progress.set_message(format!(
        "decoded {:.1}s of {} channel audio at {} Hz",
        source_seconds, source_channels, source_rate
    ));

    let (samples, resampled) = if source_rate == TARGET_RATE {
        (mono, false)
    } else {
        progress.set_message(format!(
            "resampling {} Hz -> {} Hz with FFT sinc/Blackman-Harris2",
            source_rate, TARGET_RATE
        ));
        (resample_to_16k(mono, source_rate)?, true)
    };

    if samples.is_empty() {
        bail!("resampling produced zero samples");
    }

    Ok(Audio16k {
        samples,
        source_rate,
        source_channels,
        resampled,
        truncated,
    })
}

fn downmix_into(interleaved: &[f32], channels: usize, output: &mut Vec<f32>) {
    output.reserve(interleaved.len() / channels);
    for frame in interleaved.chunks_exact(channels) {
        let sum = frame.iter().copied().sum::<f32>();
        output.push((sum / channels as f32).clamp(-1.0, 1.0));
    }
}

#[cfg(test)]
fn downmix_interleaved(interleaved: &[f32], channels: usize) -> Vec<f32> {
    let mut output = Vec::new();
    downmix_into(interleaved, channels, &mut output);
    output
}

fn resample_to_16k(mono: Vec<f32>, source_rate: u32) -> Result<Vec<f32>> {
    let frames = mono.len();
    let input = InterleavedOwned::new_from(mono, 1, frames)
        .context("could not wrap decoded audio for resampling")?;
    let mut resampler = Fft::<f32>::new(
        source_rate as usize,
        TARGET_RATE as usize,
        4096,
        1,
        FixedSync::Both,
    )
    .with_context(|| {
        format!(
            "could not construct a {} Hz -> {} Hz FFT resampler",
            source_rate, TARGET_RATE
        )
    })?;

    let output = resampler
        .process_all(&input, frames, None)
        .with_context(|| {
            format!(
                "resampling {} frames from {} Hz failed",
                frames, source_rate
            )
        })?;
    Ok(output.take_data())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_downmix_averages_and_clamps() {
        let interleaved = [1.0, 3.0, -2.0, 2.0, 0.5, 0.25];
        let mono = downmix_interleaved(&interleaved, 2);
        assert_eq!(mono, vec![1.0, 0.0, 0.375]);
    }

    #[test]
    fn multichannel_downmix_ignores_incomplete_frame() {
        let mono = downmix_interleaved(&[0.3, 0.3, 0.3, 99.0], 3);
        assert_eq!(mono, vec![0.3]);
    }

    #[test]
    fn resampler_produces_expected_duration() {
        let source_rate = 44_100u32;
        let frames = source_rate as usize;
        let mut input = Vec::with_capacity(frames);
        for index in 0..frames {
            let phase = std::f32::consts::TAU * 440.0 * index as f32 / source_rate as f32;
            input.push(phase.sin() * 0.25);
        }
        let output = resample_to_16k(input, source_rate).unwrap();
        let expected = TARGET_RATE as usize;
        assert!(
            output.len().abs_diff(expected) <= 2,
            "expected about {expected} samples, got {}",
            output.len()
        );
    }
}
