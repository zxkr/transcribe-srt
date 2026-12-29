//! Audio capture lanes: microphone input and Windows output loopback.
//!
//! Each enabled source is an independent lane with its own cpal stream,
//! lock-free ring, downmix and streaming resample to 16 kHz mono. The cpal
//! data callback only converts samples to f32 and calls `try_push` on a
//! preallocated ring buffer. Downmixing, resampling and all allocation happen
//! on the dedicated audio thread. Nothing is written to disk.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, StreamConfig};
use crossbeam_channel::{Receiver, Sender};
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use rubato::audioadapter_buffers::owned::InterleavedOwned;
use rubato::{Fft, FixedSync, Resampler};
use zeroize::Zeroize;

use crate::config::AudioSource;
use crate::inference::InferenceCommand;
use crate::messages::{ControllerMsg, SessionId, WorkerEvent};

pub const TARGET_RATE: u32 = 16_000;
const RESAMPLE_CHUNK: usize = 1024;
const SEND_BATCH_SAMPLES: usize = 2560; // 160 ms at 16 kHz

#[derive(Debug, Clone)]
pub enum AudioCommand {
    /// `Some(device)` enables a lane; an empty name selects the system default.
    Start {
        session: SessionId,
        input_device: Option<String>,
        output_device: Option<String>,
    },
    Stop {
        session: SessionId,
    },
    StopSource {
        session: SessionId,
        source: AudioSource,
    },
    Shutdown,
}

pub fn input_device_names() -> Vec<String> {
    let host = cpal::default_host();
    device_names(
        host.input_devices()
            .map(|devices| devices.map(|device| device.to_string()).collect::<Vec<_>>())
            .unwrap_or_default(),
    )
}

pub fn output_device_names() -> Vec<String> {
    let host = cpal::default_host();
    device_names(
        host.output_devices()
            .map(|devices| devices.map(|device| device.to_string()).collect::<Vec<_>>())
            .unwrap_or_default(),
    )
}

fn device_names(mut names: Vec<String>) -> Vec<String> {
    names.sort();
    names.dedup();
    names
}

fn source_noun(source: AudioSource) -> &'static str {
    match source {
        AudioSource::Input => "input",
        AudioSource::Output => "output",
    }
}

pub fn spawn_audio(
    commands: Receiver<AudioCommand>,
    inference: Sender<InferenceCommand>,
    controller: Sender<ControllerMsg>,
) -> anyhow::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("audio-capture".to_string())
        .spawn(move || {
            if let Err(error) = run(commands, inference, controller.clone()) {
                let _ = controller.send(ControllerMsg::Event(WorkerEvent::AudioError {
                    session: 0,
                    message: format!("audio thread stopped: {error:#}"),
                }));
            }
        })
        .map_err(|error| anyhow::anyhow!("could not spawn audio thread: {error}"))
}

fn send_event(controller: &Sender<ControllerMsg>, event: WorkerEvent) {
    let _ = controller.send(ControllerMsg::Event(event));
}

fn run(
    commands: Receiver<AudioCommand>,
    inference: Sender<InferenceCommand>,
    controller: Sender<ControllerMsg>,
) -> Result<()> {
    let mut capture: Option<SessionCapture> = None;

    loop {
        if let Some(active) = capture.as_mut() {
            let mut stop = false;
            let mut shutdown = false;
            let mut stop_sources = Vec::new();
            loop {
                match commands.try_recv() {
                    Ok(AudioCommand::Stop { session }) => {
                        if session == active.session {
                            stop = true;
                            break;
                        }
                    }
                    Ok(AudioCommand::StopSource { session, source }) => {
                        if session == active.session {
                            stop_sources.push(source);
                        }
                    }
                    Ok(AudioCommand::Start { .. }) => {
                        tracing::warn!("ignoring Start while capture is already active");
                    }
                    Ok(AudioCommand::Shutdown) => {
                        shutdown = true;
                        break;
                    }
                    Err(crossbeam_channel::TryRecvError::Empty) => break,
                    Err(crossbeam_channel::TryRecvError::Disconnected) => {
                        shutdown = true;
                        break;
                    }
                }
            }

            if shutdown {
                if let Some(mut finished) = capture.take() {
                    finished.stop_all(&inference);
                }
                return Ok(());
            }
            if stop {
                if let Some(mut finished) = capture.take() {
                    finished.stop_all(&inference);
                }
                continue;
            }
            if !stop_sources.is_empty() {
                let mut emptied = false;
                for source in stop_sources {
                    if !active.stop_source(source, &inference) {
                        emptied = true;
                    }
                }
                if emptied {
                    capture = None;
                    continue;
                }
            }

            let failures = active.pump(&inference);
            for (source, message) in failures {
                if let Some(mut lane) = active.take_lane(source) {
                    lane.stop(&inference);
                }
                let session = active.session;
                let message = format!("{} capture failed: {message}", source.label());
                if active.lanes.is_empty() {
                    capture = None;
                    send_event(&controller, WorkerEvent::AudioError { session, message });
                    break;
                }
                send_event(&controller, WorkerEvent::AudioWarning { session, message });
            }

            if capture.is_some() {
                thread::sleep(Duration::from_millis(5));
            }
            continue;
        }

        match commands.recv() {
            Ok(AudioCommand::Start {
                session,
                input_device,
                output_device,
            }) => {
                let mut lanes = Vec::new();
                let mut failures = Vec::new();
                for (source, device) in [
                    (AudioSource::Input, input_device),
                    (AudioSource::Output, output_device),
                ] {
                    let Some(device) = device else {
                        continue;
                    };
                    match CaptureLane::open(session, source, &device) {
                        Ok(lane) => lanes.push(lane),
                        Err(error) => failures.push((source, format!("{error:#}"))),
                    }
                }

                if lanes.is_empty() {
                    let message = failures
                        .iter()
                        .map(|(_, message)| message.as_str())
                        .collect::<Vec<_>>()
                        .join("; ");
                    send_event(
                        &controller,
                        WorkerEvent::AudioError {
                            session,
                            message: if message.is_empty() {
                                "no audio source was selected".to_string()
                            } else {
                                message
                            },
                        },
                    );
                    continue;
                }

                send_event(&controller, WorkerEvent::AudioStarted { session });
                for (source, message) in failures {
                    send_event(
                        &controller,
                        WorkerEvent::AudioWarning {
                            session,
                            message: format!("{} capture did not start: {message}", source.label()),
                        },
                    );
                    // The recognizer for this lane is already active. Ending
                    // it removes the lane so the session can finish normally.
                    let _ = inference.send(InferenceCommand::AudioEnded { session, source });
                }
                capture = Some(SessionCapture { session, lanes });
            }
            Ok(AudioCommand::Stop { .. }) | Ok(AudioCommand::StopSource { .. }) => {}
            Ok(AudioCommand::Shutdown) => return Ok(()),
            Err(_) => return Ok(()),
        }
    }
}

struct SessionCapture {
    session: SessionId,
    lanes: Vec<CaptureLane>,
}

impl SessionCapture {
    fn pump(&mut self, inference: &Sender<InferenceCommand>) -> Vec<(AudioSource, String)> {
        let mut failures = Vec::new();
        for lane in &mut self.lanes {
            if let Some(message) = lane.pump(inference) {
                failures.push((lane.source, message));
            }
        }
        failures
    }

    fn take_lane(&mut self, source: AudioSource) -> Option<CaptureLane> {
        let index = self.lanes.iter().position(|lane| lane.source == source)?;
        Some(self.lanes.remove(index))
    }

    fn stop_source(&mut self, source: AudioSource, inference: &Sender<InferenceCommand>) -> bool {
        if let Some(mut lane) = self.take_lane(source) {
            lane.stop(inference);
        }
        !self.lanes.is_empty()
    }

    fn stop_all(&mut self, inference: &Sender<InferenceCommand>) {
        for lane in &mut self.lanes {
            lane.stop(inference);
        }
        self.lanes.clear();
    }
}

struct ResamplerState {
    fft: Fft<f32>,
    chunk: usize,
}

struct CaptureLane {
    session: SessionId,
    source: AudioSource,
    stream: Option<cpal::Stream>,
    consumer: HeapCons<f32>,
    channels: usize,
    raw: Vec<f32>,
    mono: Vec<f32>,
    pending_mono: Vec<f32>,
    resampler: Option<ResamplerState>,
    out_pending: Vec<f32>,
    dropped: Arc<AtomicU64>,
    error: Arc<Mutex<Option<String>>>,
    logged_chunk: bool,
    chunks_sent: u64,
    chunk_peak: f32,
}

impl CaptureLane {
    fn open(session: SessionId, source: AudioSource, device_name: &str) -> Result<Self> {
        let host = cpal::default_host();
        let device = resolve_device(&host, source, device_name)?;
        let noun = source_noun(source);
        let supported = match source {
            AudioSource::Input => device.default_input_config(),
            // Playback endpoints reject input configs; their output format is
            // also the format cpal's WASAPI loopback captures in.
            AudioSource::Output => device.default_output_config(),
        }
        .with_context(|| format!("could not query {noun} format for {device}"))?;
        let sample_rate = supported.sample_rate();
        let channels = usize::from(supported.channels());
        let sample_format = supported.sample_format();
        let config = supported.config();
        if channels == 0 {
            bail!("{noun} device {device} reported zero channels");
        }
        tracing::info!("using {noun} device: {device}");

        let capacity = (sample_rate as usize * channels * 4).max(32_768);
        let (producer, consumer) = HeapRb::<f32>::new(capacity).split();
        let dropped = Arc::new(AtomicU64::new(0));
        let error = Arc::new(Mutex::new(None));

        let stream = match sample_format {
            SampleFormat::F32 => {
                build_stream::<f32>(&device, &config, producer, &dropped, &error, source)
            }
            SampleFormat::I16 => {
                build_stream::<i16>(&device, &config, producer, &dropped, &error, source)
            }
            SampleFormat::U16 => {
                build_stream::<u16>(&device, &config, producer, &dropped, &error, source)
            }
            SampleFormat::I32 => {
                build_stream::<i32>(&device, &config, producer, &dropped, &error, source)
            }
            SampleFormat::U32 => {
                build_stream::<u32>(&device, &config, producer, &dropped, &error, source)
            }
            SampleFormat::F64 => {
                build_stream::<f64>(&device, &config, producer, &dropped, &error, source)
            }
            other => bail!("unsupported {noun} sample format {other:?}"),
        }?;
        stream
            .play()
            .with_context(|| format!("could not start capture from {device}"))?;

        let resampler = if sample_rate == TARGET_RATE {
            None
        } else {
            Some(ResamplerState {
                fft: Fft::<f32>::new(
                    sample_rate as usize,
                    TARGET_RATE as usize,
                    RESAMPLE_CHUNK,
                    1,
                    FixedSync::Input,
                )
                .with_context(|| {
                    format!("could not construct a {sample_rate} Hz -> {TARGET_RATE} Hz resampler")
                })?,
                chunk: RESAMPLE_CHUNK,
            })
        };

        Ok(Self {
            session,
            source,
            stream: Some(stream),
            consumer,
            channels,
            raw: Vec::with_capacity(capacity.min(16_384)),
            mono: Vec::with_capacity(4096),
            pending_mono: Vec::with_capacity(RESAMPLE_CHUNK * 2),
            resampler,
            out_pending: Vec::with_capacity(SEND_BATCH_SAMPLES * 2),
            dropped,
            error,
            logged_chunk: false,
            chunks_sent: 0,
            chunk_peak: 0.0,
        })
    }

    /// Returns a stream error message when the device reported one.
    fn pump(&mut self, inference: &Sender<InferenceCommand>) -> Option<String> {
        if let Ok(mut slot) = self.error.lock()
            && let Some(message) = slot.take()
        {
            return Some(message);
        }

        while let Some(sample) = self.consumer.try_pop() {
            self.raw.push(sample);
        }
        self.downmix();
        self.resample_ready();

        if self.out_pending.len() >= SEND_BATCH_SAMPLES {
            let peak = self
                .out_pending
                .iter()
                .fold(0.0f32, |peak, sample| peak.max(sample.abs()));
            self.chunk_peak = self.chunk_peak.max(peak);
            let noun = source_noun(self.source);
            if !self.logged_chunk {
                self.logged_chunk = true;
                tracing::info!(
                    "first {noun} chunk sent (session {}, peak={peak:.4})",
                    self.session
                );
            }
            self.chunks_sent += 1;
            if self.chunks_sent % 10 == 0 {
                tracing::info!(
                    "{noun} level (session {}): peak over last 1.6s = {:.4}",
                    self.session,
                    self.chunk_peak
                );
                self.chunk_peak = 0.0;
            }
            let samples = std::mem::take(&mut self.out_pending);
            let _ = inference.send(InferenceCommand::Chunk {
                session: self.session,
                source: self.source,
                samples,
            });
        }
        None
    }

    fn downmix(&mut self) {
        let channels = self.channels;
        let frames = self.raw.len() / channels;
        if frames == 0 {
            return;
        }
        self.mono.clear();
        self.mono.reserve(frames);
        for frame in 0..frames {
            let start = frame * channels;
            let sum: f32 = self.raw[start..start + channels].iter().copied().sum();
            self.mono.push(sum / channels as f32);
        }
        self.raw.drain(..frames * channels);
        self.pending_mono.extend_from_slice(&self.mono);
        self.mono.clear();
    }

    fn resample_ready(&mut self) {
        let Some(resampler) = self.resampler.as_mut() else {
            if !self.pending_mono.is_empty() {
                self.out_pending.append(&mut self.pending_mono);
            }
            return;
        };

        while self.pending_mono.len() >= resampler.chunk {
            let input: Vec<f32> = self.pending_mono.drain(..resampler.chunk).collect();
            match process_chunk(&mut resampler.fft, input, resampler.chunk) {
                Ok(output) => self.out_pending.extend_from_slice(&output),
                Err(error) => {
                    tracing::warn!("resampler error: {error:#}");
                    break;
                }
            }
        }
    }

    fn stop(&mut self, inference: &Sender<InferenceCommand>) {
        // Dropping the stream stops the callback before we drain the ring.
        self.stream.take();

        while let Some(sample) = self.consumer.try_pop() {
            self.raw.push(sample);
        }
        self.downmix();

        if let Some(resampler) = self.resampler.as_mut() {
            if !self.pending_mono.is_empty() {
                let available = self.pending_mono.len().min(resampler.chunk);
                let mut padded = std::mem::take(&mut self.pending_mono);
                padded.resize(resampler.chunk, 0.0);
                if let Ok(output) = process_chunk(&mut resampler.fft, padded, resampler.chunk) {
                    // Keep the proportion of real input so the tail is not
                    // extended by the zero padding.
                    let keep = (output.len() * available) / resampler.chunk;
                    self.out_pending.extend_from_slice(&output[..keep]);
                }
            }
        } else {
            self.out_pending.append(&mut self.pending_mono);
        }

        if !self.out_pending.is_empty() {
            let samples = std::mem::take(&mut self.out_pending);
            let _ = inference.send(InferenceCommand::Chunk {
                session: self.session,
                source: self.source,
                samples,
            });
        }
        let _ = inference.send(InferenceCommand::AudioEnded {
            session: self.session,
            source: self.source,
        });

        let dropped = self.dropped.load(Ordering::Relaxed);
        if dropped > 0 {
            tracing::warn!(
                "{} audio ring overflowed; dropped {dropped} samples",
                source_noun(self.source)
            );
        }

        self.raw.zeroize();
        self.mono.zeroize();
        self.pending_mono.zeroize();
        self.out_pending.zeroize();
    }
}

fn resolve_device(
    host: &cpal::Host,
    source: AudioSource,
    device_name: &str,
) -> Result<cpal::Device> {
    let noun = source_noun(source);
    let default = || match source {
        AudioSource::Input => host.default_input_device(),
        AudioSource::Output => host.default_output_device(),
    };
    if device_name.trim().is_empty() {
        return default().ok_or_else(|| anyhow!("no default {noun} device is available"));
    }

    let found = match source {
        AudioSource::Input => host
            .input_devices()
            .ok()
            .and_then(|mut devices| devices.find(|device| device.to_string() == device_name)),
        AudioSource::Output => host
            .output_devices()
            .ok()
            .and_then(|mut devices| devices.find(|device| device.to_string() == device_name)),
    };
    if let Some(device) = found {
        return Ok(device);
    }
    tracing::warn!("{noun} device {device_name:?} was not found; using the system default");
    default().ok_or_else(|| {
        anyhow!("{noun} device {device_name:?} was not found and there is no default")
    })
}

fn process_chunk(fft: &mut Fft<f32>, input: Vec<f32>, chunk: usize) -> Result<Vec<f32>> {
    let adapter = InterleavedOwned::new_from(input, 1, chunk)
        .context("could not wrap audio for resampling")?;
    let output = fft
        .process(&adapter, None)
        .context("streaming resample failed")?;
    Ok(output.take_data())
}

fn build_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    mut producer: HeapProd<f32>,
    dropped: &Arc<AtomicU64>,
    error: &Arc<Mutex<Option<String>>>,
    source: AudioSource,
) -> Result<cpal::Stream>
where
    T: SizedSample + Sample,
    f32: FromSample<T>,
{
    let dropped = Arc::clone(dropped);
    let error = Arc::clone(error);
    let noun = source_noun(source);
    let stream = device
        .build_input_stream::<T, _, _>(
            config.clone(),
            move |data: &[T], _| {
                // Audio callback: no allocation, no syscalls, no blocking.
                for &sample in data {
                    let value: f32 = sample.to_sample::<f32>();
                    if producer.try_push(value).is_err() {
                        dropped.fetch_add(1, Ordering::Relaxed);
                    }
                }
            },
            move |stream_error| {
                // A single xrun is a glitch, not a reason to end capture.
                if matches!(
                    stream_error.kind(),
                    cpal::ErrorKind::Xrun
                        | cpal::ErrorKind::DeviceChanged
                        | cpal::ErrorKind::RealtimeDenied
                ) {
                    tracing::debug!("{noun} stream notice: {stream_error}");
                    return;
                }
                tracing::warn!("{noun} stream error: {stream_error}");
                if let Ok(mut slot) = error.lock() {
                    *slot = Some(format!("{stream_error}"));
                }
            },
            None,
        )
        .with_context(|| format!("could not open the {noun} stream"))?;
    Ok(stream)
}
