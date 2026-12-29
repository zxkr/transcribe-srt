//! Dedicated inference thread. It owns one streaming model state per active
//! audio source; loading, audio chunks and model execution never run on the
//! UI or audio-callback threads.

use std::path::PathBuf;
use std::thread;

use asr_core::streaming::manifest::StepPrecision;
use asr_core::streaming::{StreamingConfig, StreamingGigaAm};
use crossbeam_channel::{Receiver, Sender};
use zeroize::Zeroize;

use crate::config::AudioSource;
use crate::messages::{ControllerMsg, SessionId, WorkerEvent};

#[derive(Debug)]
pub enum InferenceCommand {
    Load {
        dir: PathBuf,
        future_context_ms: u32,
        threads: usize,
        language: String,
        precision: StepPrecision,
    },
    /// Ensure a recognizer state for each requested source, reset those
    /// states, and report which lanes are ready. Capture starts only after
    /// `InferenceStarted`, so no chunks arrive while an extra model loads.
    Start {
        session: SessionId,
        sources: Vec<AudioSource>,
    },
    Chunk {
        session: SessionId,
        source: AudioSource,
        samples: Vec<f32>,
    },
    Cancel {
        session: SessionId,
    },
    AudioEnded {
        session: SessionId,
        source: AudioSource,
    },
    Shutdown,
}

struct ModelSpec {
    dir: PathBuf,
    future_context_ms: u32,
    threads: usize,
    language: String,
    precision: StepPrecision,
}

struct ActiveLane {
    source: AudioSource,
    chunks_seen: u64,
}

struct ActiveSession {
    session: SessionId,
    lanes: Vec<ActiveLane>,
}

pub fn spawn_inference(
    commands: Receiver<InferenceCommand>,
    controller: Sender<ControllerMsg>,
) -> anyhow::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("streaming-inference".to_string())
        .spawn(move || run(commands, &controller))
        .map_err(|error| anyhow::anyhow!("could not spawn inference thread: {error}"))
}

fn run(commands: Receiver<InferenceCommand>, controller: &Sender<ControllerMsg>) {
    let mut engines: [Option<StreamingGigaAm>; 2] = [None, None];
    let mut spec: Option<ModelSpec> = None;
    let mut active: Option<ActiveSession> = None;
    let event = |event: WorkerEvent| {
        let _ = controller.send(ControllerMsg::Event(event));
    };

    while let Ok(command) = commands.recv() {
        match command {
            InferenceCommand::Load {
                dir,
                future_context_ms,
                threads,
                language,
                precision,
            } => {
                engines = [None, None];
                active = None;
                spec = Some(ModelSpec {
                    dir: dir.clone(),
                    future_context_ms,
                    threads,
                    language: language.clone(),
                    precision,
                });
                let config = StreamingConfig {
                    future_context_ms,
                    threads,
                    precision,
                    language: Some(language),
                };
                match StreamingGigaAm::load(&dir, &config) {
                    Ok(loaded) => {
                        let label = loaded.label().to_string();
                        engines[AudioSource::Input.index()] = Some(loaded);
                        event(WorkerEvent::InferReady { label });
                    }
                    Err(error) => {
                        event(WorkerEvent::InferError {
                            message: format!("{error:#}"),
                            fatal: true,
                        });
                    }
                }
            }
            InferenceCommand::Start { session, sources } => {
                active = None;
                for engine in engines.iter_mut().flatten() {
                    engine.reset();
                }

                let Some(model) = spec.as_ref() else {
                    event(WorkerEvent::InferError {
                        message: "the streaming model is not ready".to_string(),
                        fatal: false,
                    });
                    continue;
                };

                let mut requested: Vec<AudioSource> = Vec::new();
                for source in sources {
                    if !requested.contains(&source) {
                        requested.push(source);
                    }
                }
                let mut ready = Vec::new();
                let mut errors = Vec::new();
                for &source in &requested {
                    let slot = source.index();
                    if engines[slot].is_none()
                        && let Some(orphan) = AudioSource::ALL.into_iter().find(|other| {
                            !requested.contains(other) && engines[other.index()].is_some()
                        })
                    {
                        engines[slot] = engines[orphan.index()].take();
                    }
                    if engines[slot].is_none() {
                        let threads = (model.threads / requested.len().max(1)).max(1);
                        let config = StreamingConfig {
                            future_context_ms: model.future_context_ms,
                            threads,
                            precision: model.precision,
                            language: Some(model.language.clone()),
                        };
                        match StreamingGigaAm::load(&model.dir, &config) {
                            Ok(loaded) => engines[slot] = Some(loaded),
                            Err(error) => {
                                tracing::warn!(
                                    "{} recognizer could not load: {error:#}",
                                    source.label()
                                );
                                errors.push(format!(
                                    "{} recognizer could not load: {error:#}",
                                    source.label()
                                ));
                                continue;
                            }
                        }
                    }
                    if let Some(engine) = engines[slot].as_mut() {
                        engine.reset();
                        ready.push(source);
                    }
                }

                if ready.is_empty() {
                    event(WorkerEvent::InferError {
                        message: if errors.is_empty() {
                            "no audio source was selected".to_string()
                        } else {
                            errors.join("; ")
                        },
                        fatal: false,
                    });
                    continue;
                }

                active = Some(ActiveSession {
                    session,
                    lanes: ready
                        .iter()
                        .map(|&source| ActiveLane {
                            source,
                            chunks_seen: 0,
                        })
                        .collect(),
                });
                event(WorkerEvent::InferenceStarted {
                    session,
                    sources: ready,
                    errors,
                });
            }
            InferenceCommand::Chunk {
                session,
                source,
                mut samples,
            } => {
                let mut output = None;
                let mut failure = None;
                let slot = source.index();
                if let Some(session_state) = active.as_mut()
                    && session_state.session == session
                    && let Some(lane) = session_state
                        .lanes
                        .iter_mut()
                        .find(|lane| lane.source == source)
                    && let Some(engine) = engines[slot].as_mut()
                {
                    lane.chunks_seen += 1;
                    let peak = samples.iter().fold(0.0f32, |p, s| p.max(s.abs()));
                    match engine.push_samples(&samples) {
                        Ok(result) => {
                            if lane.chunks_seen == 1 || lane.chunks_seen % 10 == 0 {
                                tracing::info!(
                                    "{} inference chunk {} (session {session}): peak={peak:.4} partial={:?}",
                                    source.label(),
                                    lane.chunks_seen,
                                    result.partial
                                );
                            }
                            output = Some(result);
                        }
                        Err(error) => {
                            tracing::warn!("{} inference failed: {error:#}", source.label());
                            failure =
                                Some(format!("{} inference failed: {error:#}", source.label()));
                        }
                    }
                }
                samples.zeroize();

                if let Some(output) = output {
                    event(WorkerEvent::InferUpdate {
                        session,
                        source,
                        output,
                    });
                }
                if let Some(message) = failure {
                    if let Some(engine) = engines[slot].as_mut() {
                        engine.reset();
                    }
                    if let Some(session_state) = active.as_mut()
                        && session_state.session == session
                    {
                        session_state.lanes.retain(|lane| lane.source != source);
                        if session_state.lanes.is_empty() {
                            active = None;
                        }
                    }
                    event(WorkerEvent::InferLaneError {
                        session,
                        source,
                        message,
                    });
                }
            }
            InferenceCommand::AudioEnded { session, source } => {
                let mut final_text = None;
                if let Some(session_state) = active.as_mut()
                    && session_state.session == session
                    && let Some(index) = session_state
                        .lanes
                        .iter()
                        .position(|lane| lane.source == source)
                {
                    session_state.lanes.remove(index);
                    let slot = source.index();
                    let text = match engines[slot].as_mut() {
                        Some(engine) => match engine.flush() {
                            Ok(text) => text,
                            Err(error) => {
                                tracing::warn!(
                                    "{} finalizing speech failed: {error:#}",
                                    source.label()
                                );
                                String::new()
                            }
                        },
                        None => String::new(),
                    };
                    if let Some(engine) = engines[slot].as_mut() {
                        engine.reset();
                    }
                    final_text = Some(text);
                }
                if let Some(final_text) = final_text {
                    event(WorkerEvent::InferStopped {
                        session,
                        source,
                        final_text,
                    });
                }
                if active
                    .as_ref()
                    .is_some_and(|state| state.session == session && state.lanes.is_empty())
                {
                    active = None;
                }
            }
            InferenceCommand::Cancel { session } => {
                if let Some(session_state) = active.as_ref()
                    && session_state.session == session
                {
                    for lane in &session_state.lanes {
                        if let Some(engine) = engines[lane.source.index()].as_mut() {
                            engine.reset();
                        }
                    }
                    active = None;
                }
            }
            InferenceCommand::Shutdown => break,
        }
    }

    if let Some(session_state) = active.take() {
        for lane in session_state.lanes {
            if let Some(engine) = engines[lane.source.index()].as_mut() {
                engine.reset();
            }
        }
    }
}
