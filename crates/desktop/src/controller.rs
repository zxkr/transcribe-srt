//! Central state machine. The UI thread, tray, and hotkey thread only send
//! messages here; audio, inference, and typing run on their own threads.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use asr_core::catalog::{self, Catalog, CatalogModel};
use asr_core::download::{
    self, CancelToken, DownloadProgress, DownloadStage, HfHubTransport, InstallOutcome,
    ProgressSink,
};
use asr_core::streaming::manifest::StepPrecision;
use asr_core::streaming::text::append_segment;
use crossbeam_channel::{Receiver, Sender};

use crate::audio::{self, AudioCommand};
use crate::config::{ActivationMode, AudioSource, Config, config_path, validate_config};
use crate::hotkey::HotkeyCommand;
use crate::inference::InferenceCommand;
use crate::messages::{
    ControllerMsg, DownloadStatus, ModelStatus, Phase, SessionId, SharedState, SourceCaption,
    UiCommand, WorkerEvent, read_state, update_state,
};
use crate::models;
use crate::tray::TrayCommand;
use crate::typer::{Planner, TypeCommand};

pub struct ControllerDeps {
    pub state: SharedState,
    pub wake: Arc<Mutex<Option<eframe::egui::Context>>>,
    pub audio: Sender<AudioCommand>,
    pub inference: Sender<InferenceCommand>,
    pub typing: Sender<TypeCommand>,
    pub hotkey: Sender<HotkeyCommand>,
    pub tray: Sender<TrayCommand>,
    pub controller: Sender<ControllerMsg>,
}

pub fn spawn_controller(
    deps: ControllerDeps,
    commands: Receiver<ControllerMsg>,
) -> anyhow::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("dictation-controller".to_string())
        .spawn(move || {
            let mut controller = Controller::new(deps);
            controller.run(commands);
        })
        .map_err(|error| anyhow::anyhow!("could not spawn controller thread: {error}"))
}

/// Planning state for one audio source. Each lane promotes its own complete
/// words and has its own live preview; typing merges the promoted words.
#[derive(Debug, Default)]
struct LaneState {
    planner: Planner,
    committed: String,
    live: String,
}

/// Arrival-ordered complete words for the single typing session. Labels are
/// never part of this text, and text only ever grows.
#[derive(Debug, Default)]
struct TypingMerge {
    text: String,
    last_source: Option<AudioSource>,
}

impl TypingMerge {
    fn text(&self) -> &str {
        &self.text
    }

    /// Append words newly promoted by `source`. `before` and `after` are that
    /// lane's planned text before and after the update, so only completed
    /// words appear in the extension.
    fn append(&mut self, source: AudioSource, before: &str, after: &str) -> bool {
        let Some(extension) = after.strip_prefix(before) else {
            return false;
        };
        let extension = extension.trim();
        if extension.is_empty() {
            return false;
        }
        let punctuation_only = !extension.chars().any(char::is_alphanumeric);
        if punctuation_only && self.last_source.is_some_and(|last| last != source) {
            return false;
        }
        let chunk = append_segment(&self.text, extension);
        if chunk.is_empty() {
            return false;
        }
        self.text.push_str(&chunk);
        self.last_source = Some(source);
        true
    }
}

fn configured_precision(config: &Config) -> StepPrecision {
    StepPrecision::parse(&config.model_quantization).unwrap_or(StepPrecision::Int8)
}

fn install_model_defaults(config: &mut Config, entry: &CatalogModel, dir: &Path) {
    config.model_dir = dir.to_path_buf();
    config.model_quantization = entry.precision.clone();
    if !entry.contexts_ms.is_empty() && !entry.contexts_ms.contains(&config.future_context_ms) {
        config.future_context_ms = entry
            .contexts_ms
            .iter()
            .copied()
            .min_by_key(|context| context.abs_diff(config.future_context_ms))
            .unwrap_or(640);
    }
    if entry.multilingual {
        let language = config.language.trim();
        if !language.is_empty() && !language.eq_ignore_ascii_case("auto") {
            let supported = language.split('-').all(|part| {
                let code = if part.eq_ignore_ascii_case("kz") {
                    "kk"
                } else {
                    part
                };
                entry
                    .languages
                    .iter()
                    .any(|known| known.eq_ignore_ascii_case(code))
            });
            if !supported {
                config.language = "auto".to_string();
            }
        }
    } else {
        config.language = "auto".to_string();
    }
}

struct ActiveDownload {
    id: String,
    cancel: CancelToken,
}

struct Controller {
    deps: ControllerDeps,
    config: Config,
    phase: Phase,
    model_ready: bool,
    session_counter: SessionId,
    active: Option<SessionId>,
    /// Sources whose recognizers are active in the current session.
    active_sources: Vec<AudioSource>,
    lanes: [LaneState; 2],
    /// Arrival-ordered complete words that have been sent to the typer. The
    /// overlay groups the same words by source instead.
    typing_merge: TypingMerge,
    session_warning: Option<String>,
    ptt_held: bool,
    pending_open_settings: bool,
    pending_start: bool,
    logged_first_update: bool,
    pending_reload: Option<(PathBuf, u32, String, StepPrecision)>,
    active_download: Option<ActiveDownload>,
    status: String,
    wake: Arc<Mutex<Option<eframe::egui::Context>>>,
}

impl Controller {
    fn new(deps: ControllerDeps) -> Self {
        let config = read_state(&deps.state).config;
        let wake = Arc::clone(&deps.wake);
        Self {
            deps,
            config,
            phase: Phase::Idle,
            model_ready: false,
            session_counter: 0,
            active: None,
            active_sources: Vec::new(),
            lanes: std::array::from_fn(|_| LaneState::default()),
            typing_merge: TypingMerge::default(),
            session_warning: None,
            ptt_held: false,
            pending_open_settings: false,
            pending_start: false,
            logged_first_update: false,
            pending_reload: None,
            active_download: None,
            status: String::new(),
            wake,
        }
    }

    fn run(&mut self, commands: Receiver<ControllerMsg>) {
        self.startup();

        while let Ok(message) = commands.recv() {
            match message {
                ControllerMsg::Command(command) => match command {
                    UiCommand::ToggleDictation => {
                        if self.phase == Phase::Idle {
                            self.start_dictation();
                        } else {
                            self.stop_dictation();
                        }
                    }
                    UiCommand::OpenSettings => self.open_settings(),
                    UiCommand::SettingsClosed => {
                        if read_state(&self.deps.state).hotkey_capturing {
                            self.suspend_hotkey(false);
                        }
                        update_state(&self.deps.state, |state| state.settings_open = false);
                    }
                    UiCommand::ApplyConfig(config) => self.apply_config(*config),
                    UiCommand::RefreshDevices => self.refresh_devices(),
                    UiCommand::RefreshModels => self.refresh_models(),
                    UiCommand::DownloadModel(id) => self.download_model(&id),
                    UiCommand::CancelDownload(id) => self.cancel_download(&id),
                    UiCommand::UseModel(id) => self.use_model(&id),
                    UiCommand::SetShowOverlay(show) => self.set_show_overlay(show),
                    UiCommand::SuspendHotkey(suspend) => self.suspend_hotkey(suspend),
                    UiCommand::Quit => {
                        self.shutdown();
                        break;
                    }
                },
                ControllerMsg::Event(event) => self.handle_event(event),
            }
            self.wake_ui();
        }
    }

    fn wake_ui(&self) {
        if let Ok(slot) = self.wake.lock()
            && let Some(context) = slot.as_ref()
        {
            context.request_repaint();
        }
    }

    fn startup(&mut self) {
        let _ = self
            .deps
            .hotkey
            .send(HotkeyCommand::Set(Some(self.config.hotkey.clone())));
        self.refresh_devices();

        self.refresh_models();
        let complete = models::model_complete(&self.config.model_dir);
        tracing::info!(
            "startup: model_dir={} complete={complete} show_overlay={}",
            self.config.model_dir.display(),
            self.config.show_overlay
        );
        if complete {
            self.load_model(
                self.config.model_dir.clone(),
                self.config.future_context_ms,
                self.config.language.clone(),
                configured_precision(&self.config),
            );
        } else {
            self.model_ready = false;
            self.set_status("Streaming model is not downloaded yet.");
            update_state(&self.deps.state, |state| {
                state.model = ModelStatus::Missing;
            });
        }
        self.sync_ui();
        self.sync_tray();
    }

    fn refresh_models(&self) {
        let options = models::scan();
        tracing::info!(
            "models: {}",
            options
                .iter()
                .map(|option| format!(
                    "{} [{}]",
                    option.label,
                    if option.available {
                        "available"
                    } else if option.downloadable {
                        "downloadable"
                    } else {
                        "incomplete"
                    }
                ))
                .collect::<Vec<_>>()
                .join(", ")
        );
        update_state(&self.deps.state, |state| state.models = options);
    }

    fn refresh_devices(&self) {
        let input_devices = audio::input_device_names();
        let output_devices = audio::output_device_names();
        update_state(&self.deps.state, |state| {
            state.input_devices = input_devices;
            state.output_devices = output_devices;
        });
    }

    fn load_model(
        &mut self,
        dir: PathBuf,
        context_ms: u32,
        language: String,
        precision: StepPrecision,
    ) {
        if !models::model_complete(&dir) {
            self.model_ready = false;
            self.set_model_status(ModelStatus::Missing);
            return;
        }
        self.set_model_status(ModelStatus::Loading);
        let threads = thread::available_parallelism()
            .map(|count| count.get().saturating_sub(1).max(1))
            .unwrap_or(2);
        let _ = self.deps.inference.send(InferenceCommand::Load {
            dir,
            future_context_ms: context_ms,
            threads,
            language,
            precision,
        });
    }

    fn start_dictation(&mut self) {
        if self.phase != Phase::Idle {
            return;
        }
        if !self.model_ready {
            let loading = matches!(read_state(&self.deps.state).model, ModelStatus::Loading);
            if loading {
                if self.pending_start {
                    self.pending_start = false;
                    tracing::info!("pending start cancelled while model loads");
                    self.set_status("Model is still loading; dictation cancelled.");
                } else {
                    self.pending_start = true;
                    tracing::info!("start queued while model loads");
                    self.set_status("Model is loading; dictation will start when it is ready.");
                }
                self.sync_ui();
                return;
            }
            tracing::info!("start ignored: model not ready");
            self.pending_start = false;
            self.set_status("The streaming model is not ready. Open Settings to download it.");
            update_state(&self.deps.state, |state| state.settings_open = true);
            return;
        }

        let sources = self.config.enabled_sources();
        if sources.is_empty() {
            self.set_status("Enable at least one audio source in Settings.");
            self.sync_ui();
            return;
        }

        // Dictation should get the settings window out of the way, so focus
        // can return to the window the user wants to type into.
        if read_state(&self.deps.state).settings_open {
            update_state(&self.deps.state, |state| {
                state.settings_open = false;
                state.hotkey_capturing = false;
            });
        }

        self.session_counter = self.session_counter.wrapping_add(1);
        let session = self.session_counter;
        self.active = Some(session);
        self.phase = Phase::Starting;
        self.active_sources.clear();
        self.session_warning = None;
        for lane in &mut self.lanes {
            *lane = LaneState::default();
            lane.planner.start(self.config.typing_mode);
        }
        self.typing_merge = TypingMerge::default();
        self.status.clear();
        self.logged_first_update = false;

        let _ = self.deps.typing.send(TypeCommand::StartSession {
            enabled: self.config.type_into_active_window,
        });
        let _ = self.deps.inference.send(InferenceCommand::Start {
            session,
            sources: sources.clone(),
        });

        tracing::info!(
            "starting session {session} (sources={sources:?}, mode={:?})",
            self.config.typing_mode
        );
        self.set_status("Starting audio...");
        self.sync_ui();
        self.sync_tray();
    }

    fn stop_dictation(&mut self) {
        if !matches!(self.phase, Phase::Starting | Phase::Listening) {
            return;
        }
        let Some(session) = self.active else {
            self.phase = Phase::Idle;
            return;
        };
        self.phase = Phase::Stopping;
        let _ = self.deps.audio.send(AudioCommand::Stop { session });
        self.set_status("Finishing...");
        self.sync_ui();
        self.sync_tray();
    }

    fn open_settings(&mut self) {
        self.refresh_models();
        if self.phase == Phase::Idle {
            update_state(&self.deps.state, |state| state.settings_open = true);
        } else {
            self.pending_open_settings = true;
            self.stop_dictation();
        }
    }

    fn apply_config(&mut self, mut config: Config) {
        config = config.sanitized();
        if let Err(error) = validate_config(&config) {
            self.set_status(format!("Settings not applied: {error}"));
            return;
        }
        let previous = self.config.clone();
        if let Err(error) = config.save(&config_path()) {
            self.set_status(format!("Could not save settings: {error:#}"));
            return;
        }
        self.config = config.clone();
        update_state(&self.deps.state, |state| {
            state.config = config.clone();
            state.hotkey_capturing = false;
        });

        if previous.hotkey != config.hotkey {
            let _ = self
                .deps
                .hotkey
                .send(HotkeyCommand::Set(Some(config.hotkey.clone())));
        }
        let _ = self
            .deps
            .typing
            .send(TypeCommand::SetEnabled(config.type_into_active_window));

        let needs_reload = previous.model_dir != config.model_dir
            || previous.future_context_ms != config.future_context_ms
            || previous.language != config.language
            || previous.model_quantization != config.model_quantization;
        if needs_reload {
            let precision = configured_precision(&config);
            if self.phase == Phase::Idle {
                self.load_model(
                    config.model_dir.clone(),
                    config.future_context_ms,
                    config.language.clone(),
                    precision,
                );
            } else {
                self.pending_reload = Some((
                    config.model_dir.clone(),
                    config.future_context_ms,
                    config.language.clone(),
                    precision,
                ));
                self.stop_dictation();
            }
        }

        self.refresh_models();
        self.set_status("Settings saved.");
        self.sync_ui();
        self.sync_tray();
    }

    fn set_show_overlay(&mut self, show: bool) {
        if self.config.show_overlay == show {
            return;
        }
        self.config.show_overlay = show;
        if let Err(error) = self.config.save(&config_path()) {
            tracing::warn!("could not save overlay setting: {error:#}");
        }
        update_state(&self.deps.state, |state| {
            state.config.show_overlay = show;
        });
        self.sync_tray();
    }

    fn suspend_hotkey(&mut self, suspend: bool) {
        update_state(&self.deps.state, |state| {
            state.hotkey_capturing = suspend;
        });
        let command = if suspend {
            HotkeyCommand::Set(None)
        } else {
            HotkeyCommand::Set(Some(self.config.hotkey.clone()))
        };
        let _ = self.deps.hotkey.send(command);
    }

    fn download_model(&mut self, id: &str) {
        if self.active_download.is_some() {
            return;
        }
        let Some(entry) = Catalog::embedded()
            .get(id)
            .filter(|entry| entry.is_streaming())
            .cloned()
        else {
            self.set_status("That model is not in the download catalog.");
            self.sync_ui();
            return;
        };
        let dir = catalog::install_dir(&entry);
        if download::is_installed(&entry, &dir) {
            self.refresh_models();
            return;
        }
        if !entry.download_configured() {
            self.set_status("Model hosting is not configured in this build.");
            self.sync_ui();
            return;
        }
        let cancel = CancelToken::new();
        self.active_download = Some(ActiveDownload {
            id: id.to_string(),
            cancel: cancel.clone(),
        });
        update_state(&self.deps.state, |state| {
            state.set_download(
                id,
                DownloadStatus::Downloading {
                    downloaded: 0,
                    total: entry.total_bytes,
                    bytes_per_sec: None,
                },
            );
        });
        self.set_status(format!("Downloading {}...", entry.name));
        self.sync_ui();

        let controller = self.deps.controller.clone();
        let event_id = id.to_string();
        let total = entry.total_bytes;
        let progress_controller = controller.clone();
        let progress_id = event_id.clone();
        let started = Instant::now();
        let progress: ProgressSink = Arc::new(move |update: DownloadProgress| {
            let elapsed = started.elapsed().as_secs_f64().max(0.05);
            let verifying = update.stage == DownloadStage::Verifying;
            let rate = if verifying {
                None
            } else {
                Some(update.downloaded as f64 / elapsed)
            };
            let _ = progress_controller.send(ControllerMsg::Event(WorkerEvent::DownloadProgress {
                id: progress_id.clone(),
                downloaded: update.downloaded.min(total),
                total,
                bytes_per_sec: rate,
                verifying,
            }));
        });
        let entry_for_worker = entry.clone();
        thread::spawn(move || {
            let outcome = match HfHubTransport::new() {
                Ok(transport) => download::install(
                    &entry_for_worker,
                    &dir,
                    &catalog::models_root(),
                    &transport,
                    &progress,
                    &cancel,
                )
                .map_err(|error| format!("{error:#}")),
                Err(error) => Err(format!("{error:#}")),
            };
            let _ = controller.send(ControllerMsg::Event(WorkerEvent::DownloadFinished {
                id: event_id,
                outcome,
            }));
        });
    }

    fn cancel_download(&mut self, id: &str) {
        let Some(active) = self.active_download.as_ref() else {
            return;
        };
        if active.id != id {
            return;
        }
        active.cancel.cancel();
        update_state(&self.deps.state, |state| {
            state.set_download(id, DownloadStatus::Cancelling);
        });
        self.set_status("Cancelling download...");
        self.sync_ui();
    }

    fn use_model(&mut self, id: &str) {
        let Some(entry) = Catalog::embedded()
            .get(id)
            .filter(|entry| entry.is_streaming())
            .cloned()
        else {
            self.set_status("That model is not in the download catalog.");
            self.sync_ui();
            return;
        };
        let dir = catalog::install_dir(&entry);
        if !download::is_installed(&entry, &dir) {
            self.set_status(format!("{} is not installed yet.", entry.name));
            self.sync_ui();
            return;
        }
        let mut config = self.config.clone();
        install_model_defaults(&mut config, &entry, &dir);
        config = config.sanitized();
        if let Err(error) = validate_config(&config) {
            self.set_status(format!("Settings not applied: {error}"));
            self.sync_ui();
            return;
        }
        if let Err(error) = config.save(&config_path()) {
            self.set_status(format!("Could not save settings: {error:#}"));
            self.sync_ui();
            return;
        }
        let precision = configured_precision(&config);
        self.config = config.clone();
        update_state(&self.deps.state, |state| {
            state.config = config.clone();
        });
        if self.phase == Phase::Idle {
            self.load_model(
                dir,
                config.future_context_ms,
                config.language.clone(),
                precision,
            );
            self.set_status(format!("Loading {}...", entry.name));
        } else {
            self.pending_reload = Some((
                dir,
                config.future_context_ms,
                config.language.clone(),
                precision,
            ));
            self.set_status(format!("{} will be used when dictation stops.", entry.name));
        }
        self.refresh_models();
        self.sync_ui();
        self.sync_tray();
    }

    fn handle_event(&mut self, event: WorkerEvent) {
        match event {
            WorkerEvent::HotkeyPressed => match self.config.activation_mode {
                ActivationMode::Toggle => {
                    if self.phase == Phase::Idle {
                        self.start_dictation();
                    } else if matches!(self.phase, Phase::Starting | Phase::Listening) {
                        self.stop_dictation();
                    }
                }
                ActivationMode::PushToTalk => {
                    if !self.ptt_held {
                        self.ptt_held = true;
                        if self.phase == Phase::Idle {
                            self.start_dictation();
                        }
                    }
                }
            },
            WorkerEvent::HotkeyReleased => {
                if self.config.activation_mode == ActivationMode::PushToTalk && self.ptt_held {
                    self.ptt_held = false;
                    if matches!(self.phase, Phase::Starting | Phase::Listening) {
                        self.stop_dictation();
                    }
                }
            }
            WorkerEvent::HotkeyError(message) => {
                self.set_status(format!("Hotkey error: {message}"));
                update_state(&self.deps.state, |state| state.hotkey_capturing = false);
            }
            WorkerEvent::InferenceStarted {
                session,
                sources,
                errors,
            } => {
                if self.active != Some(session) {
                    return;
                }
                if self.phase == Phase::Stopping {
                    // The hotkey stopped the session before capture began.
                    let _ = self
                        .deps
                        .inference
                        .send(InferenceCommand::Cancel { session });
                    self.end_session_state();
                    self.set_status("");
                    self.sync_ui();
                    self.sync_tray();
                    return;
                }
                if sources.is_empty() {
                    self.set_status(format!(
                        "Audio recognizer could not start{}.",
                        if errors.is_empty() {
                            String::new()
                        } else {
                            format!(": {}", errors.join("; "))
                        }
                    ));
                    self.end_session_state();
                    self.sync_ui();
                    self.sync_tray();
                    return;
                }

                self.active_sources = sources.clone();
                if !errors.is_empty() {
                    self.session_warning = Some(errors.join(" "));
                    self.set_status(format!("Audio warning: {}", errors.join(" ")));
                }
                let input_device = sources
                    .contains(&AudioSource::Input)
                    .then(|| self.config.input_device.clone());
                let output_device = sources
                    .contains(&AudioSource::Output)
                    .then(|| self.config.output_device.clone());
                let _ = self.deps.audio.send(AudioCommand::Start {
                    session,
                    input_device,
                    output_device,
                });
                self.sync_ui();
            }
            WorkerEvent::AudioStarted { session } => {
                tracing::info!(
                    "audio capture started (session {session}, sources {:?})",
                    self.active_sources
                );
                if self.active == Some(session) {
                    if self.phase == Phase::Starting {
                        self.phase = Phase::Listening;
                        let status = match &self.session_warning {
                            Some(warning) => format!("Listening. {warning}"),
                            None => match self.active_sources.as_slice() {
                                [AudioSource::Input] => "Listening to input...".to_string(),
                                [AudioSource::Output] => "Listening to output...".to_string(),
                                _ => "Listening to input and output...".to_string(),
                            },
                        };
                        self.set_status(status);
                        self.sync_ui();
                        self.sync_tray();
                    } else if self.phase == Phase::Stopping {
                        let _ = self.deps.audio.send(AudioCommand::Stop { session });
                    }
                }
            }
            WorkerEvent::AudioWarning { session, message } => {
                tracing::warn!("audio warning (session {session}): {message}");
                if self.active == Some(session) {
                    self.session_warning = Some(message.clone());
                    self.set_status(format!("Audio warning: {message}"));
                    self.sync_ui();
                }
            }
            WorkerEvent::AudioError { session, message } => {
                tracing::warn!("audio error (session {session}): {message}");
                self.set_status(format!("Audio error: {message}"));
                if session != 0 && self.active == Some(session) {
                    let _ = self.deps.audio.send(AudioCommand::Stop { session });
                    let _ = self
                        .deps
                        .inference
                        .send(InferenceCommand::Cancel { session });
                    self.end_session_state();
                }
                self.sync_ui();
                self.sync_tray();
            }
            WorkerEvent::InferReady { label } => {
                tracing::info!("streaming model ready: {label}");
                self.model_ready = true;
                update_state(&self.deps.state, |state| {
                    state.model = ModelStatus::Ready;
                    state.status = format!("{label} ready");
                });
                self.set_status("");
                if self.pending_start {
                    self.pending_start = false;
                    self.start_dictation();
                }
                self.sync_ui();
                self.sync_tray();
            }
            WorkerEvent::InferError { message, fatal } => {
                tracing::warn!("inference error (fatal={fatal}): {message}");
                if fatal {
                    self.model_ready = false;
                    update_state(&self.deps.state, |state| {
                        state.model = ModelStatus::Error(message.clone());
                    });
                    self.set_status(format!("Model error: {message}"));
                } else {
                    self.set_status(format!("Inference error: {message}"));
                }
                if let Some(session) = self.active.take() {
                    let _ = self.deps.audio.send(AudioCommand::Stop { session });
                    self.end_session_state();
                }
                self.sync_ui();
                self.sync_tray();
            }
            WorkerEvent::InferLaneError {
                session,
                source,
                message,
            } => {
                if self.active != Some(session) {
                    return;
                }
                tracing::warn!("{} recognizer error: {message}", source.label());
                self.active_sources.retain(|item| *item != source);
                self.lanes[source.index()].live.clear();
                let _ = self
                    .deps
                    .audio
                    .send(AudioCommand::StopSource { session, source });
                let message = format!("{} recognizer stopped: {message}", source.label());
                if self.active_sources.is_empty() {
                    self.set_status(format!("Inference error: {message}"));
                    self.end_session_state();
                } else {
                    self.session_warning = Some(message.clone());
                    self.set_status(format!("Audio warning: {message}"));
                }
                self.sync_ui();
                self.sync_tray();
            }
            WorkerEvent::InferUpdate {
                session,
                source,
                output,
            } => {
                if self.active != Some(session) || !self.active_sources.contains(&source) {
                    return;
                }
                if !self.logged_first_update
                    && (!output.partial.is_empty() || !output.committed.is_empty())
                {
                    self.logged_first_update = true;
                    tracing::info!(
                        "first transcript update (session {session}, {}): partial={:?} committed={:?}",
                        source.label(),
                        output.partial,
                        output.committed
                    );
                }
                let (before, after) = {
                    let lane = &mut self.lanes[source.index()];
                    let before = lane.planner.desired().to_string();
                    // Same order the typer used to receive them: finalized
                    // segment first, then the live hypothesis.
                    if !output.committed.is_empty() {
                        lane.planner.commit(&output.committed);
                    }
                    lane.planner.partial(&output.partial);
                    let after = lane.planner.desired().to_string();
                    lane.committed = after.clone();
                    lane.live = lane.planner.live(&output.partial).to_string();
                    (before, after)
                };
                let typed_changed = self.typing_merge.append(source, &before, &after);
                self.sync_ui();
                if typed_changed {
                    let _ = self
                        .deps
                        .typing
                        .send(TypeCommand::Desired(self.typing_merge.text().to_string()));
                }
            }
            WorkerEvent::InferStopped {
                session,
                source,
                final_text,
            } => {
                if self.active != Some(session) {
                    return;
                }
                let (before, after) = {
                    let lane = &mut self.lanes[source.index()];
                    let before = lane.planner.desired().to_string();
                    if !final_text.is_empty() {
                        lane.planner.commit(&final_text);
                    }
                    let after = lane.planner.desired().to_string();
                    lane.committed = after.clone();
                    lane.live.clear();
                    (before, after)
                };
                let typed_changed = self.typing_merge.append(source, &before, &after);
                self.active_sources.retain(|item| *item != source);
                if typed_changed {
                    self.sync_ui();
                    let _ = self
                        .deps
                        .typing
                        .send(TypeCommand::Desired(self.typing_merge.text().to_string()));
                }
                if self.active_sources.is_empty() {
                    self.end_session_state();
                    self.set_status("");
                }
                self.sync_ui();
                self.sync_tray();
            }
            WorkerEvent::TypingError(message) => {
                self.set_status(message);
                self.sync_ui();
            }
            WorkerEvent::DownloadProgress {
                id,
                downloaded,
                total,
                bytes_per_sec,
                verifying,
            } => {
                if self
                    .active_download
                    .as_ref()
                    .is_some_and(|active| active.id == id)
                {
                    update_state(&self.deps.state, |state| {
                        state.set_download(
                            &id,
                            if verifying {
                                DownloadStatus::Verifying { total }
                            } else {
                                DownloadStatus::Downloading {
                                    downloaded,
                                    total,
                                    bytes_per_sec,
                                }
                            },
                        );
                    });
                }
            }
            WorkerEvent::DownloadFinished { id, outcome } => {
                self.active_download = None;
                match outcome {
                    Ok(InstallOutcome::Installed) => {
                        update_state(&self.deps.state, |state| state.clear_download(&id));
                        self.refresh_models();
                        let model_busy = matches!(
                            read_state(&self.deps.state).model,
                            ModelStatus::Ready | ModelStatus::Loading
                        );
                        if model_busy {
                            self.set_status(
                                "Model downloaded. Use it in Settings when you are ready to switch.",
                            );
                        } else {
                            self.use_model(&id);
                        }
                    }
                    Ok(InstallOutcome::Cancelled) => {
                        update_state(&self.deps.state, |state| {
                            state.set_download(&id, DownloadStatus::Cancelled);
                        });
                        self.refresh_models();
                        self.set_status("Download cancelled. Retry to resume.");
                    }
                    Err(message) => {
                        update_state(&self.deps.state, |state| {
                            state.set_download(&id, DownloadStatus::Failed(message.clone()));
                        });
                        self.refresh_models();
                        self.set_status(format!("Download failed: {message}"));
                    }
                }
                self.sync_ui();
                self.sync_tray();
            }
        }
    }

    fn end_session_state(&mut self) {
        let _ = self.deps.typing.send(TypeCommand::EndSession);
        self.active = None;
        self.phase = Phase::Idle;
        self.active_sources.clear();
        self.session_warning = None;
        for lane in &mut self.lanes {
            lane.live.clear();
        }
        self.after_idle();
    }

    fn after_idle(&mut self) {
        if let Some((dir, context_ms, language, precision)) = self.pending_reload.take() {
            self.load_model(dir, context_ms, language, precision);
        } else if self.pending_open_settings {
            self.pending_open_settings = false;
            update_state(&self.deps.state, |state| state.settings_open = true);
        }
    }

    fn shutdown(&mut self) {
        if let Some(session) = self.active.take() {
            let _ = self.deps.audio.send(AudioCommand::Stop { session });
        }
        let _ = self.deps.audio.send(AudioCommand::Shutdown);
        let _ = self.deps.inference.send(InferenceCommand::Shutdown);
        let _ = self.deps.typing.send(TypeCommand::Shutdown);
        let _ = self.deps.hotkey.send(HotkeyCommand::Shutdown);
        let _ = self.deps.tray.send(TrayCommand::Shutdown);
        let _ = self.config.save(&config_path());
        update_state(&self.deps.state, |state| {
            state.quit = true;
        });
    }

    fn set_status(&mut self, status: impl Into<String>) {
        self.status = status.into();
        let status = self.status.clone();
        update_state(&self.deps.state, |state| state.status = status);
    }

    fn set_model_status(&self, model: ModelStatus) {
        update_state(&self.deps.state, |state| state.model = model);
    }

    fn sync_ui(&self) {
        let phase = self.phase;
        let sources: [SourceCaption; 2] = std::array::from_fn(|index| SourceCaption {
            committed: self.lanes[index].committed.clone(),
            live: self.lanes[index].live.clone(),
        });
        let status = self.status.clone();
        let config = self.config.clone();
        update_state(&self.deps.state, |state| {
            state.phase = phase;
            state.sources = sources;
            state.status = status;
            state.config = config;
        });
    }

    fn sync_tray(&self) {
        let active = self.phase.is_active();
        let tooltip = match self.phase {
            Phase::Idle if self.model_ready => "transcribe-srt — ready".to_string(),
            Phase::Idle => "transcribe-srt — model not ready".to_string(),
            Phase::Starting => "transcribe-srt — starting audio...".to_string(),
            Phase::Listening => "transcribe-srt — listening".to_string(),
            Phase::Stopping => "transcribe-srt — finishing...".to_string(),
        };
        let _ = self.deps.tray.send(TrayCommand::Update {
            active,
            show_overlay: self.config.show_overlay,
            tooltip,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::TypingMerge;
    use crate::config::AudioSource;

    #[test]
    fn interleaved_lanes_type_in_completion_order_without_labels() {
        let mut merge = TypingMerge::default();
        assert!(merge.append(AudioSource::Input, "", "Hello"));
        assert!(merge.append(AudioSource::Output, "", "world"));
        assert!(!merge.append(AudioSource::Input, "Hello", "Hello"));
        assert!(merge.append(AudioSource::Input, "Hello", "Hello, how"));
        assert_eq!(merge.text(), "Hello world, how");
        assert!(!merge.text().contains("INPUT"));
        assert!(!merge.text().contains("OUTPUT"));
    }

    #[test]
    fn live_preview_growth_without_promotion_is_not_typed() {
        let mut merge = TypingMerge::default();
        assert!(merge.append(AudioSource::Input, "", "one"));
        assert!(!merge.append(AudioSource::Input, "one", "one"));
    }

    #[test]
    fn late_punctuation_from_the_other_lane_does_not_rewrite_typed_text() {
        let mut merge = TypingMerge::default();
        assert!(merge.append(AudioSource::Input, "", "Hello"));
        assert!(merge.append(AudioSource::Output, "", "world"));
        assert!(!merge.append(AudioSource::Input, "Hello", "Hello."));
        assert_eq!(merge.text(), "Hello world");

        // Punctuation from the lane that typed last still joins normally.
        assert!(merge.append(AudioSource::Output, "world", "world!"));
        assert_eq!(merge.text(), "Hello world!");
    }

    #[test]
    fn single_lane_matches_its_own_planned_text() {
        let mut merge = TypingMerge::default();
        assert!(merge.append(AudioSource::Input, "", "Early in"));
        assert!(merge.append(AudioSource::Input, "Early in", "Early in the morning."));
        assert_eq!(merge.text(), "Early in the morning.");
    }
}
