//! Messages shared by the UI, controller, and worker threads.

use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use asr_core::streaming::StreamingOutput;
use asr_core::streaming::manifest::StepPrecision;

use crate::config::{AudioSource, Config};

pub type SessionId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Idle,
    Starting,
    Listening,
    Stopping,
}

impl Phase {
    pub fn is_active(self) -> bool {
        !matches!(self, Self::Idle)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStatus {
    Loading,
    Ready,
    Missing,
    Error(String),
}

/// Caption text for one capture source. `committed` carries planned complete
/// words; `live` is the in-progress word previewed only on the overlay.
#[derive(Debug, Clone, Default)]
pub struct SourceCaption {
    pub committed: String,
    pub live: String,
}

/// One selectable streaming model in the Settings model dropdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelOption {
    /// Friendly model name shown in the dropdown.
    pub label: String,
    pub dir: PathBuf,
    /// Complete, loadable streaming bundle on disk.
    pub available: bool,
    /// Catalog entry that can be downloaded into `dir`.
    pub downloadable: bool,
    /// Catalog id for the model option.
    pub catalog_id: Option<String>,
    pub description: String,
    /// Total download size for the catalog entry.
    pub download_bytes: u64,
    /// False while the catalog revision is not pinned to an uploaded commit.
    pub download_configured: bool,
    /// A folder exists at `dir` but does not validate as the full bundle.
    pub incomplete: bool,
    pub rnnt: bool,
    /// Decoding head variant (`e2e` with punctuation/capitalization, or `raw`).
    pub head: String,
    /// Language-conditioned Multilingual-v2 bundle.
    pub multilingual: bool,
    /// Encoder step precisions available in this bundle, preferred order.
    pub precisions: Vec<StepPrecision>,
    pub contexts: Vec<u32>,
    /// Language codes from the model YAML (without `auto`).
    pub languages: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct UiState {
    pub phase: Phase,
    pub model: ModelStatus,
    /// Caption text for the input and output sources, indexed by
    /// `AudioSource::index()`.
    pub sources: [SourceCaption; 2],
    pub status: String,
    pub config: Config,
    pub input_devices: Vec<String>,
    pub output_devices: Vec<String>,
    /// Discovered streaming bundles plus every downloadable catalog entry.
    pub models: Vec<ModelOption>,
    /// Per-catalog-entry download state (at most one active at a time).
    pub downloads: Vec<ModelDownload>,
    pub settings_open: bool,
    pub hotkey_capturing: bool,
    pub quit: bool,
}

impl UiState {
    pub fn new(config: Config, input_devices: Vec<String>, output_devices: Vec<String>) -> Self {
        Self {
            phase: Phase::Idle,
            model: ModelStatus::Missing,
            sources: std::array::from_fn(|_| SourceCaption::default()),
            status: String::new(),
            config,
            input_devices,
            output_devices,
            models: Vec::new(),
            downloads: Vec::new(),
            settings_open: false,
            hotkey_capturing: false,
            quit: false,
        }
    }
}

/// State of one catalog model download shown on its Settings card.
#[derive(Debug, Clone, PartialEq)]
pub enum DownloadStatus {
    Downloading {
        downloaded: u64,
        total: u64,
        bytes_per_sec: Option<f64>,
    },
    Verifying {
        total: u64,
    },
    Cancelling,
    Failed(String),
    Cancelled,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelDownload {
    pub id: String,
    pub status: DownloadStatus,
}

impl UiState {
    pub fn download_status(&self, id: &str) -> Option<&DownloadStatus> {
        self.downloads
            .iter()
            .find(|download| download.id == id)
            .map(|download| &download.status)
    }

    pub fn set_download(&mut self, id: &str, status: DownloadStatus) {
        if let Some(existing) = self.downloads.iter_mut().find(|download| download.id == id) {
            existing.status = status;
        } else {
            self.downloads.push(ModelDownload {
                id: id.to_string(),
                status,
            });
        }
    }

    pub fn clear_download(&mut self, id: &str) {
        self.downloads.retain(|download| download.id != id);
    }

    pub fn has_active_download(&self) -> bool {
        self.downloads.iter().any(|download| {
            matches!(
                download.status,
                DownloadStatus::Downloading { .. }
                    | DownloadStatus::Verifying { .. }
                    | DownloadStatus::Cancelling
            )
        })
    }
}

pub type SharedState = Arc<RwLock<UiState>>;

pub fn read_state(state: &SharedState) -> UiState {
    state
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

pub fn update_state(state: &SharedState, update: impl FnOnce(&mut UiState)) {
    let mut guard = state
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    update(&mut guard);
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    ToggleDictation,
    OpenSettings,
    SettingsClosed,
    ApplyConfig(Box<Config>),
    RefreshDevices,
    RefreshModels,
    DownloadModel(String),
    CancelDownload(String),
    UseModel(String),
    SetShowOverlay(bool),
    SuspendHotkey(bool),
    Quit,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    HotkeyPressed,
    HotkeyReleased,
    HotkeyError(String),
    AudioStarted {
        session: SessionId,
    },
    /// One lane of a multi-source session failed, but the session continues.
    AudioWarning {
        session: SessionId,
        message: String,
    },
    AudioError {
        session: SessionId,
        message: String,
    },
    /// The recognizers for a session are ready; capture may start.
    InferenceStarted {
        session: SessionId,
        sources: Vec<AudioSource>,
        errors: Vec<String>,
    },
    InferReady {
        label: String,
    },
    InferError {
        message: String,
        fatal: bool,
    },
    InferUpdate {
        session: SessionId,
        source: AudioSource,
        output: StreamingOutput,
    },
    InferStopped {
        session: SessionId,
        source: AudioSource,
        final_text: String,
    },
    /// One source's recognizer failed; the other source may continue.
    InferLaneError {
        session: SessionId,
        source: AudioSource,
        message: String,
    },
    TypingError(String),
    DownloadProgress {
        id: String,
        downloaded: u64,
        total: u64,
        bytes_per_sec: Option<f64>,
        verifying: bool,
    },
    DownloadFinished {
        id: String,
        outcome: Result<asr_core::download::InstallOutcome, String>,
    },
}

#[derive(Debug, Clone)]
pub enum ControllerMsg {
    Command(UiCommand),
    Event(WorkerEvent),
}
