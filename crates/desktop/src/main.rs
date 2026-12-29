#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod audio;
mod config;
mod controller;
mod hotkey;
mod icon;
mod inference;
mod messages;
mod models;
mod overlay;
mod platform;
mod settings;
mod single_instance;
mod subtitle;
mod tray;
mod typer;

#[cfg(debug_assertions)]
use std::fs::{self, File, OpenOptions};
#[cfg(debug_assertions)]
use std::io::{self, Write};
#[cfg(debug_assertions)]
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

use anyhow::Result;
use crossbeam_channel::{bounded, unbounded};
#[cfg(debug_assertions)]
use tracing_subscriber::EnvFilter;

use crate::audio::AudioCommand;
use crate::config::Config;
use crate::controller::ControllerDeps;
use crate::hotkey::HotkeyCommand;
use crate::inference::InferenceCommand;
use crate::messages::{ControllerMsg, UiCommand, UiState};
use crate::tray::TrayCommand;
use crate::typer::TypeCommand;

/// Log file used instead of a console window: a console would become the
/// foreground window and stop dictation from reaching the user's input field.
#[cfg(debug_assertions)]
fn log_sink() -> LogSink {
    LogSink(open_log_file())
}

#[cfg(debug_assertions)]
fn log_path() -> PathBuf {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .map(|home| home.join(".local").join("state"))
        })
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join("transcribe-srt");
    let _ = fs::create_dir_all(&dir);
    dir.join("desktop.log")
}

#[cfg(debug_assertions)]
fn open_log_file() -> Option<File> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path())
        .ok()
}

#[cfg(debug_assertions)]
fn reset_log_file() {
    let _ = fs::write(log_path(), "");
}

#[cfg(debug_assertions)]
struct LogSink(Option<File>);

#[cfg(debug_assertions)]
impl Write for LogSink {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        match self.0.as_mut() {
            Some(file) => file.write(buffer),
            None => Ok(buffer.len()),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self.0.as_mut() {
            Some(file) => file.flush(),
            None => Ok(()),
        }
    }
}

fn main() {
    let _instance = match single_instance::acquire() {
        Ok(single_instance::Acquire::Acquired(instance)) => instance,
        Ok(single_instance::Acquire::AlreadyRunning) => {
            platform::show_message(
                "transcribe-srt",
                "transcribe-srt is already running. Open it from the tray icon.",
            );
            return;
        }
        Err(error) => {
            platform::show_message(
                "transcribe-srt",
                &format!("Could not start transcribe-srt: {error:#}"),
            );
            return;
        }
    };

    #[cfg(debug_assertions)]
    {
        reset_log_file();
        let _ = tracing_subscriber::fmt()
            .with_env_filter(
                EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| EnvFilter::new("info,ort=warn")),
            )
            .with_target(false)
            .with_ansi(false)
            .with_writer(log_sink)
            .try_init();
    }

    if let Err(error) = run() {
        #[cfg(debug_assertions)]
        tracing::error!("fatal: {error:#}");
        #[cfg(not(debug_assertions))]
        let _ = error;
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let first_run = !config::config_path().is_file();
    let config = Config::load_default();
    let input_devices = audio::input_device_names();
    let output_devices = audio::output_device_names();
    let needs_model = !models::model_complete(&config.model_dir);
    let start_open = first_run || needs_model || cfg!(not(windows));
    let mut initial = UiState::new(config.clone(), input_devices, output_devices);
    initial.models = models::scan();
    initial.settings_open = start_open;
    let state = Arc::new(RwLock::new(initial));
    let wake: Arc<Mutex<Option<eframe::egui::Context>>> = Arc::new(Mutex::new(None));

    let (controller_tx, controller_rx) = unbounded::<ControllerMsg>();
    let (audio_tx, audio_rx) = unbounded::<AudioCommand>();
    let (inference_tx, inference_rx) = bounded::<InferenceCommand>(64);
    let (typing_tx, typing_rx) = unbounded::<TypeCommand>();
    let (hotkey_tx, hotkey_rx) = unbounded::<HotkeyCommand>();
    let (tray_tx, tray_rx) = unbounded::<TrayCommand>();

    let audio_handle = audio::spawn_audio(audio_rx, inference_tx.clone(), controller_tx.clone())?;
    let inference_handle = inference::spawn_inference(inference_rx, controller_tx.clone())?;
    let typing_handle = typer::spawn_typer(typing_rx, controller_tx.clone())?;
    let hotkey_handle = hotkey::spawn_hotkey(hotkey_rx, controller_tx.clone())?;
    let tray_handle = tray::spawn_tray(tray_rx, controller_tx.clone())?;

    let controller_handle = controller::spawn_controller(
        ControllerDeps {
            state: Arc::clone(&state),
            wake: Arc::clone(&wake),
            audio: audio_tx.clone(),
            inference: inference_tx.clone(),
            typing: typing_tx.clone(),
            hotkey: hotkey_tx.clone(),
            tray: tray_tx.clone(),
            controller: controller_tx.clone(),
        },
        controller_rx,
    )?;

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("transcribe-srt")
            .with_icon(Arc::new(eframe::egui::IconData {
                rgba: icon::rgba(false, 64),
                width: 64,
                height: 64,
            }))
            .with_inner_size([880.0, 760.0])
            .with_min_inner_size([720.0, 580.0])
            // Eframe briefly shows the root window while painting its first
            // frame even when it should start hidden. An undecorated,
            // transparent, shadowless window makes that frame invisible; the
            // window gets its decorations back when Settings is opened.
            .with_transparent(true)
            .with_decorations(start_open)
            .with_has_shadow(false)
            .with_visible(start_open),
        ..Default::default()
    };

    let app_state = Arc::clone(&state);
    let app_controller = controller_tx.clone();
    let app_wake = Arc::clone(&wake);
    let result = eframe::run_native(
        "transcribe-srt",
        options,
        Box::new(move |cc| {
            Ok(Box::new(app::DesktopApp::new(
                cc,
                app_state,
                app_controller,
                app_wake,
            )))
        }),
    );

    let _ = controller_tx.send(ControllerMsg::Command(UiCommand::Quit));
    let _ = controller_handle.join();
    let _ = audio_handle.join();
    let _ = inference_handle.join();
    let _ = typing_handle.join();
    let _ = hotkey_handle.join();
    let _ = tray_handle.join();

    result.map_err(|error| anyhow::anyhow!("eframe exited with an error: {error}"))?;
    Ok(())
}
