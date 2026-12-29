//! System tray icon, menu, and icon state.

use std::thread;
#[cfg(windows)]
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender};

use crate::messages::ControllerMsg;
#[cfg(windows)]
use crate::messages::UiCommand;
#[cfg(windows)]
use crate::platform;
#[cfg(windows)]
use cmd_stub::*;

#[cfg(windows)]
mod cmd_stub {
    pub use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem};
    pub use tray_icon::{Icon, TrayIcon, TrayIconBuilder};
}

#[derive(Debug, Clone)]
pub enum TrayCommand {
    Update {
        active: bool,
        show_overlay: bool,
        tooltip: String,
    },
    Shutdown,
}

#[cfg(windows)]
pub fn spawn_tray(
    commands: Receiver<TrayCommand>,
    controller: Sender<ControllerMsg>,
) -> anyhow::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("system-tray".to_string())
        .spawn(move || run(commands, controller))
        .map_err(|error| anyhow::anyhow!("could not spawn tray thread: {error}"))
}

/// Linux/macOS builds have no tray integration yet; drain commands so sends
/// from the controller stay harmless.
#[cfg(not(windows))]
pub fn spawn_tray(
    commands: Receiver<TrayCommand>,
    _controller: Sender<ControllerMsg>,
) -> anyhow::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("system-tray".to_string())
        .spawn(move || {
            while let Ok(command) = commands.recv() {
                if matches!(command, TrayCommand::Shutdown) {
                    break;
                }
            }
        })
        .map_err(|error| anyhow::anyhow!("could not spawn tray thread: {error}"))
}

#[cfg(windows)]
fn run(commands: Receiver<TrayCommand>, controller: Sender<ControllerMsg>) {
    let toggle = MenuItem::with_id("toggle", "Start Dictation", true, None);
    let show_overlay =
        CheckMenuItem::with_id("overlay", "Show subtitles on screen", true, true, None);
    let settings = MenuItem::with_id("settings", "Settings", true, None);
    let separator = PredefinedMenuItem::separator();
    let quit = MenuItem::with_id("quit", "Exit", true, None);

    let menu = match Menu::with_items(&[&toggle, &show_overlay, &settings, &separator, &quit]) {
        Ok(menu) => menu,
        Err(error) => {
            tracing::error!("could not build tray menu: {error}");
            return;
        }
    };

    let Some(idle_icon) = make_icon(false) else {
        tracing::error!("could not build the tray icon image");
        return;
    };
    let tray: TrayIcon = match TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_tooltip("transcribe-srt")
        .with_icon(idle_icon)
        .build()
    {
        Ok(tray) => tray,
        Err(error) => {
            tracing::error!("could not create tray icon: {error}");
            return;
        }
    };

    let mut overlay_checked = true;
    let mut icon_active = Some(false);
    let mut promotion = TrayPromotion::default();
    let events = MenuEvent::receiver();

    loop {
        platform::pump_messages();

        while let Ok(event) = events.try_recv() {
            match event.id().0.as_str() {
                "toggle" => {
                    let _ = controller.send(ControllerMsg::Command(UiCommand::ToggleDictation));
                }
                "overlay" => {
                    overlay_checked = !overlay_checked;
                    show_overlay.set_checked(overlay_checked);
                    let _ = controller.send(ControllerMsg::Command(UiCommand::SetShowOverlay(
                        overlay_checked,
                    )));
                }
                "settings" => {
                    let _ = controller.send(ControllerMsg::Command(UiCommand::OpenSettings));
                }
                "quit" => {
                    let _ = controller.send(ControllerMsg::Command(UiCommand::Quit));
                }
                _ => {}
            }
        }

        loop {
            match commands.try_recv() {
                Ok(TrayCommand::Update {
                    active,
                    show_overlay: checked,
                    tooltip,
                }) => {
                    overlay_checked = checked;
                    toggle.set_text(if active {
                        "Stop Dictation"
                    } else {
                        "Start Dictation"
                    });
                    show_overlay.set_checked(checked);
                    if icon_active != Some(active) {
                        if let Some(icon) = make_icon(active) {
                            let _ = tray.set_icon(Some(icon));
                            icon_active = Some(active);
                        }
                    }
                    let _ = tray.set_tooltip(Some(tooltip));
                    if active {
                        promotion.promote();
                    } else {
                        promotion.restore();
                    }
                }
                Ok(TrayCommand::Shutdown) => {
                    promotion.restore();
                    return;
                }
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    promotion.restore();
                    return;
                }
            }
        }

        thread::sleep(Duration::from_millis(10));
    }
}

/// Windows 11 keeps new tray icons in the hidden overflow. While dictation is
/// active, temporarily promote our icon into the visible taskbar area (the same
/// per-icon `IsPromoted` setting the user controls from taskbar settings) and
/// restore the previous visibility when idle.
#[cfg(windows)]
#[derive(Default)]
struct TrayPromotion {
    key: Option<String>,
    original: Option<Option<u32>>,
    applied: bool,
}

#[cfg(windows)]
impl TrayPromotion {
    fn find_key(&mut self) -> Option<String> {
        if self.key.is_none() {
            self.key = platform::find_tray_icon_key();
        }
        self.key.clone()
    }

    fn promote(&mut self) {
        if self.applied {
            return;
        }
        let Some(key) = self.find_key() else {
            return;
        };
        let current = platform::read_tray_promoted(&key);
        if current == Some(1) {
            // Already visible (for example pinned by the user); do not undo it.
            return;
        }
        if platform::set_tray_promoted(&key, Some(1)) {
            self.original = Some(current);
            self.applied = true;
        }
    }

    fn restore(&mut self) {
        if !self.applied {
            return;
        }
        if let Some(key) = &self.key
            && let Some(original) = self.original
        {
            platform::set_tray_promoted(key, original);
        }
        self.applied = false;
    }
}

/// Build the tray icon: cool caption bubble when idle, warm live indicator
/// while dictation is active.
#[cfg(windows)]
fn make_icon(active: bool) -> Option<Icon> {
    const SIZE: u32 = 32;
    Icon::from_rgba(crate::icon::rgba(active, SIZE), SIZE, SIZE).ok()
}
