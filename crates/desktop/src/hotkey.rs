//! Global hotkey thread. On Windows the manager's hidden window needs a
//! message pump on the creating thread, which this loop provides.

use std::thread;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender};
use global_hotkey::hotkey::HotKey;
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};

use crate::config::parse_hotkey;
use crate::messages::{ControllerMsg, WorkerEvent};
use crate::platform;

#[derive(Debug, Clone)]
pub enum HotkeyCommand {
    /// Register a binding, or unregister the current one with `None`.
    Set(Option<String>),
    Shutdown,
}

pub fn spawn_hotkey(
    commands: Receiver<HotkeyCommand>,
    controller: Sender<ControllerMsg>,
) -> anyhow::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("global-hotkey".to_string())
        .spawn(move || run(commands, controller))
        .map_err(|error| anyhow::anyhow!("could not spawn hotkey thread: {error}"))
}

fn run(commands: Receiver<HotkeyCommand>, controller: Sender<ControllerMsg>) {
    let manager = match GlobalHotKeyManager::new() {
        Ok(manager) => manager,
        Err(error) => {
            let _ = controller.send(ControllerMsg::Event(WorkerEvent::HotkeyError(format!(
                "global hotkeys are unavailable: {error}"
            ))));
            return;
        }
    };
    let mut current: Option<HotKey> = None;
    let events = GlobalHotKeyEvent::receiver();

    loop {
        platform::pump_messages();

        while let Ok(event) = events.try_recv() {
            if current.is_some_and(|hotkey| hotkey.id() == event.id()) {
                let message = match event.state() {
                    HotKeyState::Pressed => WorkerEvent::HotkeyPressed,
                    HotKeyState::Released => WorkerEvent::HotkeyReleased,
                };
                let _ = controller.send(ControllerMsg::Event(message));
            }
        }

        loop {
            match commands.try_recv() {
                Ok(HotkeyCommand::Set(binding)) => {
                    if let Some(hotkey) = current.take() {
                        let _ = manager.unregister(hotkey);
                    }
                    let Some(binding) = binding else {
                        continue;
                    };
                    match parse_hotkey(&binding) {
                        Ok(hotkey) => match manager.register(hotkey) {
                            Ok(()) => current = Some(hotkey),
                            Err(error) => {
                                let _ = controller.send(ControllerMsg::Event(
                                    WorkerEvent::HotkeyError(format!(
                                        "could not register {binding}: {error}"
                                    )),
                                ));
                            }
                        },
                        Err(error) => {
                            let _ = controller
                                .send(ControllerMsg::Event(WorkerEvent::HotkeyError(error)));
                        }
                    }
                }
                Ok(HotkeyCommand::Shutdown) => {
                    if let Some(hotkey) = current.take() {
                        let _ = manager.unregister(hotkey);
                    }
                    return;
                }
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => return,
            }
        }

        thread::sleep(Duration::from_millis(8));
    }
}
