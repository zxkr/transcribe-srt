//! eframe application: a hidden settings window and the optional subtitle
//! overlay viewport.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use crossbeam_channel::Sender;
use eframe::egui;

use crate::messages::{ControllerMsg, SharedState, UiCommand, read_state};
use crate::overlay::{self, CaptionBlockState, OverlayWindowState};
use crate::settings::{SettingsAction, SettingsUi};

pub struct DesktopApp {
    state: SharedState,
    controller: Sender<ControllerMsg>,
    settings: SettingsUi,
    settings_visible: bool,
    visibility_initialized: bool,
    root_decorated: bool,
    closing_settings: bool,
    sent_close: bool,
    captions: [CaptionBlockState; 2],
    /// Native overlay window lifecycle (cloaked at creation, uncloaked after
    /// chrome removal and the first painted frame).
    overlay_window: OverlayWindowState,
    /// Set by `overlay::show`: the overlay asked for another pass (live
    /// session, timeout countdown, or queued words), even when idle.
    overlay_needs_paint: bool,
}

impl DesktopApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        state: SharedState,
        controller: Sender<ControllerMsg>,
        wake: Arc<Mutex<Option<egui::Context>>>,
    ) -> Self {
        overlay::install_fonts(&cc.egui_ctx);
        if let Ok(mut slot) = wake.lock() {
            *slot = Some(cc.egui_ctx.clone());
        }
        crate::settings::apply_theme(&cc.egui_ctx);
        let current = read_state(&state);
        let settings_visible = current.settings_open;
        // The root viewport starts transparent, undecorated and hidden, but
        // eframe shows it after its first painted frame. Strip the Windows 11
        // DWM border/shadow while it is still hidden if Settings starts closed,
        // so that brief show cannot flash a classic bordered window; restore
        // the modern DWM frame when Settings is actually open.
        if settings_visible {
            crate::platform::restore_window_chrome("transcribe-srt");
        } else {
            crate::platform::remove_window_chrome("transcribe-srt");
        }
        Self {
            settings: SettingsUi::new(current.config),
            state,
            controller,
            settings_visible,
            visibility_initialized: false,
            root_decorated: settings_visible,
            closing_settings: false,
            sent_close: false,
            captions: std::array::from_fn(|_| CaptionBlockState::default()),
            overlay_window: OverlayWindowState::default(),
            overlay_needs_paint: false,
        }
    }

    fn send(&self, command: UiCommand) {
        let _ = self.controller.send(ControllerMsg::Command(command));
    }

    fn reveal_root(&mut self, ctx: &egui::Context) {
        // Startup strips the root's DWM border/shadow to keep eframe's
        // first-frame show invisible; bring back the modern Windows 11 frame
        // before the Settings window is shown.
        crate::platform::restore_window_chrome("transcribe-srt");
        if !self.root_decorated {
            self.root_decorated = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(true));
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
    }
}

impl eframe::App for DesktopApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        // The overlay viewport is transparent; the settings panel paints its
        // own opaque background.
        [0.0, 0.0, 0.0, 0.0]
    }

    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let state = read_state(&self.state);

        if state.quit {
            if !self.sent_close {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                self.sent_close = true;
            }
            return;
        }

        let close_requested = ctx.input(|input| input.viewport().close_requested());
        if close_requested {
            #[cfg(windows)]
            {
                // Closing the settings window hides it; only tray Exit quits.
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
                self.settings_visible = false;
                self.closing_settings = true;
                self.send(UiCommand::SettingsClosed);
            }
            #[cfg(not(windows))]
            {
                // No tray yet on Linux: closing the window exits the app.
                self.send(UiCommand::Quit);
                return;
            }
        }

        if !state.settings_open {
            self.closing_settings = false;
        }

        let should_show = state.settings_open && !self.closing_settings;
        if !self.visibility_initialized {
            // eframe shows the root window after its first painted frame, even
            // when it was created hidden. Apply our real visibility once.
            self.visibility_initialized = true;
            self.settings_visible = should_show;
            if should_show {
                self.reveal_root(ctx);
            } else {
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
            }
        } else if should_show != self.settings_visible {
            tracing::info!("settings visibility -> {should_show}");
            self.settings_visible = should_show;
            if should_show {
                self.reveal_root(ctx);
            } else {
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
            }
        }

        // A hidden root normally receives no egui pass. The overlay is a child
        // viewport, so ask eframe to run the pass until the overlay window has
        // been uncloaked, while dictation is active, and for as long as the
        // overlay still needs painting (timeout countdown or queued captions).
        if state.config.show_overlay
            && !self.settings_visible
            && (!self.overlay_window.is_shown()
                || state.phase.is_active()
                || self.overlay_needs_paint)
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaintWhileHidden);
        }

        ctx.request_repaint_after(Duration::from_millis(40));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let state = read_state(&self.state);
        if state.quit {
            return;
        }

        self.overlay_needs_paint =
            overlay::show(&ctx, &state, &mut self.captions, &mut self.overlay_window);

        if state.settings_open {
            // The settings view paints its own background, grid, rail and
            // footer across the whole viewport.
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ui, |ui| {
                    let actions = self.settings.show(ui, &state);
                    for action in actions {
                        match action {
                            SettingsAction::Apply(config) => {
                                self.send(UiCommand::ApplyConfig(config));
                            }
                            SettingsAction::DownloadModel(id) => {
                                self.send(UiCommand::DownloadModel(id));
                            }
                            SettingsAction::CancelDownload(id) => {
                                self.send(UiCommand::CancelDownload(id));
                            }
                            SettingsAction::UseModel(id) => {
                                self.send(UiCommand::UseModel(id));
                            }
                            SettingsAction::RefreshDevices => {
                                self.send(UiCommand::RefreshDevices);
                            }
                            SettingsAction::RefreshModels => {
                                self.send(UiCommand::RefreshModels);
                            }
                            SettingsAction::SuspendHotkey(suspend) => {
                                self.send(UiCommand::SuspendHotkey(suspend));
                            }
                            SettingsAction::Hide => {
                                #[cfg(windows)]
                                self.send(UiCommand::SettingsClosed);
                                #[cfg(not(windows))]
                                self.send(UiCommand::Quit);
                            }
                        }
                    }
                });
        }
    }
}
