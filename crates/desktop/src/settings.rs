//! Settings window: a compact control-deck layout with a navigation rail,
//! one focused section at a time, and a persistent apply bar.

use eframe::egui::{
    self, Align, Align2, Color32, CursorIcon, FontFamily, FontId, Layout, Margin, Rect, RichText,
    Sense, Stroke, StrokeKind, Ui, UiBuilder, pos2, vec2,
};

use crate::config::{
    ActivationMode, AudioSource, Config, MAX_OVERLAY_TIMEOUT_SECS, OverlayMode, TypingMode,
};
use crate::messages::{DownloadStatus, ModelOption, ModelStatus, Phase, UiState};
use crate::overlay::{background_color, bold_font_family};
use crate::subtitle::{
    DEFAULT_INPUT_TEXT_COLOR, DEFAULT_OUTPUT_TEXT_COLOR, format_hex_color, parse_hex_color,
};
use asr_core::streaming::manifest::StepPrecision;

const BG: Color32 = Color32::from_rgb(7, 10, 15);
const SIDEBAR_BG: Color32 = Color32::from_rgb(8, 12, 18);
const SURFACE: Color32 = Color32::from_rgb(12, 17, 25);
const SURFACE_ALT: Color32 = Color32::from_rgb(15, 22, 32);
const SURFACE_HOVER: Color32 = Color32::from_rgb(19, 29, 41);
const FIELD_BG: Color32 = Color32::from_rgb(8, 13, 20);
const BORDER: Color32 = Color32::from_rgb(24, 37, 51);
const BORDER_SOFT: Color32 = Color32::from_rgb(18, 28, 40);
const BORDER_HOT: Color32 = Color32::from_rgb(44, 92, 116);
const ACCENT: Color32 = Color32::from_rgb(45, 226, 255);
const ACCENT_BRIGHT: Color32 = Color32::from_rgb(138, 241, 255);
const ACCENT_DIM: Color32 = Color32::from_rgb(16, 66, 84);
const OK: Color32 = Color32::from_rgb(61, 255, 168);
const WARN: Color32 = Color32::from_rgb(255, 184, 77);
const DANGER: Color32 = Color32::from_rgb(255, 92, 122);
const TEXT: Color32 = Color32::from_rgb(214, 227, 238);
const TEXT_BRIGHT: Color32 = Color32::from_rgb(238, 247, 253);
const MUTED: Color32 = Color32::from_rgb(113, 134, 155);
const FAINT: Color32 = Color32::from_rgb(66, 86, 106);

const HEADER_H: f32 = 104.0;
const FOOTER_H: f32 = 62.0;
const CONTENT_PAD_X: f32 = 30.0;
const ROW_LABEL_W: f32 = 132.0;
const ROW_H: f32 = 32.0;

/// Applies the dark control-deck look to egui's built-in widgets. Custom
/// widgets in this module paint themselves with the same palette.
pub fn apply_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG;
    visuals.window_fill = SURFACE;
    visuals.window_stroke = Stroke::new(1.0, BORDER);
    visuals.window_corner_radius = egui::CornerRadius::same(8);
    visuals.menu_corner_radius = egui::CornerRadius::same(6);
    visuals.extreme_bg_color = FIELD_BG;
    visuals.text_edit_bg_color = Some(FIELD_BG);
    visuals.faint_bg_color = SURFACE_ALT;
    visuals.hyperlink_color = ACCENT;
    visuals.warn_fg_color = WARN;
    visuals.error_fg_color = DANGER;
    visuals.slider_trailing_fill = true;
    visuals.selection.bg_fill = alpha(ACCENT, 90);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_BRIGHT);

    let radius = egui::CornerRadius::same(6);
    visuals.widgets.noninteractive = egui::style::WidgetVisuals {
        bg_fill: SURFACE,
        weak_bg_fill: SURFACE,
        bg_stroke: Stroke::new(1.0, BORDER),
        fg_stroke: Stroke::new(1.0, TEXT),
        corner_radius: radius,
        expansion: 0.0,
    };
    visuals.widgets.inactive = egui::style::WidgetVisuals {
        bg_fill: Color32::from_rgb(17, 28, 40),
        weak_bg_fill: FIELD_BG,
        bg_stroke: Stroke::new(1.0, BORDER),
        fg_stroke: Stroke::new(1.0, ACCENT),
        corner_radius: radius,
        expansion: 0.0,
    };
    visuals.widgets.hovered = egui::style::WidgetVisuals {
        bg_fill: Color32::from_rgb(22, 36, 50),
        weak_bg_fill: SURFACE_HOVER,
        bg_stroke: Stroke::new(1.0, BORDER_HOT),
        fg_stroke: Stroke::new(1.5, ACCENT_BRIGHT),
        corner_radius: radius,
        expansion: 1.0,
    };
    visuals.widgets.active = egui::style::WidgetVisuals {
        bg_fill: ACCENT_DIM,
        weak_bg_fill: ACCENT_DIM,
        bg_stroke: Stroke::new(1.0, ACCENT),
        fg_stroke: Stroke::new(1.0, ACCENT_BRIGHT),
        corner_radius: radius,
        expansion: 0.0,
    };
    visuals.widgets.open = visuals.widgets.active;
    ctx.set_visuals(visuals);

    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = vec2(8.0, 8.0);
        style.spacing.button_padding = vec2(12.0, 6.0);
        style.spacing.interact_size = vec2(36.0, 28.0);
        style.spacing.scroll.bar_width = 6.0;
        style.spacing.scroll.floating = false;
        style.spacing.scroll.content_margin = Margin::ZERO;
        style
            .text_styles
            .insert(egui::TextStyle::Body, FontId::proportional(13.0));
        style
            .text_styles
            .insert(egui::TextStyle::Button, FontId::proportional(13.0));
        style.text_styles.insert(
            egui::TextStyle::Small,
            FontId::new(11.0, FontFamily::Monospace),
        );
        style.text_styles.insert(
            egui::TextStyle::Monospace,
            FontId::new(12.0, FontFamily::Monospace),
        );
        style.text_styles.insert(
            egui::TextStyle::Heading,
            FontId::new(24.0, bold_font_family()),
        );
    });
}

#[derive(Debug, Clone)]
pub enum SettingsAction {
    Apply(Box<Config>),
    DownloadModel(String),
    CancelDownload(String),
    UseModel(String),
    RefreshDevices,
    RefreshModels,
    SuspendHotkey(bool),
    Hide,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    Model,
    Activation,
    Output,
    Overlay,
    Audio,
}

impl Section {
    const ALL: [Section; 5] = [
        Section::Model,
        Section::Activation,
        Section::Output,
        Section::Overlay,
        Section::Audio,
    ];

    fn index(self) -> &'static str {
        match self {
            Self::Model => "01",
            Self::Activation => "02",
            Self::Output => "03",
            Self::Overlay => "04",
            Self::Audio => "05",
        }
    }

    fn nav_label(self) -> &'static str {
        match self {
            Self::Model => "MODEL",
            Self::Activation => "ACTIVATION",
            Self::Output => "OUTPUT",
            Self::Overlay => "OVERLAY",
            Self::Audio => "AUDIO",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Activation => "Activation",
            Self::Output => "Output",
            Self::Overlay => "Overlay",
            Self::Audio => "Audio",
        }
    }

    fn subtitle(self) -> &'static str {
        match self {
            Self::Model => "Streaming runtime, language and local weights.",
            Self::Activation => "How dictation starts and stops.",
            Self::Output => "Subtitles and automatic typing.",
            Self::Overlay => "Appearance, placement and time on screen.",
            Self::Audio => "Input and output capture devices.",
        }
    }

    fn scroll_id(self) -> &'static str {
        match self {
            Self::Model => "settings-model",
            Self::Activation => "settings-activation",
            Self::Output => "settings-output",
            Self::Overlay => "settings-overlay",
            Self::Audio => "settings-audio",
        }
    }
}

pub struct SettingsUi {
    pub draft: Config,
    last_state: Config,
    dirty: bool,
    recording_hotkey: bool,
    section: Section,
}

impl SettingsUi {
    pub fn new(config: Config) -> Self {
        Self {
            draft: config.clone(),
            last_state: config,
            dirty: false,
            recording_hotkey: false,
            section: Section::Model,
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, state: &UiState) -> Vec<SettingsAction> {
        let mut actions = Vec::new();

        // Pick up changes made from the tray unless the user is editing.
        if !self.dirty && state.config != self.last_state {
            self.draft = state.config.clone();
            self.last_state = state.config.clone();
        }

        if self.recording_hotkey && !state.hotkey_capturing {
            self.recording_hotkey = false;
        }

        if self.recording_hotkey {
            if let Some(captured) = capture_hotkey(ui) {
                match captured {
                    Captured::Binding(binding) => {
                        self.draft.hotkey = binding;
                        self.dirty = true;
                    }
                    Captured::Cancel => {}
                }
                self.recording_hotkey = false;
                actions.push(SettingsAction::SuspendHotkey(false));
            }
        }

        let full = ui.max_rect();
        paint_backdrop(ui, full);

        let sidebar_w = (full.width() * 0.235).clamp(196.0, 216.0);
        let sidebar_rect =
            Rect::from_min_max(full.min, pos2(full.left() + sidebar_w, full.bottom()));
        let main_rect = Rect::from_min_max(pos2(full.left() + sidebar_w, full.top()), full.max);

        let mut next_section = None;
        ui.scope_builder(
            UiBuilder::new()
                .id_salt("settings-sidebar")
                .max_rect(sidebar_rect)
                .layout(Layout::top_down(Align::Min)),
            |ui| {
                self.sidebar(ui, sidebar_rect, state, &mut next_section);
            },
        );
        ui.scope_builder(
            UiBuilder::new()
                .id_salt("settings-main")
                .max_rect(main_rect)
                .layout(Layout::top_down(Align::Min)),
            |ui| {
                self.main_column(ui, main_rect, state, &mut actions);
            },
        );

        if let Some(section) = next_section {
            if section != self.section {
                if self.recording_hotkey {
                    self.recording_hotkey = false;
                    actions.push(SettingsAction::SuspendHotkey(false));
                }
                self.section = section;
            }
        }

        actions
    }

    fn sidebar(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        state: &UiState,
        next_section: &mut Option<Section>,
    ) {
        ui.set_min_size(rect.size());
        ui.painter().rect_filled(rect, 0.0, alpha(SIDEBAR_BG, 244));
        ui.painter()
            .vline(rect.right() - 0.5, rect.y_range(), Stroke::new(1.0, BORDER));

        // Brand block.
        ui.add_space(22.0);
        let (_, brand_rect) = ui.allocate_space(vec2(ui.available_width(), 52.0));
        paint_brand(ui, brand_rect);
        ui.add_space(18.0);

        // Navigation caption.
        let (_, caption_rect) = ui.allocate_space(vec2(ui.available_width(), 20.0));
        ui.painter().text(
            pos2(caption_rect.left() + 18.0, caption_rect.top() + 4.0),
            Align2::LEFT_TOP,
            "NAV // CONTROL",
            mono(8.5),
            FAINT,
        );
        ui.add_space(4.0);

        for section in Section::ALL {
            let active = self.section == section;
            let (item_rect, response) =
                ui.allocate_exact_size(vec2(ui.available_width(), 36.0), Sense::click());
            let inner = Rect::from_min_max(
                pos2(item_rect.left() + 9.0, item_rect.top() + 2.0),
                pos2(item_rect.right() - 9.0, item_rect.bottom() - 2.0),
            );
            let hovered = response.hovered();
            let painter = ui.painter();
            if active {
                painter.rect_filled(inner, 6.0, alpha(ACCENT, 20));
                painter.rect_filled(
                    Rect::from_min_size(inner.left_top(), vec2(2.0, inner.height())),
                    1.0,
                    ACCENT,
                );
            } else if hovered {
                painter.rect_filled(inner, 6.0, alpha(SURFACE_HOVER, 150));
            }
            let number_color = if active {
                ACCENT
            } else if hovered {
                MUTED
            } else {
                FAINT
            };
            let label_color = if active {
                TEXT_BRIGHT
            } else if hovered {
                TEXT
            } else {
                MUTED
            };
            painter.text(
                pos2(inner.left() + 12.0, inner.center().y),
                Align2::LEFT_CENTER,
                section.index(),
                mono(9.5),
                number_color,
            );
            painter.text(
                pos2(inner.left() + 36.0, inner.center().y),
                Align2::LEFT_CENTER,
                section.nav_label(),
                mono(10.5),
                label_color,
            );
            if active {
                painter.circle_filled(pos2(inner.right() - 11.0, inner.center().y), 2.5, ACCENT);
            }
            if hovered {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if response.clicked() {
                *next_section = Some(section);
            }
            ui.add_space(2.0);
        }

        // Status block pinned to the bottom of the rail.
        let block_h = 162.0;
        let gap = (ui.available_height() - block_h - 12.0).max(8.0);
        ui.add_space(gap);
        self.paint_status_block(ui, block_h, state);
    }

    fn paint_status_block(&self, ui: &mut Ui, height: f32, state: &UiState) {
        let (_, rect) = ui.allocate_space(vec2(ui.available_width(), height));
        let painter = ui.painter().with_clip_rect(rect);
        let left = rect.left() + 18.0;
        let right = rect.right() - 18.0;
        let top = rect.top();
        painter.hline(left..=right, top, Stroke::new(1.0, BORDER));
        painter.text(
            pos2(left, top + 15.0),
            Align2::LEFT_TOP,
            "SYSTEM // STATUS",
            mono(8.5),
            FAINT,
        );

        let time = ui.input(|input| input.time);
        let pulse_now = pulse(time);
        let (phase_label, phase_color, phase_pulses) = match state.phase {
            Phase::Idle => ("STANDBY", MUTED, false),
            Phase::Starting => ("LINKING", WARN, true),
            Phase::Listening => ("LIVE", ACCENT, true),
            Phase::Stopping => ("FLUSHING", WARN, true),
        };
        let phase_y = top + 42.0;
        let phase_dot_alpha = if phase_pulses {
            (120.0 + 135.0 * pulse_now) as u8
        } else {
            170
        };
        painter.circle_filled(
            pos2(left + 4.0, phase_y),
            3.5,
            alpha(phase_color, phase_dot_alpha),
        );
        painter.text(
            pos2(left + 16.0, phase_y),
            Align2::LEFT_CENTER,
            phase_label,
            mono(10.5),
            phase_color,
        );

        let (model_label, model_color) = match state.model {
            ModelStatus::Loading => ("MODEL LOADING", WARN),
            ModelStatus::Ready => ("MODEL READY", OK),
            ModelStatus::Missing => ("NO MODEL", WARN),
            ModelStatus::Error(_) => ("MODEL FAULT", DANGER),
        };
        let model_y = top + 62.0;
        painter.circle_filled(pos2(left + 4.0, model_y), 2.5, model_color);
        painter.text(
            pos2(left + 16.0, model_y),
            Align2::LEFT_CENTER,
            model_label,
            mono(9.5),
            model_color,
        );

        painter.text(
            pos2(left, top + 88.0),
            Align2::LEFT_TOP,
            "HOTKEY",
            mono(8.5),
            FAINT,
        );
        let (key_label, key_color) = if self.recording_hotkey {
            ("CAPTURING...", WARN)
        } else {
            (state.config.hotkey.as_str(), ACCENT_BRIGHT)
        };
        let key_font = mono(10.5);
        let key_text_w = painter
            .layout_no_wrap(key_label.to_owned(), key_font.clone(), key_color)
            .size()
            .x;
        let key_rect = Rect::from_min_size(
            pos2(left, top + 102.0),
            vec2((key_text_w + 22.0).min(right - left), 26.0),
        );
        painter.rect_filled(key_rect, 5.0, FIELD_BG);
        painter.rect_stroke(
            key_rect,
            5.0,
            Stroke::new(1.0, alpha(key_color, 80)),
            StrokeKind::Inside,
        );
        painter.text(
            // Consolas sits slightly high inside egui's line box; nudge the
            // label down so it is optically centred in the pill.
            pos2(key_rect.center().x, key_rect.center().y + 1.0),
            Align2::CENTER_CENTER,
            key_label,
            key_font,
            key_color,
        );

        painter.text(
            pos2(left, rect.bottom() - 14.0),
            Align2::LEFT_CENTER,
            "TR-SRT // DESKTOP 0.1",
            mono(8.0),
            alpha(FAINT, 170),
        );
    }

    fn main_column(
        &mut self,
        ui: &mut Ui,
        main_rect: Rect,
        state: &UiState,
        actions: &mut Vec<SettingsAction>,
    ) {
        self.paint_header(ui, main_rect, state);

        let footer_rect = Rect::from_min_max(
            pos2(main_rect.left(), main_rect.bottom() - FOOTER_H),
            main_rect.max,
        );
        let content_rect = Rect::from_min_max(
            pos2(main_rect.left() + CONTENT_PAD_X, main_rect.top() + HEADER_H),
            pos2(main_rect.right() - CONTENT_PAD_X, footer_rect.top()),
        );

        ui.scope_builder(
            UiBuilder::new()
                .id_salt(("settings-content", self.section.scroll_id()))
                .max_rect(content_rect)
                .layout(Layout::top_down(Align::Min)),
            |ui| {
                ui.set_min_size(content_rect.size());
                egui::ScrollArea::vertical()
                    .id_salt(self.section.scroll_id())
                    .auto_shrink([false, false])
                    .scroll_bar_visibility(
                        egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                    )
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.add_space(2.0);
                        match self.section {
                            Section::Model => self.show_model(ui, state, actions),
                            Section::Activation => self.show_activation(ui, actions),
                            Section::Output => self.show_output(ui),
                            Section::Overlay => self.show_overlay(ui),
                            Section::Audio => self.show_audio(ui, state, actions),
                        }
                        ui.add_space(14.0);
                    });
            },
        );

        self.paint_footer(ui, main_rect, footer_rect, state, actions);
    }

    fn paint_header(&self, ui: &Ui, main_rect: Rect, state: &UiState) {
        let painter = ui.painter().with_clip_rect(main_rect);
        let left = main_rect.left() + CONTENT_PAD_X;
        let top = main_rect.top() + 22.0;

        painter.text(
            pos2(left, top),
            Align2::LEFT_TOP,
            format!("{} // {}", self.section.index(), self.section.nav_label()),
            mono(10.0),
            ACCENT,
        );
        painter.text(
            pos2(left, top + 18.0),
            Align2::LEFT_TOP,
            self.section.title(),
            bold(26.0),
            TEXT_BRIGHT,
        );
        painter.text(
            pos2(left - 1.0, top + 56.0),
            Align2::LEFT_TOP,
            self.section.subtitle(),
            body(12.5),
            MUTED,
        );

        let (label, color, animates) = match state.phase {
            Phase::Starting => ("LINKING", WARN, true),
            Phase::Listening => ("LIVE", ACCENT, true),
            Phase::Stopping => ("FLUSHING", WARN, true),
            Phase::Idle => match state.model {
                ModelStatus::Ready => ("READY", OK, false),
                ModelStatus::Loading => ("LOADING", WARN, true),
                ModelStatus::Missing => ("OFFLINE", WARN, false),
                ModelStatus::Error(_) => ("FAULT", DANGER, false),
            },
        };
        let font = mono(10.0);
        let text_w = painter
            .layout_no_wrap(label.to_owned(), font.clone(), color)
            .size()
            .x;
        let pill_w = text_w + 36.0;
        let pill = Rect::from_min_size(
            pos2(main_rect.right() - CONTENT_PAD_X - pill_w, top - 2.0),
            vec2(pill_w, 26.0),
        );
        let pulse_now = if animates {
            pulse(ui.input(|input| input.time))
        } else {
            1.0
        };
        painter.rect_filled(pill, 13.0, alpha(color, 18));
        painter.rect_stroke(
            pill,
            13.0,
            Stroke::new(1.0, alpha(color, 85)),
            StrokeKind::Inside,
        );
        painter.circle_filled(
            pos2(pill.left() + 13.0, pill.center().y),
            3.0,
            alpha(color, (120.0 + 135.0 * pulse_now) as u8),
        );
        painter.text(
            pos2(pill.left() + 22.0, pill.center().y),
            Align2::LEFT_CENTER,
            label,
            font,
            color,
        );
    }

    fn paint_footer(
        &mut self,
        ui: &mut Ui,
        main_rect: Rect,
        footer_rect: Rect,
        state: &UiState,
        actions: &mut Vec<SettingsAction>,
    ) {
        ui.painter()
            .rect_filled(footer_rect, 0.0, Color32::from_rgb(8, 12, 18));
        ui.painter().hline(
            footer_rect.x_range(),
            footer_rect.top() + 0.5,
            Stroke::new(1.0, BORDER),
        );

        let center_y = footer_rect.center().y;
        let button_h = 34.0;
        let right = main_rect.right() - CONTENT_PAD_X;
        let apply_w = button_size(ui, "APPLY CHANGES", 146.0, button_h).x;
        let apply_rect = Rect::from_min_size(
            pos2(right - apply_w, center_y - button_h / 2.0),
            vec2(apply_w, button_h),
        );
        let hide_w = button_size(ui, "HIDE", 78.0, button_h).x;
        let hide_rect = Rect::from_min_size(
            pos2(apply_rect.left() - 10.0 - hide_w, center_y - button_h / 2.0),
            vec2(hide_w, button_h),
        );

        let apply = button_at(
            ui,
            apply_rect,
            "apply",
            "APPLY CHANGES",
            ButtonKind::Primary,
            self.dirty,
        );
        let hide = button_at(ui, hide_rect, "hide", "HIDE", ButtonKind::Outline, true);

        let left = main_rect.left() + CONTENT_PAD_X;
        let text_left = left + 16.0;
        let text_right = hide_rect.left() - 18.0;
        let max_text_w = (text_right - text_left).max(40.0);
        let painter = ui.painter().with_clip_rect(footer_rect);
        if self.dirty {
            let color = WARN;
            let pulse_now = pulse(ui.input(|input| input.time));
            painter.circle_filled(
                pos2(left + 4.0, center_y),
                3.5,
                alpha(color, (130.0 + 125.0 * pulse_now) as u8),
            );
            painter.text(
                pos2(text_left, center_y),
                Align2::LEFT_CENTER,
                "UNSAVED CHANGES",
                mono(10.0),
                color,
            );
        } else if !state.status.is_empty() {
            let status_font = body(12.0);
            let color = status_color(&state.status);
            painter.circle_filled(pos2(left + 4.0, center_y), 3.0, color);
            let fitted = fit_text(&painter, &state.status, &status_font, max_text_w);
            painter.text(
                pos2(text_left, center_y),
                Align2::LEFT_CENTER,
                fitted,
                status_font,
                MUTED,
            );
            let hover_rect = Rect::from_min_max(
                pos2(left, footer_rect.top() + 14.0),
                pos2(text_right, footer_rect.bottom() - 14.0),
            );
            ui.interact(
                hover_rect,
                ui.scope_id().with("footer-status"),
                Sense::hover(),
            )
            .on_hover_text(&state.status);
        } else {
            painter.circle_filled(pos2(left + 4.0, center_y), 3.0, alpha(OK, 170));
            painter.text(
                pos2(text_left, center_y),
                Align2::LEFT_CENTER,
                "SYNCED",
                mono(10.0),
                FAINT,
            );
        }

        if apply.clicked() {
            if self.recording_hotkey {
                self.recording_hotkey = false;
                actions.push(SettingsAction::SuspendHotkey(false));
            }
            let config = self.draft.clone().sanitized();
            self.draft = config.clone();
            self.last_state = config.clone();
            self.dirty = false;
            actions.push(SettingsAction::Apply(Box::new(config)));
        }
        if hide.clicked() {
            if self.recording_hotkey {
                self.recording_hotkey = false;
                actions.push(SettingsAction::SuspendHotkey(false));
            }
            actions.push(SettingsAction::Hide);
        }
    }

    fn show_model(&mut self, ui: &mut Ui, state: &UiState, actions: &mut Vec<SettingsAction>) {
        match &state.model {
            ModelStatus::Missing => banner(
                ui,
                WARN,
                "MODEL REQUIRED",
                "No ready streaming model is selected. Pick an installed bundle in the dropdown or download a model below.",
            ),
            ModelStatus::Error(error) => banner(
                ui,
                DANGER,
                "MODEL FAULT",
                &format!("The streaming runtime could not load the model: {error}"),
            ),
            ModelStatus::Loading => banner(
                ui,
                ACCENT,
                "LOADING MODEL",
                "Warming up the streaming runtime. Queued dictation starts automatically when loading finishes.",
            ),
            ModelStatus::Ready => {}
        }
        if !matches!(state.model, ModelStatus::Ready) {
            ui.add_space(12.0);
        }

        group_label(ui, "// RUNTIME");
        card(ui, |ui| {
            let (label, color, pulses) = match state.model {
                ModelStatus::Ready => ("READY", OK, false),
                ModelStatus::Loading => ("LOADING", WARN, true),
                ModelStatus::Missing => ("MISSING", WARN, false),
                ModelStatus::Error(_) => ("ERROR", DANGER, false),
            };
            let pulse_now = if pulses {
                pulse(ui.input(|input| input.time))
            } else {
                1.0
            };
            row(ui, "Status", |ui| {
                status_badge(ui, label, color, pulse_now);
            });
            row_end(ui);

            divider(ui);

            ui.add_space(11.0);
            field_caption(ui, "MODEL");
            ui.add_space(6.0);
            let installed: Vec<crate::messages::ModelOption> = state
                .models
                .iter()
                .filter(|option| option.available)
                .cloned()
                .collect();
            let selected = installed
                .iter()
                .find(|option| option.dir == self.draft.model_dir)
                .cloned();
            let option_text = |option: &crate::messages::ModelOption| -> String {
                format!(
                    "{} · {} · {}",
                    option.label,
                    option.head.to_ascii_uppercase(),
                    precision_summary(option)
                )
            };
            let selected_text = match &selected {
                Some(option) => option_text(option),
                None => {
                    if let Some(catalog) = state.models.iter().find(|option| {
                        option.dir == self.draft.model_dir && option.catalog_id.is_some()
                    }) {
                        format!("{} (not downloaded)", catalog.label)
                    } else if self.draft.model_dir.as_os_str().is_empty() {
                        "No model installed".to_string()
                    } else {
                        format!("Custom: {}", self.draft.model_dir.display())
                    }
                }
            };
            let width = ui.available_width();
            let mut chosen = self.draft.model_dir.clone();
            egui::ComboBox::from_id_salt("model-select")
                .selected_text(
                    RichText::new(selected_text)
                        .font(body(12.5))
                        .color(TEXT_BRIGHT),
                )
                .width(width)
                .truncate()
                .show_ui(ui, |ui| {
                    if installed.is_empty() {
                        ui.label(
                            RichText::new("No model installed yet — download one below")
                                .font(body(12.0))
                                .color(MUTED),
                        );
                    }
                    for option in &installed {
                        ui.selectable_value(
                            &mut chosen,
                            option.dir.clone(),
                            RichText::new(option_text(option)).font(body(12.5)),
                        )
                        .on_hover_text(option.dir.display().to_string());
                    }
                });
            if chosen != self.draft.model_dir {
                self.draft.model_dir = chosen;
                self.normalize_model_choice(state);
                self.dirty = true;
            }
            ui.add_space(6.0);
            match &selected {
                Some(option) => {
                    let mut parts = vec![
                        "STREAMING".to_string(),
                        if option.rnnt { "RNN-T" } else { "CTC" }.to_string(),
                        format!("{} HEAD", option.head.to_ascii_uppercase()),
                        format!("{} QUANTIZATION", precision_summary(option)),
                    ];
                    if option.multilingual {
                        parts.push(format!("{} LANGUAGES", option.languages.len()));
                    }
                    if !option.contexts.is_empty() {
                        parts.push(format!(
                            "{} MS",
                            option
                                .contexts
                                .iter()
                                .map(u32::to_string)
                                .collect::<Vec<_>>()
                                .join(" / ")
                        ));
                    }
                    if !option.available {
                        parts.push(if option.downloadable {
                            "NOT DOWNLOADED".to_string()
                        } else {
                            "INCOMPLETE".to_string()
                        });
                    }
                    let detail = parts.join(" · ");
                    wrapped_text(
                        ui,
                        0.0,
                        &detail,
                        mono(9.5),
                        if option.available { MUTED } else { WARN },
                    );
                    ui.add_space(3.0);
                    wrapped_text(
                        ui,
                        0.0,
                        &option.dir.display().to_string(),
                        mono(10.0),
                        FAINT,
                    );
                }
                None => {
                    wrapped_text(
                        ui,
                        0.0,
                        "No installed model is selected. Download one below and choose it in the dropdown.",
                        body(11.5),
                        MUTED,
                    );
                    ui.add_space(3.0);
                    wrapped_text(
                        ui,
                        0.0,
                        &self.draft.model_dir.display().to_string(),
                        mono(10.0),
                        FAINT,
                    );
                }
            }
            ui.add_space(11.0);

            divider(ui);

            ui.add_space(11.0);
            field_caption(ui, "QUANTIZATION");
            ui.add_space(6.0);
            if let Some(option) = &selected {
                let current = StepPrecision::parse(&self.draft.model_quantization)
                    .unwrap_or(StepPrecision::Int8);
                let mut choices: Vec<(StepPrecision, &'static str)> = option
                    .precisions
                    .iter()
                    .map(|&precision| (precision, precision_label(precision)))
                    .collect();
                if !choices.iter().any(|(precision, _)| *precision == current) {
                    choices.push((current, precision_label(current)));
                }
                if choices.len() > 1 {
                    let mut chosen_precision = current;
                    if segmented(ui, "model-quantization", &choices, &mut chosen_precision) {
                        self.draft.model_quantization = chosen_precision.as_str().to_string();
                        self.dirty = true;
                    }
                } else {
                    status_badge(ui, precision_label(current), ACCENT, 1.0);
                }
                ui.add_space(5.0);
                let hint = match current {
                    StepPrecision::Int8 => "INT8 dynamic quantization (default): compact and fast.",
                    StepPrecision::Int4 => {
                        "INT4 MatMulNBits (experimental): smaller weights, requires an AVX2 CPU; check accuracy and speed before switching."
                    }
                    StepPrecision::Fp32 => "FP32 step: full precision, larger and slower.",
                };
                wrapped_text(ui, 0.0, hint, body(11.5), MUTED);
            } else {
                wrapped_text(
                    ui,
                    0.0,
                    "Quantization is read from the selected streaming bundle.",
                    body(11.5),
                    MUTED,
                );
            }
            ui.add_space(11.0);

            divider(ui);

            ui.add_space(11.0);
            field_caption(ui, "STREAMING STEP");
            ui.add_space(6.0);
            let mut future_context_ms = self.draft.future_context_ms;
            if segmented(
                ui,
                "streaming-step",
                &[(160u32, "160 MS"), (320, "320 MS"), (640, "640 MS")],
                &mut future_context_ms,
            ) {
                self.draft.future_context_ms = future_context_ms;
                self.dirty = true;
            }
            ui.add_space(5.0);
            wrapped_text(
                ui,
                0.0,
                "Future audio context per encoder step. Shorter is lower latency; longer is more accurate.",
                body(11.5),
                MUTED,
            );
            ui.add_space(11.0);

            if let Some(option) = selected.as_ref().filter(|option| option.multilingual) {
                divider(ui);

                ui.add_space(11.0);
                field_caption(ui, "LANGUAGE");
                ui.add_space(6.0);
                let width = ui.available_width();
                if !option.languages.is_empty() {
                    let mut language = self.draft.language.clone();
                    let current =
                        if language.trim().is_empty() || language.eq_ignore_ascii_case("auto") {
                            "auto (detect)".to_string()
                        } else {
                            language.clone()
                        };
                    egui::ComboBox::from_id_salt("model-language")
                        .selected_text(RichText::new(current).font(body(12.5)).color(TEXT_BRIGHT))
                        .width(width)
                        .truncate()
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut language,
                                "auto".to_string(),
                                RichText::new("auto (detect)").font(body(12.5)),
                            );
                            for code in &option.languages {
                                ui.selectable_value(
                                    &mut language,
                                    code.clone(),
                                    RichText::new(code).font(body(12.5)),
                                );
                            }
                            let has_custom = !language.trim().is_empty()
                                && !language.eq_ignore_ascii_case("auto")
                                && !option
                                    .languages
                                    .iter()
                                    .any(|code| code.eq_ignore_ascii_case(&language));
                            if has_custom {
                                let tag = language.clone();
                                ui.selectable_value(
                                    &mut language,
                                    tag.clone(),
                                    RichText::new(format!("{tag} (custom tag)")).font(body(12.5)),
                                );
                            }
                        });
                    if language != self.draft.language {
                        self.draft.language = language;
                        self.dirty = true;
                    }
                    ui.add_space(5.0);
                    wrapped_text(
                        ui,
                        0.0,
                        "Language hint for Multilingual-v2. auto lets the model infer the language.",
                        body(11.5),
                        MUTED,
                    );
                } else {
                    let mut language = self.draft.language.clone();
                    let response = text_field(ui, &mut language, width, mono(11.5), TEXT_BRIGHT);
                    if response.changed() {
                        self.draft.language = language;
                        self.dirty = true;
                    }
                    ui.add_space(5.0);
                    wrapped_text(
                        ui,
                        0.0,
                        "auto (default), ru, en, kk, ... — used by language-conditioned bundles.",
                        body(11.5),
                        MUTED,
                    );
                }
                ui.add_space(11.0);
            }
        });
        self.show_download_models(ui, state, actions);
    }

    /// Handy-style downloadable model cards: every catalog entry is always
    /// visible with its own state and button; no network call happens until a
    /// DOWNLOAD button is clicked.
    fn show_download_models(
        &mut self,
        ui: &mut Ui,
        state: &UiState,
        actions: &mut Vec<SettingsAction>,
    ) {
        ui.add_space(14.0);
        group_label(ui, "// DOWNLOAD MODELS");
        card(ui, |ui| {
            let catalog: Vec<ModelOption> = state
                .models
                .iter()
                .filter(|option| option.catalog_id.is_some())
                .cloned()
                .collect();
            if catalog.is_empty() {
                wrapped_text(
                    ui,
                    0.0,
                    "This build has no downloadable model catalog.",
                    body(11.5),
                    MUTED,
                );
                return;
            }
            let any_active = state.has_active_download();
            for (index, option) in catalog.iter().enumerate() {
                if index > 0 {
                    divider(ui);
                    ui.add_space(11.0);
                }
                let id = option.catalog_id.as_deref().unwrap_or_default();
                let status = state.download_status(id);
                let active = state.config.model_dir == option.dir
                    && matches!(state.model, ModelStatus::Ready | ModelStatus::Loading)
                    && option.available;
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(&option.label)
                            .font(bold(14.0))
                            .color(TEXT_BRIGHT),
                    );
                    if active {
                        status_badge(ui, "ACTIVE", OK, 1.0);
                    } else if option.available {
                        status_badge(ui, "INSTALLED", OK, 1.0);
                    } else if option.incomplete {
                        status_badge(ui, "INCOMPLETE", WARN, 1.0);
                    }
                });
                ui.add_space(4.0);
                wrapped_text(ui, 0.0, &option.description, body(11.5), MUTED);
                ui.add_space(4.0);
                let mut meta = vec![
                    if option.rnnt { "RNN-T" } else { "CTC" }.to_string(),
                    precision_summary(option),
                ];
                if option.multilingual {
                    meta.push(format!("{} LANGUAGES", option.languages.len()));
                }
                if !option.contexts.is_empty() {
                    meta.push(format!(
                        "{} MS",
                        option
                            .contexts
                            .iter()
                            .map(u32::to_string)
                            .collect::<Vec<_>>()
                            .join("/")
                    ));
                }
                if option.download_bytes > 0 {
                    meta.push(format_bytes(option.download_bytes));
                }
                wrapped_text(ui, 0.0, &meta.join(" · "), mono(9.5), FAINT);
                ui.add_space(8.0);

                match status {
                    Some(DownloadStatus::Downloading {
                        downloaded,
                        total,
                        bytes_per_sec,
                    }) => {
                        let fraction = if *total == 0 {
                            0.0
                        } else {
                            (*downloaded as f32 / *total as f32).clamp(0.0, 1.0)
                        };
                        progress_bar(ui, fraction);
                        ui.add_space(6.0);
                        let percent = fraction * 100.0;
                        let rate = bytes_per_sec
                            .map(|rate| format!(" · {}/s", format_bytes(rate.max(0.0) as u64)))
                            .unwrap_or_default();
                        wrapped_text(
                            ui,
                            0.0,
                            &format!(
                                "{} / {} · {:.0}%{rate}",
                                format_bytes(*downloaded),
                                format_bytes(*total),
                                percent
                            ),
                            mono(10.0),
                            MUTED,
                        );
                        ui.add_space(7.0);
                        ui.horizontal(|ui| {
                            status_badge(ui, "DOWNLOADING", ACCENT, pulse(ui.input(|i| i.time)));
                            if button(ui, "CANCEL", ButtonKind::Outline, true).clicked() {
                                actions.push(SettingsAction::CancelDownload(id.to_string()));
                            }
                        });
                    }
                    Some(DownloadStatus::Verifying { .. }) => {
                        indeterminate_bar(ui);
                        ui.add_space(6.0);
                        wrapped_text(
                            ui,
                            0.0,
                            "Verifying file sizes and SHA-256 checksums...",
                            mono(10.0),
                            MUTED,
                        );
                    }
                    Some(DownloadStatus::Cancelling) => {
                        wrapped_text(
                            ui,
                            0.0,
                            "Cancelling. Finished files are kept for the next retry.",
                            body(11.5),
                            WARN,
                        );
                    }
                    Some(DownloadStatus::Failed(message)) => {
                        wrapped_text(
                            ui,
                            0.0,
                            &format!("Download failed: {message}"),
                            body(11.5),
                            DANGER,
                        );
                        ui.add_space(7.0);
                        if button(
                            ui,
                            "RETRY",
                            ButtonKind::AccentOutline,
                            option.download_configured && !any_active,
                        )
                        .clicked()
                        {
                            actions.push(SettingsAction::DownloadModel(id.to_string()));
                        }
                    }
                    Some(DownloadStatus::Cancelled) => {
                        wrapped_text(
                            ui,
                            0.0,
                            "Cancelled. Retry resumes from the files already downloaded.",
                            body(11.5),
                            MUTED,
                        );
                        ui.add_space(7.0);
                        if button(
                            ui,
                            "RETRY",
                            ButtonKind::AccentOutline,
                            option.download_configured && !any_active,
                        )
                        .clicked()
                        {
                            actions.push(SettingsAction::DownloadModel(id.to_string()));
                        }
                    }
                    None if option.available => {
                        if !active
                            && button(ui, "USE", ButtonKind::AccentOutline, !any_active).clicked()
                        {
                            actions.push(SettingsAction::UseModel(id.to_string()));
                        }
                    }
                    None => {
                        if !option.download_configured {
                            status_badge(ui, "HOSTING NOT CONFIGURED", WARN, 1.0);
                            ui.add_space(6.0);
                            wrapped_text(
                                ui,
                                0.0,
                                "This build does not have a pinned Hugging Face revision. Pin the uploaded commit SHA in models/list.json before publishing.",
                                body(11.5),
                                MUTED,
                            );
                        } else {
                            let label = if option.incomplete {
                                "REPAIR"
                            } else {
                                "DOWNLOAD"
                            };
                            if button(ui, label, ButtonKind::AccentOutline, !any_active).clicked() {
                                actions.push(SettingsAction::DownloadModel(id.to_string()));
                            }
                        }
                    }
                }
                ui.add_space(4.0);
            }
            divider(ui);
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if button(ui, "RESCAN", ButtonKind::Outline, !any_active).clicked() {
                    actions.push(SettingsAction::RefreshModels);
                }
            });
            ui.add_space(7.0);
            wrapped_text(
                ui,
                0.0,
                &format!(
                    "Nothing is fetched until you click Download. Bundles install into {} and every file is checked against the catalog before use.",
                    asr_core::catalog::models_root().display()
                ),
                body(11.5),
                MUTED,
            );
        });
    }

    /// Keep language and streaming step valid when the selected model changes.
    fn normalize_model_choice(&mut self, state: &UiState) {
        let Some(option) = state
            .models
            .iter()
            .find(|option| option.dir == self.draft.model_dir)
        else {
            return;
        };
        if !option.multilingual || !language_supported(&self.draft.language, &option.languages) {
            self.draft.language = "auto".to_string();
        }
        if !option.contexts.is_empty() && !option.contexts.contains(&self.draft.future_context_ms) {
            self.draft.future_context_ms = option
                .contexts
                .iter()
                .copied()
                .min_by_key(|context| context.abs_diff(self.draft.future_context_ms))
                .unwrap_or(640);
        }
        let current =
            StepPrecision::parse(&self.draft.model_quantization).unwrap_or(StepPrecision::Int8);
        if !option.precisions.is_empty() && !option.precisions.contains(&current) {
            self.draft.model_quantization = option
                .precisions
                .first()
                .copied()
                .unwrap_or(StepPrecision::Int8)
                .as_str()
                .to_string();
        }
    }

    fn show_activation(&mut self, ui: &mut Ui, actions: &mut Vec<SettingsAction>) {
        group_label(ui, "// HOTKEY");
        card(ui, |ui| {
            row(ui, "Hotkey", |ui| {
                let record_label = if self.recording_hotkey {
                    "CANCEL"
                } else {
                    "RECORD"
                };
                let record_w = button_size(ui, record_label, 84.0, 30.0).x;
                let edit_w = (ui.available_width() - record_w - 8.0).max(96.0);
                let (key_label, text_color) = if self.recording_hotkey {
                    ("CAPTURING...", MUTED)
                } else {
                    (self.draft.hotkey.as_str(), ACCENT_BRIGHT)
                };
                hotkey_field(ui, key_label, edit_w, text_color);
                let kind = if self.recording_hotkey {
                    ButtonKind::WarnOutline
                } else {
                    ButtonKind::AccentOutline
                };
                if button(ui, record_label, kind, true).clicked() {
                    if self.recording_hotkey {
                        self.recording_hotkey = false;
                        actions.push(SettingsAction::SuspendHotkey(false));
                    } else {
                        self.recording_hotkey = true;
                        actions.push(SettingsAction::SuspendHotkey(true));
                    }
                }
            });
            if self.recording_hotkey {
                ui.add_space(1.0);
                capture_panel(ui, ROW_LABEL_W);
                ui.add_space(11.0);
            } else {
                row_hint(
                    ui,
                    "Click RECORD, then press the shortcut you want to bind.",
                );
            }

            divider(ui);

            row(ui, "Activation", |ui| {
                if segmented(
                    ui,
                    "activation-mode",
                    &[
                        (ActivationMode::Toggle, "TOGGLE"),
                        (ActivationMode::PushToTalk, "PUSH-TO-TALK"),
                    ],
                    &mut self.draft.activation_mode,
                ) {
                    self.dirty = true;
                }
            });
            let hint = match self.draft.activation_mode {
                ActivationMode::Toggle => {
                    "Press the hotkey once to start dictation, press it again to stop."
                }
                ActivationMode::PushToTalk => "Dictation runs only while the hotkey is held down.",
            };
            row_hint(ui, hint);
        });
    }

    fn show_output(&mut self, ui: &mut Ui) {
        group_label(ui, "// PIPELINE");
        card(ui, |ui| {
            row(ui, "Subtitles", |ui| {
                changed(toggle(ui, &mut self.draft.show_overlay), &mut self.dirty);
            });
            row_hint(ui, "Show live captions on the overlay while you speak.");

            divider(ui);

            row(ui, "Auto typing", |ui| {
                changed(
                    toggle(ui, &mut self.draft.type_into_active_window),
                    &mut self.dirty,
                );
            });
            row_hint(
                ui,
                "Insert completed words into the focused input field as Unicode keystrokes.",
            );

            divider(ui);

            row(ui, "Typing mode", |ui| {
                if segmented(
                    ui,
                    "typing-mode",
                    &[
                        (TypingMode::WordStream, "AS YOU SPEAK"),
                        (TypingMode::Finalized, "ON PAUSE"),
                    ],
                    &mut self.draft.typing_mode,
                ) {
                    self.dirty = true;
                }
            });
            let hint = match self.draft.typing_mode {
                TypingMode::WordStream => {
                    "Each completed word is typed immediately while you keep talking; the last word arrives on a short pause."
                }
                TypingMode::Finalized => "Text is typed only when you pause or stop dictation.",
            };
            row_hint(ui, hint);
            ui.add_space(1.0);
            chips(ui, &["WHOLE WORDS ONLY", "NO BACKSPACE", "NO CLIPBOARD"]);
            ui.add_space(12.0);
        });
    }

    fn show_overlay(&mut self, ui: &mut Ui) {
        group_label(ui, "// APPEARANCE");
        card(ui, |ui| {
            row(ui, "Show overlay", |ui| {
                if toggle(ui, &mut self.draft.show_overlay).changed() {
                    self.dirty = true;
                }
            });
            row_hint(
                ui,
                "Show subtitles on screen. The overlay is transparent when there is no text; the tray menu has the same switch.",
            );

            divider(ui);

            row(ui, "Font size", |ui| {
                let available = ui.available_width();
                ui.spacing_mut().slider_width = (available - 76.0).max(100.0);
                changed(
                    ui.add(
                        egui::Slider::new(&mut self.draft.overlay_font_size, 12.0..=96.0)
                            .fixed_decimals(0)
                            .suffix(" px"),
                    ),
                    &mut self.dirty,
                );
            });
            row_end(ui);

            divider(ui);

            row(ui, "Width", |ui| {
                let available = ui.available_width();
                ui.spacing_mut().slider_width = (available - 76.0).max(100.0);
                changed(
                    ui.add(
                        egui::Slider::new(&mut self.draft.overlay_width_percent, 20..=100)
                            .suffix(" %"),
                    ),
                    &mut self.dirty,
                );
            });
            row_hint(ui, "Overlay width as a percentage of the monitor width.");

            divider(ui);

            row(ui, "Horizontal", |ui| {
                let available = ui.available_width();
                ui.spacing_mut().slider_width = (available - 84.0).max(100.0);
                changed(
                    ui.add(
                        egui::Slider::new(&mut self.draft.overlay_x_percent, 0..=100).suffix(" %"),
                    ),
                    &mut self.dirty,
                );
            });
            row_hint(
                ui,
                "0% aligns the overlay with the left edge, 50% centers it, 100% aligns it with the right edge.",
            );

            divider(ui);

            row(ui, "Vertical", |ui| {
                let available = ui.available_width();
                ui.spacing_mut().slider_width = (available - 84.0).max(100.0);
                changed(
                    ui.add(
                        egui::Slider::new(&mut self.draft.overlay_y_percent, 0..=100).suffix(" %"),
                    ),
                    &mut self.dirty,
                );
            });
            row_hint(
                ui,
                "0% aligns the overlay with the top edge, 50% centers it vertically, 100% aligns it with the bottom edge.",
            );

            divider(ui);

            row(ui, "Caption", |ui| {
                if segmented(
                    ui,
                    "overlay-mode",
                    &[
                        (OverlayMode::Row, "ONE ROW"),
                        (OverlayMode::Word, "ONE WORD"),
                    ],
                    &mut self.draft.overlay_mode,
                ) {
                    self.dirty = true;
                }
            });
            let hint = match self.draft.overlay_mode {
                OverlayMode::Row => {
                    "Two rolling lines. Whole words start on the top line and fill downward; when both lines are full the oldest top line drops."
                }
                OverlayMode::Word => {
                    "One completed word at a time, paced so bursts of fast speech never skip a word."
                }
            };
            row_hint(ui, hint);

            divider(ui);

            row(ui, "Text timeout", |ui| {
                let available = ui.available_width();
                ui.spacing_mut().slider_width = (available - 84.0).max(100.0);
                changed(
                    ui.add(
                        egui::Slider::new(
                            &mut self.draft.overlay_timeout_secs,
                            0..=MAX_OVERLAY_TIMEOUT_SECS,
                        )
                        .custom_formatter(|value, _| format_timeout(value.round() as u32)),
                    ),
                    &mut self.dirty,
                );
            });
            row_hint(
                ui,
                "Seconds the text stays after the last overlay change, whether you are still listening or have stopped. When it expires the text disappears and the panel remains; NEVER keeps the text on screen.",
            );

            divider(ui);

            row(ui, "Transparency", |ui| {
                let available = ui.available_width();
                ui.spacing_mut().slider_width = (available - 84.0).max(100.0);
                changed(
                    ui.add(
                        egui::Slider::new(&mut self.draft.overlay_transparency_percent, 0..=100)
                            .suffix(" %"),
                    ),
                    &mut self.dirty,
                );
            });
            row_hint(
                ui,
                "Black panel behind the text. 0% is solid black; 100% is fully transparent. The panel is fully transparent whenever there is no text to show.",
            );

            divider(ui);

            row(ui, "Source labels", |ui| {
                if toggle(ui, &mut self.draft.overlay_source_labels).changed() {
                    self.dirty = true;
                }
            });
            row_hint(
                ui,
                "Show INPUT and OUTPUT above each caption block when both sources are enabled. Turn off to distinguish sources by colour only.",
            );

            divider(ui);

            row(ui, "Input colour", |ui| {
                let changed = colour_control(
                    ui,
                    &mut self.draft.overlay_input_color,
                    DEFAULT_INPUT_TEXT_COLOR,
                );
                if changed {
                    self.dirty = true;
                }
            });
            row_end(ui);

            divider(ui);

            row(ui, "Output colour", |ui| {
                let changed = colour_control(
                    ui,
                    &mut self.draft.overlay_output_color,
                    DEFAULT_OUTPUT_TEXT_COLOR,
                );
                if changed {
                    self.dirty = true;
                }
            });
            row_hint(
                ui,
                "Input is the microphone and Output is system audio. Colours apply to the caption text; the panel uses the transparency setting above.",
            );
        });

        ui.add_space(14.0);
        group_label(ui, "// LIVE PREVIEW");
        overlay_preview(ui, &self.draft);
    }

    fn show_audio(&mut self, ui: &mut Ui, state: &UiState, actions: &mut Vec<SettingsAction>) {
        let mut input_enabled = self.draft.input_enabled;
        let mut output_enabled = self.draft.output_enabled;
        let mut input_device = self.draft.input_device.clone();
        let mut output_device = self.draft.output_device.clone();
        let mut dirty = false;

        group_label(ui, "// SOURCES");
        card(ui, |ui| {
            row(ui, "Input device", |ui| {
                let mut candidate = input_enabled;
                if toggle(ui, &mut candidate).clicked() && candidate != input_enabled {
                    if candidate || output_enabled {
                        input_enabled = candidate;
                        dirty = true;
                    }
                }
                ui.add_enabled_ui(input_enabled, |ui| {
                    let combo_w = (ui.available_width() - 8.0).clamp(110.0, 320.0);
                    egui::ComboBox::from_id_salt("input-device")
                        .selected_text(
                            RichText::new(if input_device.is_empty() {
                                "System default".to_string()
                            } else {
                                input_device.clone()
                            })
                            .font(body(12.5))
                            .color(TEXT_BRIGHT),
                        )
                        .width(combo_w)
                        .truncate()
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_value(
                                    &mut input_device,
                                    String::new(),
                                    RichText::new("System default").font(body(12.5)),
                                )
                                .changed()
                            {
                                dirty = true;
                            }
                            for device in &state.input_devices {
                                if ui
                                    .selectable_value(
                                        &mut input_device,
                                        device.clone(),
                                        RichText::new(device).font(body(12.5)),
                                    )
                                    .changed()
                                {
                                    dirty = true;
                                }
                            }
                        });
                });
            });
            row_hint(ui, "Microphone capture. On by default.");

            divider(ui);

            row(ui, "Output device", |ui| {
                let mut candidate = output_enabled;
                if toggle(ui, &mut candidate).clicked() && candidate != output_enabled {
                    if candidate || input_enabled {
                        output_enabled = candidate;
                        dirty = true;
                    }
                }
                ui.add_enabled_ui(output_enabled, |ui| {
                    let combo_w = (ui.available_width() - 8.0).clamp(110.0, 320.0);
                    egui::ComboBox::from_id_salt("output-device")
                        .selected_text(
                            RichText::new(if output_device.is_empty() {
                                "System default".to_string()
                            } else {
                                output_device.clone()
                            })
                            .font(body(12.5))
                            .color(TEXT_BRIGHT),
                        )
                        .width(combo_w)
                        .truncate()
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_value(
                                    &mut output_device,
                                    String::new(),
                                    RichText::new("System default").font(body(12.5)),
                                )
                                .changed()
                            {
                                dirty = true;
                            }
                            for device in &state.output_devices {
                                if ui
                                    .selectable_value(
                                        &mut output_device,
                                        device.clone(),
                                        RichText::new(device).font(body(12.5)),
                                    )
                                    .changed()
                                {
                                    dirty = true;
                                }
                            }
                        });
                });
            });
            row_hint(
                ui,
                "System audio captured through loopback from this playback device. Playback is not muted or changed. Off by default.",
            );

            divider(ui);

            row(ui, "Devices", |ui| {
                if button(ui, "REFRESH", ButtonKind::Outline, true).clicked() {
                    actions.push(SettingsAction::RefreshDevices);
                }
            });
            row_hint(
                ui,
                "Input and output are transcribed separately and labelled INPUT and OUTPUT. At least one source must stay enabled. Typed text follows the Output section setting for both.",
            );

            ui.add_space(1.0);
            chips(
                ui,
                &["LOOPBACK OUTPUT", "IN-MEMORY PCM", "ZEROIZED ON STOP"],
            );
            ui.add_space(12.0);
        });

        if dirty {
            self.draft.input_enabled = input_enabled;
            self.draft.output_enabled = output_enabled;
            self.draft.input_device = input_device;
            self.draft.output_device = output_device;
            self.dirty = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Layout building blocks
// ---------------------------------------------------------------------------

fn precision_label(precision: StepPrecision) -> &'static str {
    match precision {
        StepPrecision::Int8 => "INT8",
        StepPrecision::Int4 => "INT4",
        StepPrecision::Fp32 => "FP32",
    }
}

fn precision_summary(option: &crate::messages::ModelOption) -> String {
    if option.precisions.is_empty() {
        return "FP32".to_string();
    }
    option
        .precisions
        .iter()
        .map(|&precision| precision_label(precision))
        .collect::<Vec<_>>()
        .join("/")
}

fn language_supported(tag: &str, languages: &[String]) -> bool {
    let trimmed = tag.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return true;
    }
    trimmed
        .split('-')
        .map(str::trim)
        .filter(|code| !code.is_empty())
        .all(|code| {
            let code = if code.eq_ignore_ascii_case("kz") {
                "kk"
            } else {
                code
            };
            languages
                .iter()
                .any(|language| language.eq_ignore_ascii_case(code))
        })
}

fn mono(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

fn body(size: f32) -> FontId {
    FontId::proportional(size)
}

fn bold(size: f32) -> FontId {
    FontId::new(size, bold_font_family())
}

fn alpha(color: Color32, alpha: u8) -> Color32 {
    color.gamma_multiply(f32::from(alpha) / 255.0)
}

fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let [ar, ag, ab, aa] = a.to_srgba_unmultiplied();
    let [br, bg, bb, ba] = b.to_srgba_unmultiplied();
    let lerp =
        |x: u8, y: u8| -> u8 { (f32::from(x) + (f32::from(y) - f32::from(x)) * t).round() as u8 };
    Color32::from_rgba_unmultiplied(lerp(ar, br), lerp(ag, bg), lerp(ab, bb), lerp(aa, ba))
}

fn pulse(time: f64) -> f32 {
    0.55 + 0.45 * (time * 3.2).sin().abs() as f32
}

fn format_timeout(seconds: u32) -> String {
    if seconds == 0 {
        "NEVER".to_string()
    } else {
        format!("{seconds} s")
    }
}

fn status_color(status: &str) -> Color32 {
    let lower = status.to_ascii_lowercase();
    if lower.contains("error")
        || lower.contains("failed")
        || lower.contains("could not")
        || lower.contains("not applied")
        || lower.contains("not ready")
    {
        DANGER
    } else if lower.contains("saved") || lower.contains("complete") || lower.contains("ready") {
        OK
    } else {
        MUTED
    }
}

fn fit_text(painter: &egui::Painter, text: &str, font: &FontId, max_width: f32) -> String {
    if painter
        .layout_no_wrap(text.to_owned(), font.clone(), TEXT)
        .size()
        .x
        <= max_width
    {
        return text.to_owned();
    }
    let mut out = String::new();
    for ch in text.chars() {
        let mut candidate = out.clone();
        candidate.push(ch);
        let width = painter
            .layout_no_wrap(format!("{candidate}…"), font.clone(), TEXT)
            .size()
            .x;
        if width > max_width {
            break;
        }
        out = candidate;
    }
    out.push('…');
    out
}

fn paint_backdrop(ui: &Ui, rect: Rect) {
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, 0.0, BG);

    // Blueprint grid: barely visible, but gives the console a networked feel.
    let step = 32.0;
    let stroke = Stroke::new(1.0, alpha(ACCENT, 9));
    let mut x = rect.left() + step;
    while x < rect.right() {
        painter.vline(x, rect.y_range(), stroke);
        x += step;
    }
    let mut y = rect.top() + step;
    while y < rect.bottom() {
        painter.hline(rect.x_range(), y, stroke);
        y += step;
    }
    painter.hline(
        rect.x_range(),
        rect.top() + 0.5,
        Stroke::new(1.0, alpha(ACCENT, 70)),
    );
}

fn paint_brand(ui: &Ui, rect: Rect) {
    let painter = ui.painter().with_clip_rect(rect);
    let left = rect.left() + 18.0;
    let cy = rect.top() + 16.0;

    // Friendly caption bubble in the accent colour, matching the app icon.
    let cx = left + 18.0;
    let bubble = Rect::from_center_size(pos2(cx + 1.0, cy - 1.0), vec2(24.0, 17.0));
    painter.rect_filled(bubble, 5.0, ACCENT);
    painter.add(egui::Shape::convex_polygon(
        vec![
            pos2(cx - 8.0, cy + 6.0),
            pos2(cx - 9.0, cy + 13.0),
            pos2(cx - 1.0, cy + 7.0),
        ],
        ACCENT,
        Stroke::NONE,
    ));
    let bar_color = Color32::from_rgb(12, 17, 25);
    for (offset, height) in [(-5.0, 7.0), (0.0, 11.0), (5.0, 8.0)] {
        painter.rect_filled(
            Rect::from_center_size(pos2(cx + offset, cy - 2.0), vec2(2.6, height)),
            1.3,
            bar_color,
        );
    }

    let title_font = bold(14.0);
    let title_rect = painter.text(
        pos2(left + 44.0, cy),
        Align2::LEFT_CENTER,
        "TRANSCRIBE",
        title_font,
        TEXT_BRIGHT,
    );
    painter.text(
        pos2(title_rect.right() + 4.0, cy),
        Align2::LEFT_CENTER,
        "SRT",
        bold(14.0),
        ACCENT,
    );
    painter.text(
        pos2(left + 44.0, cy + 19.0),
        Align2::LEFT_CENTER,
        "VOICE // STREAM",
        mono(8.5),
        FAINT,
    );
}

fn group_label(ui: &mut Ui, text: &str) {
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), 18.0));
    ui.painter().text(
        pos2(rect.left() + 2.0, rect.center().y),
        Align2::LEFT_CENTER,
        text,
        mono(8.5),
        FAINT,
    );
    ui.add_space(6.0);
}

fn card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Frame::new()
        .fill(alpha(SURFACE, 242))
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(8)
        .inner_margin(Margin::symmetric(18, 4))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add(ui)
        })
        .inner
}

fn divider(ui: &mut Ui) {
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), 1.0));
    ui.painter().hline(
        rect.x_range(),
        rect.center().y,
        Stroke::new(1.0, BORDER_SOFT),
    );
}

fn row(ui: &mut Ui, label: &str, add: impl FnOnce(&mut Ui)) {
    ui.add_space(11.0);
    let total = ui.available_width();
    let control_w = (total - ROW_LABEL_W).max(0.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let (_, label_rect) = ui.allocate_space(vec2(ROW_LABEL_W, ROW_H));
        ui.painter().text(
            pos2(label_rect.left() + 1.0, label_rect.center().y),
            Align2::LEFT_CENTER,
            label,
            body(13.0),
            TEXT,
        );
        let control_rect = Rect::from_min_size(
            label_rect.left_top() + vec2(ROW_LABEL_W, 0.0),
            vec2(control_w, ROW_H),
        );
        ui.scope_builder(
            UiBuilder::new()
                .max_rect(control_rect)
                .layout(Layout::left_to_right(Align::Center)),
            |ui| {
                ui.set_min_size(control_rect.size());
                ui.spacing_mut().item_spacing.x = 8.0;
                add(ui);
            },
        );
    });
}

fn row_end(ui: &mut Ui) {
    ui.add_space(11.0);
}

fn row_hint(ui: &mut Ui, text: &str) {
    ui.add_space(1.0);
    wrapped_text(ui, ROW_LABEL_W, text, body(11.5), MUTED);
    ui.add_space(11.0);
}

fn wrapped_text(ui: &mut Ui, indent: f32, text: &str, font: FontId, color: Color32) {
    let total = ui.available_width();
    let width = (total - indent).max(60.0);
    let painter = ui.painter().clone();
    let galley = painter.layout(text.to_owned(), font, color, width);
    let (_, rect) = ui.allocate_space(vec2(total, galley.size().y));
    painter.galley(pos2(rect.left() + indent, rect.top()), galley, color);
}

fn field_caption(ui: &mut Ui, text: &str) {
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), 16.0));
    ui.painter().text(
        pos2(rect.left() + 1.0, rect.center().y),
        Align2::LEFT_CENTER,
        text,
        mono(8.5),
        FAINT,
    );
}

/// Read-only display of the bound hotkey. Shortcuts are only changed through
/// the RECORD capture flow, never by typing into the field.
fn hotkey_field(ui: &mut Ui, text: &str, width: f32, color: Color32) {
    let (_, rect) = ui.allocate_space(vec2(width, 30.0));
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, 6.0, FIELD_BG);
    painter.rect_stroke(rect, 6.0, Stroke::new(1.0, BORDER), StrokeKind::Inside);
    painter.text(
        pos2(rect.left() + 10.0, rect.center().y + 1.0),
        Align2::LEFT_CENTER,
        text,
        mono(14.0),
        color,
    );
}

fn text_field(
    ui: &mut Ui,
    text: &mut String,
    width: f32,
    font: FontId,
    color: Color32,
) -> egui::Response {
    let frame = egui::Frame::new()
        .fill(FIELD_BG)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(6)
        // One extra pixel above the line box compensates for the monospace
        // face sitting slightly high, optically centring the text.
        .inner_margin(Margin {
            left: 10,
            right: 10,
            top: 7,
            bottom: 5,
        });
    let response = ui.add(
        egui::TextEdit::singleline(text)
            .desired_width(width)
            .font(font)
            .text_color(color)
            .frame(frame),
    );
    if response.has_focus() {
        ui.painter().rect_stroke(
            response.rect,
            6.0,
            Stroke::new(1.0, alpha(ACCENT, 175)),
            StrokeKind::Inside,
        );
    }
    response
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ButtonKind {
    Primary,
    AccentOutline,
    Outline,
    WarnOutline,
}

fn button_size(ui: &Ui, label: &str, min_width: f32, height: f32) -> egui::Vec2 {
    let text_w = ui
        .painter()
        .layout_no_wrap(label.to_owned(), mono(10.5), TEXT)
        .size()
        .x;
    vec2((text_w + 28.0).max(min_width), height)
}

fn paint_button(
    ui: &Ui,
    rect: Rect,
    label: &str,
    kind: ButtonKind,
    enabled: bool,
    response: &egui::Response,
) {
    let hover = ui.ctx().animate_bool_with_time(
        response.id.with("hover"),
        enabled && response.hovered(),
        0.10,
    );
    let pressed = enabled && response.is_pointer_button_down_on();
    let rect = if pressed {
        rect.translate(vec2(0.0, 1.0))
    } else {
        rect
    };

    let (mut fill, mut stroke, mut text) = match kind {
        ButtonKind::Primary => (
            mix(ACCENT, ACCENT_BRIGHT, hover * 0.65),
            Stroke::NONE,
            Color32::from_rgb(4, 14, 20),
        ),
        ButtonKind::AccentOutline => (
            mix(alpha(ACCENT, 18), alpha(ACCENT, 42), hover),
            Stroke::new(1.0, mix(alpha(ACCENT, 110), ACCENT, hover)),
            mix(ACCENT, ACCENT_BRIGHT, hover),
        ),
        ButtonKind::Outline => (
            mix(alpha(SURFACE, 150), SURFACE_HOVER, hover),
            Stroke::new(1.0, mix(BORDER, BORDER_HOT, hover)),
            mix(TEXT, TEXT_BRIGHT, hover),
        ),
        ButtonKind::WarnOutline => (
            mix(alpha(WARN, 16), alpha(WARN, 40), hover),
            Stroke::new(1.0, mix(alpha(WARN, 110), WARN, hover)),
            mix(WARN, Color32::from_rgb(255, 216, 145), hover),
        ),
    };
    if !enabled {
        fill = alpha(fill, 70);
        stroke = Stroke::new(1.0, alpha(BORDER, 150));
        text = alpha(TEXT, 95);
    }

    let painter = ui.painter();
    if kind == ButtonKind::Primary && enabled && hover > 0.0 {
        painter.rect_filled(rect.expand(2.5), 8.0, alpha(ACCENT, (24.0 * hover) as u8));
    }
    painter.rect_filled(rect, 6.0, fill);
    if stroke.width > 0.0 {
        painter.rect_stroke(rect, 6.0, stroke, StrokeKind::Inside);
    }
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        mono(10.5),
        text,
    );
}

fn button(ui: &mut Ui, label: &str, kind: ButtonKind, enabled: bool) -> egui::Response {
    let size = button_size(ui, label, 76.0, 30.0);
    let (id, rect) = ui.allocate_space(size);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let response = ui.interact(rect, id.with("custom-button"), sense);
    paint_button(ui, rect, label, kind, enabled, &response);
    if enabled {
        response.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        response
    }
}

fn button_at(
    ui: &Ui,
    rect: Rect,
    salt: &str,
    label: &str,
    kind: ButtonKind,
    enabled: bool,
) -> egui::Response {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let response = ui.interact(rect, ui.scope_id().with(("footer-button", salt)), sense);
    paint_button(ui, rect, label, kind, enabled, &response);
    if enabled {
        response.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        response
    }
}

fn toggle(ui: &mut Ui, value: &mut bool) -> egui::Response {
    let (rect, mut response) = ui.allocate_exact_size(vec2(44.0, 24.0), Sense::click());
    if response.clicked() {
        *value = !*value;
        response.mark_changed();
    }
    let t = ui
        .ctx()
        .animate_bool_with_time(response.id.with("toggle"), *value, 0.12);
    let track = rect.shrink2(vec2(1.0, 2.0));
    let radius = track.height() / 2.0;
    let off = Color32::from_rgb(20, 32, 45);
    let fill = mix(off, ACCENT, t);
    let painter = ui.painter();
    painter.rect_filled(track, radius, fill);
    if t < 1.0 {
        painter.rect_stroke(
            track,
            radius,
            Stroke::new(1.0, mix(alpha(BORDER_HOT, 200), alpha(ACCENT, 120), t)),
            StrokeKind::Inside,
        );
    } else if response.hovered() {
        painter.rect_filled(track.expand(2.0), radius + 2.0, alpha(ACCENT, 22));
        painter.rect_filled(track, radius, fill);
    }
    let knob_r = radius - 3.0;
    let left_x = track.left() + 3.0 + knob_r;
    let right_x = track.right() - 3.0 - knob_r;
    let center_x = left_x + (right_x - left_x) * t;
    painter.circle_filled(
        pos2(center_x, track.center().y),
        knob_r,
        mix(
            Color32::from_rgb(132, 152, 170),
            Color32::from_rgb(4, 17, 24),
            t,
        ),
    );
    if response.hovered() {
        response.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        response
    }
}

fn segmented<T: Copy + PartialEq>(
    ui: &mut Ui,
    id_salt: &str,
    options: &[(T, &str)],
    current: &mut T,
) -> bool {
    let width = ui.available_width().clamp(150.0, 340.0);
    let height = 30.0;
    let (_, rect) = ui.allocate_space(vec2(width, height));
    let painter = ui.painter();
    painter.rect_filled(rect, 6.0, alpha(FIELD_BG, 235));
    painter.rect_stroke(rect, 6.0, Stroke::new(1.0, BORDER), StrokeKind::Inside);
    let seg_w = (rect.width() - 6.0) / options.len().max(1) as f32;
    let mut changed = false;
    for (index, (value, label)) in options.iter().enumerate() {
        let seg = Rect::from_min_size(
            pos2(rect.left() + 3.0 + index as f32 * seg_w, rect.top() + 3.0),
            vec2(seg_w, rect.height() - 6.0),
        );
        let response = ui.interact(
            seg,
            ui.scope_id().with(("segmented", id_salt, index)),
            Sense::click(),
        );
        let selected = *current == *value;
        if selected {
            painter.rect_filled(seg, 4.0, alpha(ACCENT, 32));
            painter.rect_stroke(
                seg,
                4.0,
                Stroke::new(1.0, alpha(ACCENT, 120)),
                StrokeKind::Inside,
            );
        } else if response.hovered() {
            painter.rect_filled(seg, 4.0, alpha(SURFACE_HOVER, 160));
        }
        let color = if selected {
            ACCENT_BRIGHT
        } else if response.hovered() {
            TEXT
        } else {
            MUTED
        };
        painter.text(
            seg.center(),
            Align2::CENTER_CENTER,
            *label,
            mono(10.0),
            color,
        );
        if response.clicked() && !selected {
            *current = *value;
            changed = true;
        }
        if response.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
    }
    changed
}

fn status_badge(ui: &mut Ui, label: &str, color: Color32, pulse_now: f32) {
    let font = mono(10.0);
    let text_w = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), color)
        .size()
        .x;
    let (_, rect) = ui.allocate_space(vec2(text_w + 34.0, 24.0));
    let painter = ui.painter();
    painter.rect_filled(rect, 12.0, alpha(color, 20));
    painter.rect_stroke(
        rect,
        12.0,
        Stroke::new(1.0, alpha(color, 95)),
        StrokeKind::Inside,
    );
    painter.circle_filled(
        pos2(rect.left() + 12.0, rect.center().y),
        3.0,
        alpha(color, (125.0 + 130.0 * pulse_now) as u8),
    );
    painter.text(
        pos2(rect.left() + 21.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        font,
        color,
    );
}

fn chip(ui: &mut Ui, label: &str) {
    let font = mono(8.5);
    let text_w = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), MUTED)
        .size()
        .x;
    let (_, rect) = ui.allocate_space(vec2(text_w + 18.0, 22.0));
    let painter = ui.painter();
    painter.rect_filled(rect, 4.0, alpha(SURFACE_ALT, 190));
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0, alpha(BORDER, 220)),
        StrokeKind::Inside,
    );
    painter.text(rect.center(), Align2::CENTER_CENTER, label, font, MUTED);
}

fn chips(ui: &mut Ui, labels: &[&str]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
        for label in labels {
            chip(ui, label);
        }
    });
}

fn banner(ui: &mut Ui, color: Color32, title: &str, text: &str) {
    egui::Frame::new()
        .fill(alpha(color, 15))
        .stroke(Stroke::new(1.0, alpha(color, 85)))
        .corner_radius(8)
        .inner_margin(Margin::symmetric(14, 11))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                let (_, dot_rect) = ui.allocate_space(vec2(8.0, 16.0));
                let painter = ui.painter();
                painter.circle_filled(pos2(dot_rect.left() + 4.0, dot_rect.center().y), 3.0, color);
                ui.label(RichText::new(title).font(mono(10.0)).color(color));
            });
            ui.add_space(3.0);
            wrapped_text(ui, 0.0, text, body(12.0), mix(TEXT, color, 0.18));
        });
}

fn format_bytes(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * MIB;
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.2} GB", value / GIB)
    } else {
        format!("{:.1} MB", value / MIB)
    }
}

fn progress_bar(ui: &mut Ui, fraction: f32) {
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), 6.0));
    let painter = ui.painter();
    painter.rect_filled(rect, 3.0, alpha(BORDER_HOT, 150));
    let filled = (rect.width() * fraction.clamp(0.0, 1.0)).max(0.0);
    if filled > 0.0 {
        painter.rect_filled(
            Rect::from_min_size(rect.min, vec2(filled, rect.height())),
            3.0,
            ACCENT,
        );
    }
}

fn indeterminate_bar(ui: &mut Ui) {
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), 4.0));
    let painter = ui.painter();
    painter.rect_filled(rect, 2.0, alpha(BORDER_HOT, 150));
    let time = ui.input(|input| input.time) as f32;
    let segment = (rect.width() * 0.26).max(36.0);
    let travel = (rect.width() - segment).max(0.0);
    let x = rect.left() + travel * ((time * 0.42) % 1.0);
    let clipped = painter.with_clip_rect(rect);
    clipped.rect_filled(
        Rect::from_min_size(pos2(x, rect.top()), vec2(segment, rect.height())),
        2.0,
        ACCENT,
    );
}

fn capture_panel(ui: &mut Ui, indent: f32) {
    let total = ui.available_width();
    if indent > 0.0 {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(indent);
            capture_panel_inner(ui, (total - indent).max(160.0));
        });
    } else {
        capture_panel_inner(ui, total);
    }
}

fn capture_panel_inner(ui: &mut Ui, width: f32) {
    let time = ui.input(|input| input.time);
    let pulse_now = pulse(time);
    let color = mix(WARN, ACCENT, 0.25 + 0.25 * pulse_now);
    let stroke_color = alpha(color, (120.0 + 120.0 * pulse_now) as u8);
    egui::Frame::new()
        .fill(alpha(color, 14))
        .stroke(Stroke::new(1.0, stroke_color))
        .corner_radius(6)
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_min_width(width);
            ui.horizontal(|ui| {
                let (_, dot_rect) = ui.allocate_space(vec2(10.0, 16.0));
                let painter = ui.painter();
                painter.circle_filled(
                    pos2(dot_rect.left() + 4.0, dot_rect.center().y),
                    3.5,
                    alpha(color, (130.0 + 125.0 * pulse_now) as u8),
                );
                ui.label(
                    RichText::new("AWAITING KEYBINDING")
                        .font(mono(10.0))
                        .color(color),
                );
            });
            ui.add_space(2.0);
            wrapped_text(
                ui,
                0.0,
                "Press a shortcut with Ctrl / Alt / Shift / Win. Esc cancels capture.",
                body(11.5),
                MUTED,
            );
        });
}

fn colour_control(ui: &mut Ui, value: &mut String, fallback: &str) -> bool {
    let mut changed = false;
    let fallback_rgb = parse_hex_color(fallback)
        .map(|color| [color.r(), color.g(), color.b()])
        .unwrap_or([255, 255, 255]);
    let mut rgb = parse_hex_color(value)
        .map(|color| [color.r(), color.g(), color.b()])
        .unwrap_or(fallback_rgb);
    if ui.color_edit_button_srgb(&mut rgb).changed() {
        *value = format_hex_color(Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
        changed = true;
    }
    let mut hex = value.clone();
    if text_field(ui, &mut hex, 92.0, mono(11.5), TEXT_BRIGHT).changed() {
        *value = hex;
        changed = true;
    }
    changed
}

fn preview_color(draft: &Config, source: AudioSource) -> Color32 {
    let fallback = match source {
        AudioSource::Input => DEFAULT_INPUT_TEXT_COLOR,
        AudioSource::Output => DEFAULT_OUTPUT_TEXT_COLOR,
    };
    parse_hex_color(draft.source_color(source))
        .or_else(|| parse_hex_color(fallback))
        .unwrap_or(ACCENT)
}

fn overlay_preview(ui: &mut Ui, draft: &Config) {
    let mode = draft.overlay_mode;
    let sources = draft.enabled_sources();
    let both = sources.len() > 1;
    let preview_h = 210.0;
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), preview_h));
    let desktop = ui.painter().with_clip_rect(rect);
    // Simulated desktop behind the preview so width, position and
    // transparency are visible.
    desktop.rect_filled(rect, 8.0, Color32::from_rgb(22, 40, 58));
    desktop.rect_filled(
        Rect::from_min_size(
            pos2(rect.left() + rect.width() * 0.58, rect.top() + 12.0),
            vec2(rect.width() * 0.27, preview_h - 24.0),
        ),
        6.0,
        Color32::from_rgb(41, 80, 111),
    );
    desktop.rect_filled(
        Rect::from_min_size(
            pos2(
                rect.left() + rect.width() * 0.2,
                rect.top() + preview_h * 0.55,
            ),
            vec2(rect.width() * 0.22, preview_h * 0.25),
        ),
        4.0,
        Color32::from_rgb(33, 64, 88),
    );

    let panel_h = match (both, mode) {
        (true, OverlayMode::Row) => 132.0,
        (true, OverlayMode::Word) => 92.0,
        (false, OverlayMode::Row) => 100.0,
        (false, OverlayMode::Word) => 62.0,
    };
    let panel_w =
        (rect.width() * f32::from(draft.overlay_width_percent) / 100.0).clamp(120.0, rect.width());
    let panel_x =
        rect.left() + (rect.width() - panel_w) * f32::from(draft.overlay_x_percent) / 100.0;
    let panel_y =
        rect.top() + (rect.height() - panel_h) * f32::from(draft.overlay_y_percent) / 100.0;
    let panel = Rect::from_min_size(pos2(panel_x, panel_y), vec2(panel_w, panel_h));

    // The actual black panel colour with the draft transparency.
    desktop.rect_filled(
        panel,
        10.0,
        background_color(draft.overlay_transparency_percent),
    );
    desktop.rect_stroke(panel, 10.0, Stroke::new(1.0, BORDER), StrokeKind::Inside);
    let painter = desktop.with_clip_rect(panel);
    painter.text(
        pos2(panel.right() - 14.0, panel.top() + 13.0),
        Align2::RIGHT_CENTER,
        "PREVIEW",
        mono(8.0),
        MUTED,
    );
    let font_size = (draft.overlay_font_size * 0.55).clamp(15.0, 28.0);
    let font = FontId::new(font_size, bold_font_family());
    let left = panel.left() + 16.0;

    if both {
        let labels = draft.overlay_source_labels;
        let label_size = (font_size * 0.5).clamp(8.0, 11.0);
        let label_area = if labels { label_size + 6.0 } else { 0.0 };
        let block_h = (panel.height() - 16.0) / 2.0;
        let mut top = panel.top() + 8.0;
        for source in &sources {
            let color = preview_color(draft, *source);
            if labels {
                painter.text(
                    pos2(left, top + label_size * 0.5 + 1.0),
                    Align2::LEFT_CENTER,
                    source.label(),
                    mono(label_size),
                    color,
                );
            }
            let text = match (source, mode) {
                (AudioSource::Input, OverlayMode::Row) => "Voice becomes text,",
                (AudioSource::Output, OverlayMode::Row) => "instantly.",
                (AudioSource::Input, OverlayMode::Word) => "Voice",
                (AudioSource::Output, OverlayMode::Word) => "instantly.",
            };
            painter.text(
                pos2(left, top + label_area + (block_h - label_area) / 2.0),
                Align2::LEFT_CENTER,
                text,
                font.clone(),
                color,
            );
            top += block_h;
        }
    } else {
        let source = sources.first().copied().unwrap_or(AudioSource::Input);
        let color = preview_color(draft, source);
        match mode {
            OverlayMode::Row => {
                // Mirrors the overlay: an older row above the active bottom row.
                let top_center = panel.top() + 40.0;
                let step = (font_size * 1.18).max(24.0);
                painter.text(
                    pos2(left, top_center),
                    Align2::LEFT_CENTER,
                    "Voice becomes text,",
                    font.clone(),
                    color,
                );
                painter.text(
                    pos2(left, top_center + step),
                    Align2::LEFT_CENTER,
                    "instantly.",
                    font,
                    color,
                );
            }
            OverlayMode::Word => {
                painter.text(
                    pos2(left, panel.center().y),
                    Align2::LEFT_CENTER,
                    "instantly.",
                    font,
                    color,
                );
            }
        }
    }
}

fn changed(response: egui::Response, dirty: &mut bool) -> egui::Response {
    if response.changed() {
        *dirty = true;
    }
    response
}

enum Captured {
    Binding(String),
    Cancel,
}

fn capture_hotkey(ui: &egui::Ui) -> Option<Captured> {
    if !ui.ctx().input(|input| input.focused) {
        return None;
    }
    let events = ui.ctx().input(|input| input.events.clone());
    for event in events {
        if let egui::Event::Key {
            key,
            pressed: true,
            modifiers,
            ..
        } = event
        {
            if is_modifier(key) {
                continue;
            }
            if key == egui::Key::Escape && !modifiers.any() {
                return Some(Captured::Cancel);
            }
            let Some(name) = egui_key_name(key) else {
                continue;
            };
            let mut parts = Vec::new();
            if modifiers.ctrl {
                parts.push("Ctrl".to_string());
            }
            if modifiers.alt {
                parts.push("Alt".to_string());
            }
            if modifiers.shift {
                parts.push("Shift".to_string());
            }
            if modifiers.mac_cmd {
                parts.push("Win".to_string());
            }
            if parts.is_empty() {
                continue;
            }
            parts.push(name);
            return Some(Captured::Binding(parts.join("+")));
        }
    }
    None
}

fn is_modifier(key: egui::Key) -> bool {
    matches!(
        key,
        egui::Key::ShiftLeft
            | egui::Key::ShiftRight
            | egui::Key::ControlLeft
            | egui::Key::ControlRight
            | egui::Key::AltLeft
            | egui::Key::AltRight
            | egui::Key::SuperLeft
            | egui::Key::SuperRight
    )
}

fn egui_key_name(key: egui::Key) -> Option<String> {
    let raw = format!("{key:?}");
    if raw.len() == 1 && raw.chars().all(|ch| ch.is_ascii_alphabetic()) {
        return Some(raw);
    }
    if let Some(digit) = raw.strip_prefix("Num")
        && digit.len() == 1
        && digit.chars().all(|ch| ch.is_ascii_digit())
    {
        return Some(digit.to_string());
    }
    if raw.starts_with('F') && raw[1..].chars().all(|ch| ch.is_ascii_digit()) {
        return Some(raw);
    }
    match raw.as_str() {
        "Space" => Some("Space".to_string()),
        "Tab" => Some("Tab".to_string()),
        "Enter" => Some("Enter".to_string()),
        "ArrowUp" => Some("Up".to_string()),
        "ArrowDown" => Some("Down".to_string()),
        "ArrowLeft" => Some("Left".to_string()),
        "ArrowRight" => Some("Right".to_string()),
        "PageUp" => Some("PageUp".to_string()),
        "PageDown" => Some("PageDown".to_string()),
        "Home" => Some("Home".to_string()),
        "End" => Some("End".to_string()),
        "Insert" => Some("Insert".to_string()),
        "Delete" => Some("Delete".to_string()),
        "Backspace" => Some("Backspace".to_string()),
        _ => None,
    }
}
