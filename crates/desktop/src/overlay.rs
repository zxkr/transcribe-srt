//! Always-on-top, click-through subtitle overlay. It paints a rounded black
//! semi-transparent panel with the caption text on top, and is fully
//! transparent whenever no caption text is visible.

use std::fs;
use std::sync::Arc;

use eframe::egui;
use egui::{Align2, Color32, FontData, FontDefinitions, FontFamily, FontId};

use crate::config::{AudioSource, OverlayMode};
use crate::messages::UiState;
use crate::subtitle::{
    DEFAULT_INPUT_TEXT_COLOR, DEFAULT_OUTPUT_TEXT_COLOR, OverlayLinger, RowCaption, WordCaption,
    parse_hex_color, preview_words,
};

const OVERLAY_TITLE: &str = "transcribe-srt-overlay";
const BOLD_FAMILY: &str = "overlay-bold";
/// Fixed inner padding between the panel edges and its text content.
const OVERLAY_PADDING: f32 = 20.0;

fn overlay_font_family() -> FontFamily {
    FontFamily::Name(BOLD_FAMILY.into())
}

/// Bold display family (Segoe UI Bold on Windows) used by the overlay and by
/// settings headings/preview. Falls back to the regular UI font.
pub fn bold_font_family() -> FontFamily {
    overlay_font_family()
}

pub fn install_fonts(ctx: &egui::Context) {
    let mut definitions = FontDefinitions::default();
    let regular = system_font_candidates()
        .into_iter()
        .find_map(|path| fs::read(&path).ok());
    let bold = bold_font_candidates()
        .into_iter()
        .find_map(|path| fs::read(&path).ok())
        .or_else(|| regular.clone());
    let mono = console_font_candidates()
        .into_iter()
        .find_map(|path| fs::read(&path).ok())
        .or_else(|| regular.clone());

    if let Some(bytes) = regular {
        definitions.font_data.insert(
            "ui-regular".to_string(),
            Arc::new(FontData::from_owned(bytes)),
        );
        for family in [FontFamily::Proportional, FontFamily::Monospace] {
            if let Some(list) = definitions.families.get_mut(&family) {
                list.insert(0, "ui-regular".to_string());
            }
        }
    }
    if let Some(bytes) = mono {
        definitions
            .font_data
            .insert("ui-mono".to_string(), Arc::new(FontData::from_owned(bytes)));
        // Consolas (or DejaVu Sans Mono) first, with the UI font as fallback
        // for glyphs the console face does not cover.
        if let Some(list) = definitions.families.get_mut(&FontFamily::Monospace) {
            list.insert(0, "ui-mono".to_string());
        }
    }
    if let Some(bytes) = bold {
        definitions
            .font_data
            .insert("ui-bold".to_string(), Arc::new(FontData::from_owned(bytes)));
        let mut list = definitions
            .families
            .get(&FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();
        list.insert(0, "ui-bold".to_string());
        definitions.families.insert(overlay_font_family(), list);
    }

    ctx.set_fonts(definitions);
}

/// Black background colour for the overlay. `transparency_percent` is how
/// transparent the panel is: `0` is solid black, `100` is invisible.
pub fn background_color(transparency_percent: u8) -> Color32 {
    let opacity = u32::from(100 - transparency_percent.min(100));
    let alpha = ((opacity * 255 + 50) / 100) as u8;
    Color32::from_rgba_unmultiplied(0, 0, 0, alpha)
}

fn console_font_candidates() -> Vec<std::path::PathBuf> {
    #[cfg(windows)]
    {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
        let fonts = std::path::PathBuf::from(windir).join("Fonts");
        return vec![
            fonts.join("consola.ttf"),
            fonts.join("lucon.ttf"),
            fonts.join("cour.ttf"),
        ];
    }
    #[cfg(not(windows))]
    {
        vec![
            std::path::PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
            std::path::PathBuf::from("/System/Library/Fonts/Menlo.ttc"),
        ]
    }
}

fn system_font_candidates() -> Vec<std::path::PathBuf> {
    #[cfg(windows)]
    {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
        let fonts = std::path::PathBuf::from(windir).join("Fonts");
        return vec![
            fonts.join("segoeui.ttf"),
            fonts.join("arial.ttf"),
            fonts.join("calibri.ttf"),
        ];
    }
    #[cfg(not(windows))]
    {
        vec![
            std::path::PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            std::path::PathBuf::from("/System/Library/Fonts/Supplemental/Arial.ttf"),
        ]
    }
}

fn bold_font_candidates() -> Vec<std::path::PathBuf> {
    #[cfg(windows)]
    {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
        let fonts = std::path::PathBuf::from(windir).join("Fonts");
        return vec![
            fonts.join("segoeuib.ttf"),
            fonts.join("arialbd.ttf"),
            fonts.join("calibrib.ttf"),
        ];
    }
    #[cfg(not(windows))]
    {
        vec![
            std::path::PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            std::path::PathBuf::from("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        ]
    }
}

/// Native overlay window lifecycle. The vendored `egui-winit` patch cloaks the
/// freshly created transparent window through DWM before the first composited
/// frame; the first pass removes its chrome and paints the black panel, and
/// the next pass uncloaks it.
#[derive(Debug, Default)]
pub struct OverlayWindowState {
    first_pass_done: bool,
    uncloaked: bool,
}

impl OverlayWindowState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn is_shown(&self) -> bool {
        self.uncloaked
    }
}

/// Caption and timeout state for one source block on the overlay.
#[derive(Debug, Default)]
pub struct CaptionBlockState {
    pub row: RowCaption,
    pub word: WordCaption,
    pub linger: OverlayLinger,
}

impl CaptionBlockState {
    fn reset(&mut self) {
        self.row.reset();
        self.word.reset();
        self.linger.reset();
    }
}

struct BlockPlan {
    source: AudioSource,
    words: Vec<String>,
    display_start: usize,
    visible: bool,
}

/// Paints the overlay: a rounded black semi-transparent panel with caption text
/// on top while text is visible, and a fully transparent window whenever there
/// is no text to show (idle, silence or after the inactivity timeout). Each
/// enabled source has its own labelled, colour-coded caption block. Returns
/// `true` when more hidden-root
/// passes are needed (the uncloak pass, active session, timeout countdown, or
/// burst-paced words still queued); `false` lets the caller stop requesting
/// `RequestPaintWhileHidden`.
pub fn show(
    ctx: &egui::Context,
    state: &UiState,
    blocks: &mut [CaptionBlockState; 2],
    window: &mut OverlayWindowState,
) -> bool {
    if !state.config.show_overlay {
        for block in blocks.iter_mut() {
            block.reset();
        }
        window.reset();
        return false;
    }

    let active = state.phase.is_active();
    let now = ctx.input(|input| input.time);
    let mode = state.config.overlay_mode;
    let enabled = state.config.enabled_sources();
    let timeout = state.config.overlay_timeout_secs;
    for source in AudioSource::ALL {
        if !enabled.contains(&source) {
            blocks[source.index()].reset();
        }
    }

    let mut plans = Vec::new();
    let mut any_visible = false;
    for source in &enabled {
        let block = &mut blocks[source.index()];
        let captions = &state.sources[source.index()];
        let ending_session = !active && block.linger.was_active();
        // Completed words are the planned text; the live in-progress word is
        // appended as a preview. While idle only committed text is shown so a
        // stale preview can never outlive the session.
        let words = if active {
            preview_words(&captions.committed, &captions.live)
        } else {
            preview_words(&captions.committed, "")
        };
        let decision = block.linger.visible(active, &words, now, timeout);
        let visible = decision.visible;
        any_visible |= visible;

        if visible {
            if decision.reset {
                block.row.reset();
                block.word.restart();
            }
            if mode == OverlayMode::Word {
                block.row.reset();
                if !active {
                    // Linger on the last committed word; drop any burst queue.
                    block.word.settle_on(&words);
                }
            } else {
                block.word.reset();
                if ending_session {
                    // Rebuild the two rows from committed words only.
                    block.row.reset();
                }
            }
        } else {
            block.row.reset();
            block.word.reset();
        }

        // After a mid-session timeout only new or changed words are shown.
        let display_start = if !visible {
            0
        } else if active {
            block.linger.skip_words().min(words.len())
        } else {
            0
        };
        plans.push(BlockPlan {
            source: *source,
            words,
            display_start,
            visible,
        });
    }

    let monitor = ctx
        .input(|input| input.viewport().monitor_size)
        .unwrap_or_else(|| egui::vec2(1920.0, 1080.0));
    let width = (monitor.x * f32::from(state.config.overlay_width_percent) / 100.0)
        .clamp(200.0, monitor.x.max(200.0));
    let font_size = state.config.overlay_font_size;
    // Center-to-center distance between caption rows and single-line height.
    let line_height = (font_size * 1.18).max(36.0);
    let show_labels = enabled.len() > 1 && state.config.overlay_source_labels;
    let label_size = (font_size * 0.38).clamp(10.0, 16.0);
    let label_area = if show_labels { label_size + 8.0 } else { 0.0 };
    let content_height = match mode {
        OverlayMode::Row => line_height * 2.0,
        OverlayMode::Word => line_height,
    };
    let block_height = label_area + content_height;
    let block_gap = if enabled.len() > 1 { 6.0 } else { 0.0 };
    let height = OVERLAY_PADDING * 2.0
        + block_height * enabled.len() as f32
        + block_gap * enabled.len().saturating_sub(1) as f32;
    let x = (monitor.x - width).max(0.0) * f32::from(state.config.overlay_x_percent) / 100.0;
    let y = (monitor.y - height).max(0.0) * f32::from(state.config.overlay_y_percent) / 100.0;

    let builder = egui::ViewportBuilder::default()
        .with_title(OVERLAY_TITLE)
        .with_decorations(false)
        .with_transparent(true)
        .with_has_shadow(false)
        .with_always_on_top()
        .with_mouse_passthrough(true)
        .with_taskbar(false)
        .with_active(false)
        .with_resizable(false)
        .with_inner_size([width, height])
        .with_position([x, y]);

    let colors: Vec<Color32> = enabled
        .iter()
        .map(|source| {
            let fallback = match source {
                AudioSource::Input => DEFAULT_INPUT_TEXT_COLOR,
                AudioSource::Output => DEFAULT_OUTPUT_TEXT_COLOR,
            };
            parse_hex_color(state.config.source_color(*source))
                .or_else(|| parse_hex_color(fallback))
                .unwrap_or_else(|| parse_hex_color(DEFAULT_INPUT_TEXT_COLOR).expect("valid"))
        })
        .collect();
    let background = background_color(state.config.overlay_transparency_percent);

    let first_pass = !window.first_pass_done;
    let uncloak_pass = window.first_pass_done && !window.uncloaked;
    ctx.show_viewport_immediate(
        egui::ViewportId::from_hash_of("transcribe-srt-subtitles-overlay"),
        builder,
        |ui, _class| {
            crate::platform::remove_window_chrome(OVERLAY_TITLE);
            if uncloak_pass {
                crate::platform::set_window_cloaked(OVERLAY_TITLE, false);
            }
            ui.ctx()
                .send_viewport_cmd(egui::ViewportCommand::Transparent(true));

            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ui, |ui| {
                    let rect = ui.max_rect();
                    let painter = ui.painter().with_clip_rect(rect);
                    // Fully transparent while there is no text to show; draw
                    // the configured dark panel only when captions are visible.
                    if !any_visible {
                        return;
                    }
                    painter.rect_filled(rect, 10.0, background);

                    let paint_ctx = ui.ctx().clone();
                    let font = FontId::new(font_size, overlay_font_family());
                    let label_font = FontId::new(label_size, overlay_font_family());
                    let left = rect.left() + OVERLAY_PADDING;
                    let content_width = (rect.width() - 2.0 * OVERLAY_PADDING).max(0.0);
                    let mut block_top = rect.top() + OVERLAY_PADDING;
                    for (index, plan) in plans.iter().enumerate() {
                        let color = colors[index];
                        let block = &mut blocks[plan.source.index()];
                        let display_words: &[String] = if plan.visible {
                            &plan.words[plan.display_start..]
                        } else {
                            &[]
                        };
                        let complete_count = display_words.len();
                        if plan.visible && show_labels {
                            painter.text(
                                egui::pos2(left, block_top + label_size * 0.5 + 2.0),
                                Align2::LEFT_CENTER,
                                plan.source.label(),
                                label_font.clone(),
                                color,
                            );
                        }
                        let content_top = block_top + label_area;
                        if plan.visible {
                            let measure = |text: &str| {
                                paint_ctx.fonts_mut(|fonts| {
                                    fonts
                                        .layout_no_wrap(text.to_owned(), font.clone(), color)
                                        .size()
                                        .x
                                })
                            };
                            match mode {
                                OverlayMode::Row => {
                                    let (top, bottom) = block.row.update(
                                        display_words,
                                        complete_count,
                                        content_width,
                                        font_size,
                                        measure,
                                    );
                                    let top_center = content_top + line_height / 2.0;
                                    if !top.is_empty() {
                                        painter.text(
                                            egui::pos2(left, top_center),
                                            Align2::LEFT_CENTER,
                                            &top,
                                            font.clone(),
                                            color,
                                        );
                                    }
                                    if !bottom.is_empty() {
                                        painter.text(
                                            egui::pos2(left, top_center + line_height),
                                            Align2::LEFT_CENTER,
                                            &bottom,
                                            font.clone(),
                                            color,
                                        );
                                    }
                                }
                                OverlayMode::Word => {
                                    let text =
                                        block.word.update(display_words, complete_count, now, 0.24);
                                    if !text.is_empty() {
                                        painter.text(
                                            egui::pos2(left, content_top + line_height / 2.0),
                                            Align2::LEFT_CENTER,
                                            &text,
                                            font.clone(),
                                            color,
                                        );
                                    }
                                }
                            }
                        }
                        block_top += block_height + block_gap;
                    }
                });
        },
    );

    if first_pass {
        window.first_pass_done = true;
    } else if uncloak_pass {
        window.uncloaked = true;
    }

    let queued_words = mode == OverlayMode::Word
        && plans
            .iter()
            .any(|plan| plan.visible && blocks[plan.source.index()].word.has_pending());
    // Keep the hidden root painting until the uncloak pass finishes, while the
    // session is live, while a timeout is counting down, or while one-word
    // mode still has queued words to show.
    first_pass || uncloak_pass || active || (any_visible && (timeout > 0 || queued_words))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_alpha_matches_transparency_percent() {
        assert_eq!(background_color(0).a(), 255);
        assert_eq!(background_color(35).a(), 166);
        assert_eq!(background_color(50).a(), 128);
        assert_eq!(background_color(100).a(), 0);
        assert_eq!(background_color(150).a(), 0);
        let background = background_color(0);
        assert_eq!((background.r(), background.g(), background.b()), (0, 0, 0));
    }
}
