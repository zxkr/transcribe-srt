//! Text insertion into the foreground window using Unicode `SendInput`.
//!
//! `KEYEVENTF_UNICODE` bypasses the keyboard layout, so Cyrillic and mixed
//! Russian/English text arrive as-is. The clipboard is never read or written.
//!
//! In word-stream mode a word is typed once, after the model has moved past it
//! (the next word or punctuation starts), so unstable partial hypotheses never
//! cause backspaces. The separator space is always sent together with the word
//! that follows it.

use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use asr_core::streaming::text::append_segment;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use enigo::{Direction, Enigo, Key, Keyboard, Settings};
use unicode_segmentation::UnicodeSegmentation;

use crate::config::TypingMode;
use crate::messages::{ControllerMsg, WorkerEvent};
use crate::platform;

#[derive(Debug, Clone)]
pub enum TypeCommand {
    StartSession {
        enabled: bool,
    },
    /// Full text the target window should contain for this session. The
    /// controller plans it once and publishes the same text to the overlay.
    Desired(String),
    EndSession,
    SetEnabled(bool),
    Shutdown,
}

pub fn spawn_typer(
    commands: Receiver<TypeCommand>,
    controller: Sender<ControllerMsg>,
) -> anyhow::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("voice-typing".to_string())
        .spawn(move || run(commands, controller))
        .map_err(|error| anyhow::anyhow!("could not spawn typing thread: {error}"))
}

fn run(commands: Receiver<TypeCommand>, controller: Sender<ControllerMsg>) {
    let mut enigo = match Enigo::new(&Settings::default()) {
        Ok(enigo) => enigo,
        Err(error) => {
            let _ = controller.send(ControllerMsg::Event(WorkerEvent::TypingError(format!(
                "keyboard automation is unavailable: {error}"
            ))));
            return;
        }
    };
    let mut session = Session::default();

    loop {
        // While text is held because the target window is not focused, check
        // periodically so it is inserted as soon as focus returns.
        let command = if session.has_pending() {
            match commands.recv_timeout(Duration::from_millis(100)) {
                Ok(command) => Some(command),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match commands.recv() {
                Ok(command) => Some(command),
                Err(_) => break,
            }
        };

        match command {
            Some(TypeCommand::StartSession { enabled }) => session.start(enabled),
            Some(TypeCommand::Desired(text)) => session.set_desired(text),
            Some(TypeCommand::EndSession) => session.end(),
            Some(TypeCommand::SetEnabled(enabled)) => session.set_enabled(enabled),
            Some(TypeCommand::Shutdown) => break,
            None => {}
        }

        if let Err(error) = session.flush_pending(&mut enigo) {
            report(&controller, error);
        }
    }
}

fn report(controller: &Sender<ControllerMsg>, error: anyhow::Error) {
    tracing::warn!("typing failed: {error:#}");
    let _ = controller.send(ControllerMsg::Event(WorkerEvent::TypingError(format!(
        "{error:#}"
    ))));
}

/// Pure text planner. Only completed words are promoted; the word still being
/// spoken (the last token of a partial) waits until the next word starts or
/// the segment is finalized. Finished words are never revised.
///
/// The controller owns the planner so the overlay and the typer consume the
/// exact same completed text; the overlay additionally previews the live
/// in-progress word (`live`) without typing it.
#[derive(Debug, Default)]
pub(crate) struct Planner {
    mode: TypingMode,
    frozen: String,
    /// Words of the active model segment already promoted into `frozen`.
    segment_frozen: String,
}

impl Planner {
    pub(crate) fn start(&mut self, mode: TypingMode) {
        self.mode = mode;
        self.frozen.clear();
        self.segment_frozen.clear();
    }

    /// Full text the target should contain for this session.
    pub(crate) fn desired(&self) -> &str {
        &self.frozen
    }

    /// Part of the current model hypothesis that has not been promoted into
    /// `desired()` yet: the word currently being spoken. Shown on the overlay
    /// as a live preview; it is not typed until it becomes a completed word.
    pub(crate) fn live<'a>(&self, text: &'a str) -> &'a str {
        let text = text.trim();
        if text.is_empty() {
            return "";
        }
        if self.segment_frozen.is_empty() {
            return text;
        }
        if let Some(rest) = text.strip_prefix(&self.segment_frozen) {
            return rest.trim_start();
        }
        // The model revised words that are already frozen. The promoted text
        // stays unchanged; preview only the model's latest tail token.
        text.split_whitespace().last().unwrap_or("")
    }

    pub(crate) fn partial(&mut self, text: &str) {
        if self.mode != TypingMode::WordStream {
            return;
        }
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        let stable = stable_prefix(text);
        if stable.is_empty() {
            return;
        }
        // If the model rewrites words that are already frozen, ignore that
        // update: finished text is never changed.
        if !self.segment_frozen.is_empty() && !stable.starts_with(&self.segment_frozen) {
            return;
        }
        if stable.len() > self.segment_frozen.len() {
            let extension = stable[self.segment_frozen.len()..].trim();
            if !extension.is_empty() {
                self.extend(extension);
                self.segment_frozen = stable.to_string();
            }
        }
    }

    pub(crate) fn commit(&mut self, text: &str) {
        let segment = text.trim();
        if segment.is_empty() {
            return;
        }
        if self.mode == TypingMode::Finalized {
            self.extend(segment);
            return;
        }

        let extension = if segment.starts_with(&self.segment_frozen) {
            segment[self.segment_frozen.len()..].trim().to_string()
        } else {
            fallback_extension(&self.segment_frozen, segment)
        };
        if !extension.is_empty() {
            self.extend(&extension);
        }
        self.segment_frozen.clear();
    }

    fn extend(&mut self, extension: &str) {
        let chunk = append_segment(&self.frozen, extension);
        if chunk.is_empty() {
            return;
        }
        self.frozen.push_str(&chunk);
    }
}

/// Everything before the last whitespace: complete words that the model has
/// already moved past.
fn stable_prefix(text: &str) -> &str {
    let text = text.trim();
    match text.rfind(char::is_whitespace) {
        Some(index) => text[..index].trim_end(),
        None => "",
    }
}

/// Used when the final segment disagrees with the words already frozen. The
/// frozen text is never deleted; recover only words (or trailing punctuation)
/// that extend what is already there.
fn fallback_extension(typed: &str, segment: &str) -> String {
    let typed_words: Vec<&str> = typed.split_whitespace().collect();
    let final_words: Vec<&str> = segment.split_whitespace().collect();
    if final_words.len() > typed_words.len() {
        return final_words[typed_words.len()..].join(" ");
    }
    if final_words.len() == typed_words.len()
        && let (Some(final_last), Some(typed_last)) = (final_words.last(), typed_words.last())
    {
        if final_last.starts_with(typed_last) {
            // Same word; only new trailing punctuation remains.
            return final_last[typed_last.len()..].to_string();
        }
        if !typed_last.starts_with(final_last) {
            // The model replaced the last frozen word; still insert the new
            // one so the end of the phrase is not lost.
            return final_last.to_string();
        }
    }
    String::new()
}

#[derive(Default)]
struct Session {
    enabled: bool,
    /// Text the controller has planned for the target window. This is also
    /// what the overlay displays, so both always show the same words.
    desired: String,
    /// Text this session has inserted into the target window. Planned text may
    /// run ahead of it while focus is elsewhere.
    typed: String,
    /// Captured lazily on the first insert; a new session resets it so the
    /// window the user focuses next becomes the target.
    target_window: Option<isize>,
    logged_wait: bool,
}

impl Session {
    fn start(&mut self, enabled: bool) {
        self.desired.clear();
        self.typed.clear();
        self.enabled = enabled;
        self.target_window = None;
        self.logged_wait = false;
    }

    fn end(&mut self) {
        self.desired.clear();
        self.typed.clear();
    }

    fn set_enabled(&mut self, enabled: bool) {
        if enabled && !self.enabled {
            // Do not replay text planned while typing was disabled.
            self.typed = self.desired.clone();
        }
        self.enabled = enabled;
    }

    fn has_pending(&self) -> bool {
        self.enabled && self.desired != self.typed
    }

    fn set_desired(&mut self, text: String) {
        self.desired = text;
    }

    /// Bring the target window's text up to the planned text. The common
    /// prefix is kept, so backspaces can only affect the tail. If focus is
    /// elsewhere, nothing is sent and the difference is applied when the
    /// target is foreground again.
    fn flush_pending(&mut self, enigo: &mut Enigo) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if self.desired == self.typed {
            return Ok(());
        }
        let desired = self.desired.clone();

        let foreground = platform::foreground_window();
        if foreground != 0 {
            if platform::is_own_process_window(foreground) {
                if !self.logged_wait {
                    self.logged_wait = true;
                    tracing::info!("typing waiting: foreground {foreground} is this app");
                }
                return Ok(());
            }
            match self.target_window {
                None => self.target_window = Some(foreground),
                Some(target) if target != foreground => {
                    if !self.logged_wait {
                        self.logged_wait = true;
                        tracing::info!(
                            "typing waiting: foreground {foreground}, target {target} is not focused"
                        );
                    }
                    return Ok(());
                }
                Some(_) => {}
            }
        }

        let (backspaces, insert) = diff_graphemes(&self.typed, &desired);
        for _ in 0..backspaces {
            enigo
                .key(Key::Backspace, Direction::Click)
                .context("could not send Backspace")?;
        }
        if backspaces > 0 || !insert.is_empty() {
            tracing::info!(
                "insert: backspaces={backspaces} text={insert:?} target={:?}",
                self.target_window
            );
        }
        if !insert.is_empty() {
            insert_text(enigo, &insert)?;
        }
        self.typed = desired;
        Ok(())
    }
}

/// Common prefix is kept; the rest of `old` is replaced by the rest of `new`.
/// Returns (backspaces, text to type).
fn diff_graphemes(old: &str, new: &str) -> (usize, String) {
    let old_graphemes: Vec<&str> = old.graphemes(true).collect();
    let new_graphemes: Vec<&str> = new.graphemes(true).collect();
    let common = old_graphemes
        .iter()
        .zip(new_graphemes.iter())
        .take_while(|(a, b)| a == b)
        .count();
    (
        old_graphemes.len().saturating_sub(common),
        new_graphemes[common..].concat(),
    )
}

/// Type `text` one whole word at a time. Each call carries the whitespace
/// before its word, never a lone space, and words are not batched together.
fn insert_text(enigo: &mut Enigo, text: &str) -> Result<()> {
    let runs = insertion_runs(text);
    for (index, run) in runs.iter().enumerate() {
        enigo
            .text(run)
            .map_err(|error| anyhow!("could not type text: {error}"))
            .with_context(|| format!("could not type {run:?}"))?;
        if index + 1 < runs.len() {
            // Give the target application a moment to finish the word before
            // the next one, which keeps word boundaries stable.
            thread::sleep(Duration::from_millis(15));
        }
    }
    Ok(())
}

/// Split text into whole-word runs, each carrying the whitespace before it.
fn insertion_runs(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }

    let mut units: Vec<String> = Vec::new();
    let mut unit_start = 0;
    let mut in_word = false;
    for (index, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if in_word {
                units.push(text[unit_start..index].to_string());
                unit_start = index;
                in_word = false;
            }
        } else {
            in_word = true;
        }
    }
    if unit_start < text.len() {
        if in_word {
            units.push(text[unit_start..].to_string());
        } else if let Some(last) = units.last_mut() {
            // Trailing whitespace belongs to the word before it.
            last.push_str(&text[unit_start..]);
        }
    }
    if units.is_empty() {
        units.push(text.to_string());
    }
    units
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TypingMode;

    fn word_stream() -> Planner {
        let mut planner = Planner::default();
        planner.start(TypingMode::WordStream);
        planner
    }

    fn apply_diff(old: &str, new: &str) -> String {
        let (backspaces, insert) = diff_graphemes(old, new);
        let mut graphemes: Vec<&str> = old.graphemes(true).collect();
        graphemes.truncate(graphemes.len().saturating_sub(backspaces));
        format!("{}{insert}", graphemes.concat())
    }

    #[test]
    fn stable_prefix_excludes_the_current_word() {
        assert_eq!(stable_prefix("hello"), "");
        assert_eq!(stable_prefix("hello "), "");
        assert_eq!(stable_prefix("hello w"), "hello");
        assert_eq!(stable_prefix("hello, world"), "hello,");
    }

    #[test]
    fn only_completed_words_are_typed() {
        let mut planner = word_stream();
        planner.partial("hello");
        assert_eq!(planner.desired(), "");
        planner.partial("hello w");
        assert_eq!(planner.desired(), "hello");
        planner.partial("hello world");
        assert_eq!(planner.desired(), "hello");
        planner.partial("hello world a");
        assert_eq!(planner.desired(), "hello world");
        planner.partial("hello world and");
        assert_eq!(planner.desired(), "hello world");
    }

    #[test]
    fn several_completed_words_arrive_whole() {
        let mut planner = word_stream();
        planner.partial("one two three fo");
        assert_eq!(planner.desired(), "one two three");
        planner.partial("one two three four five s");
        assert_eq!(planner.desired(), "one two three four five");
    }

    #[test]
    fn revising_the_current_word_changes_nothing_typed() {
        let mut planner = word_stream();
        planner.partial("hello w");
        assert_eq!(planner.desired(), "hello");
        planner.partial("hello wro");
        planner.partial("hello really");
        planner.partial("hello w");
        assert_eq!(planner.desired(), "hello");
    }

    #[test]
    fn commit_finishes_the_last_word_and_resets_the_segment() {
        let mut planner = word_stream();
        planner.partial("hello wro");
        planner.commit("hello world");
        assert_eq!(planner.desired(), "hello world");
        planner.partial("and a");
        assert_eq!(planner.desired(), "hello world and");
        planner.commit("and are");
        assert_eq!(planner.desired(), "hello world and are");
    }

    #[test]
    fn punctuation_attaches_to_the_word() {
        let mut planner = word_stream();
        planner.partial("hello");
        planner.partial("hello, w");
        assert_eq!(planner.desired(), "hello,");
        planner.commit("hello, world.");
        assert_eq!(planner.desired(), "hello, world.");
    }

    #[test]
    fn a_revision_behind_completed_words_is_ignored() {
        let mut planner = word_stream();
        planner.partial("hello world and a");
        let frozen = planner.desired().to_string();
        planner.partial("hello, word when a");
        assert_eq!(planner.desired(), frozen);
    }

    #[test]
    fn live_word_previews_only_the_unpromoted_tail() {
        let mut planner = word_stream();
        assert_eq!(planner.live("Morning"), "Morning");
        planner.partial("Morning");
        assert_eq!(planner.desired(), "");
        assert_eq!(planner.live("Morning"), "Morning");
        planner.partial("Morning at");
        assert_eq!(planner.desired(), "Morning");
        assert_eq!(planner.live("Morning at"), "at");
        planner.partial("Morning at home");
        assert_eq!(planner.desired(), "Morning at");
        assert_eq!(planner.live("Morning at home"), "home");
        // A revision behind frozen words does not change promoted text; the
        // preview shows only the model's latest tail token.
        planner.partial("Morning, at home");
        assert_eq!(planner.desired(), "Morning at");
        assert_eq!(planner.live("Morning, at home"), "home");
        planner.commit("Morning at home");
        assert_eq!(planner.desired(), "Morning at home");
        assert_eq!(planner.live(""), "");
    }

    #[test]
    fn a_replaced_last_word_is_still_finished_on_commit() {
        let mut planner = word_stream();
        planner.partial("hello wro");
        planner.commit("hello, world.");
        assert_eq!(planner.desired(), "hello, world.");
    }

    #[test]
    fn punctuation_of_the_next_segment_joins_the_planned_text() {
        let mut planner = word_stream();
        planner.partial("One, two, three");
        assert_eq!(planner.desired(), "One, two,");
        // A pause commits the segment; the overlay and typer now both have
        // "three" even if the next segment starts with punctuation.
        planner.commit("One, two, three");
        assert_eq!(planner.desired(), "One, two, three");
        planner.partial(".");
        assert_eq!(planner.desired(), "One, two, three");
        planner.partial(". next");
        assert_eq!(planner.desired(), "One, two, three.");
    }

    #[test]
    fn finalized_mode_types_only_whole_segments() {
        let mut planner = Planner::default();
        planner.start(TypingMode::Finalized);
        planner.partial("hello w");
        assert_eq!(planner.desired(), "");
        planner.commit("hello world");
        assert_eq!(planner.desired(), "hello world");
        planner.commit("and are");
        assert_eq!(planner.desired(), "hello world and are");
    }

    #[test]
    fn real_partial_stream_types_the_full_sentence() {
        let partials = [
            "Well,",
            "Well, w",
            "Well, really",
            "Well, really it",
            "Well, really it w",
            "Well, really it work",
            "Well, really it works",
            "Well, really it works reall",
            "Well, really it works really too",
            "Well, really it works really well.",
        ];
        let final_text = "Well, really it works really well.";
        let mut planner = word_stream();
        let mut typed = String::new();
        for partial in partials {
            planner.partial(partial);
            typed = apply_diff(&typed, &planner.desired());
        }
        planner.commit(final_text);
        typed = apply_diff(&typed, &planner.desired());
        assert_eq!(typed, final_text);
    }

    #[test]
    fn each_word_is_inserted_separately_with_its_space() {
        assert_eq!(
            insertion_runs(" hello world"),
            vec![" hello".to_string(), " world".to_string()]
        );
        assert_eq!(
            insertion_runs(" hello world and"),
            vec![
                " hello".to_string(),
                " world".to_string(),
                " and".to_string()
            ]
        );
        for run in insertion_runs("aaa bbb ccc") {
            assert!(!run.trim().is_empty());
            assert!(!run.starts_with(' ') || !run.trim().is_empty());
        }
    }

    #[test]
    fn trailing_whitespace_stays_attached() {
        assert_eq!(insertion_runs("hello "), vec!["hello ".to_string()]);
    }
}
