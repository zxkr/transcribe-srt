//! Pure caption selection and colour helpers for the subtitle overlay.

use asr_core::streaming::text::append_segment;
use eframe::egui::Color32;

pub const DEFAULT_INPUT_TEXT_COLOR: &str = "#FFD400";
pub const DEFAULT_OUTPUT_TEXT_COLOR: &str = "#FF5A5A";

/// Parse `#RRGGBB` or `#RRGGBBAA` (the leading `#` is optional).
pub fn parse_hex_color(text: &str) -> Option<Color32> {
    let hex = text.trim().strip_prefix('#').unwrap_or(text.trim());
    if !hex.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return None;
    }
    match hex.len() {
        6 => {
            let value = u32::from_str_radix(hex, 16).ok()?;
            Some(Color32::from_rgb(
                ((value >> 16) & 0xff) as u8,
                ((value >> 8) & 0xff) as u8,
                (value & 0xff) as u8,
            ))
        }
        8 => {
            let value = u32::from_str_radix(hex, 16).ok()?;
            Some(Color32::from_rgba_unmultiplied(
                ((value >> 24) & 0xff) as u8,
                ((value >> 16) & 0xff) as u8,
                ((value >> 8) & 0xff) as u8,
                (value & 0xff) as u8,
            ))
        }
        _ => None,
    }
}

/// Validate and normalize a hex colour string without a round-trip through
/// premultiplied `Color32` (which would lose precision for translucent colours).
pub fn normalize_hex_color(text: &str) -> Option<String> {
    let hex = text.trim().strip_prefix('#').unwrap_or(text.trim());
    if matches!(hex.len(), 6 | 8) && hex.chars().all(|ch| ch.is_ascii_hexdigit()) {
        Some(format!("#{}", hex.to_ascii_uppercase()))
    } else {
        None
    }
}

pub fn format_hex_color(color: Color32) -> String {
    let [r, g, b, a] = color.to_srgba_unmultiplied();
    if a == 255 {
        format!("#{r:02X}{g:02X}{b:02X}")
    } else {
        format!("#{r:02X}{g:02X}{b:02X}{a:02X}")
    }
}

/// Words shown on the overlay: the planned complete text followed by the live
/// in-progress word (if any). The live word is not typed yet; when it becomes
/// complete it moves into `committed` and the shown text stays the same.
pub fn preview_words(committed: &str, live: &str) -> Vec<String> {
    let mut text = committed.trim().to_string();
    let chunk = append_segment(&text, live.trim());
    text.push_str(&chunk);
    text.split_whitespace().map(str::to_string).collect()
}

/// Two-row caption. The start (top) row fills left to right with complete
/// words; when the next word does not fit, the finished row stays on top and
/// the next row below starts with that whole word. When the lower row wraps
/// again, the oldest top row is dropped and the lower row moves up. Words are
/// never split.
#[derive(Debug, Default)]
pub struct RowCaption {
    /// Completed row shown above the active row once the first wrap happened.
    previous: String,
    /// Active row, filled left to right (top slot until the first wrap, then
    /// the bottom slot).
    current: String,
    consumed: usize,
    layout: Option<(u32, u32)>,
}

impl RowCaption {
    fn rows(&self) -> (String, String) {
        if self.previous.is_empty() {
            // Before the first wrap the active row is the start (top) row.
            (self.current.clone(), String::new())
        } else {
            (self.previous.clone(), self.current.clone())
        }
    }

    pub fn reset(&mut self) {
        self.previous.clear();
        self.current.clear();
        self.consumed = 0;
        self.layout = None;
    }

    /// Returns the rows to paint as `(top, bottom)`.
    pub fn update(
        &mut self,
        words: &[String],
        complete_count: usize,
        max_width: f32,
        font_size: f32,
        measure: impl Fn(&str) -> f32,
    ) -> (String, String) {
        let layout = (font_size.to_bits(), max_width.to_bits());
        match self.layout {
            None => {
                self.layout = Some(layout);
                self.previous.clear();
                self.current.clear();
                self.consumed = 0;
            }
            Some(previous) if previous != layout => {
                // Resized or restyled mid-session: start fresh rows with the
                // words that arrive from now on.
                self.layout = Some(layout);
                self.previous.clear();
                self.current.clear();
                self.consumed = complete_count.min(words.len());
                return (String::new(), String::new());
            }
            Some(_) => {}
        }

        let complete_end = complete_count.min(words.len());
        if complete_end < self.consumed {
            // A transient model revision can shorten the complete list. Keep
            // what is already on the rows and wait for the list to grow.
            return self.rows();
        }
        // The last consumed word can grow in place when punctuation attaches
        // to it (for example "snow" becomes "snow." while the next segment
        // starts). Keep the active row in sync with the planned text.
        if !self.current.is_empty()
            && self.consumed > 0
            && self.consumed <= words.len()
            && self.current.rsplit(' ').next() != Some(words[self.consumed - 1].as_str())
        {
            let latest = words[self.consumed - 1].clone();
            let multi_word = self.current.contains(' ');
            if let Some(space) = self.current.rfind(' ') {
                self.current.truncate(space + 1);
                self.current.push_str(&latest);
            } else {
                self.current = latest.clone();
            }
            if multi_word && measure(&self.current) > max_width {
                let prefix = self.current[..self.current.rfind(' ').unwrap_or(0)].to_string();
                self.previous = prefix;
                self.current = latest;
            }
        }
        if complete_end <= self.consumed {
            return self.rows();
        }
        for word in &words[self.consumed..complete_end] {
            if self.current.is_empty() {
                self.current = word.clone();
            } else {
                let candidate = format!("{} {}", self.current, word);
                if measure(&candidate) <= max_width {
                    self.current = candidate;
                } else {
                    self.previous = std::mem::take(&mut self.current);
                    self.current = word.clone();
                }
            }
            self.consumed += 1;
        }

        self.rows()
    }
}

/// Word-at-a-time caption. Complete words enter a queue and each is shown for
/// at least `dwell` seconds, so several words arriving in one update (fast
/// speech) are still displayed one after another instead of being skipped.
#[derive(Debug, Default)]
pub struct WordCaption {
    queue: std::collections::VecDeque<String>,
    consumed: usize,
    /// Last consumed word as last seen, to detect in-place growth.
    last_word: String,
    current: String,
    shown_at: f64,
    started: bool,
}

impl WordCaption {
    pub fn reset(&mut self) {
        self.queue.clear();
        self.consumed = 0;
        self.last_word.clear();
        self.current.clear();
        self.shown_at = 0.0;
        self.started = false;
    }

    /// True while burst-paced words are still waiting to be shown, so the
    /// overlay keeps repainting even when no timeout is set.
    pub fn has_pending(&self) -> bool {
        !self.queue.is_empty()
    }

    /// Drops any queued words and shows the last committed word. Used when a
    /// session ends so the lingering caption matches the typed text exactly.
    pub fn settle_on(&mut self, words: &[String]) {
        self.queue.clear();
        self.consumed = words.len();
        self.last_word = words.last().cloned().unwrap_or_default();
        self.current = self.last_word.clone();
        self.shown_at = 0.0;
        self.started = true;
    }

    /// Clears the caption but marks it started, so the next word arriving
    /// after a mid-session timeout is shown immediately instead of being
    /// treated as history to skip.
    pub fn restart(&mut self) {
        self.reset();
        self.started = true;
    }

    pub fn update(
        &mut self,
        words: &[String],
        complete_count: usize,
        now: f64,
        dwell: f64,
    ) -> String {
        let end = complete_count.min(words.len());
        if !self.started {
            self.started = true;
            if end > 0 {
                // Switched into word mode mid-session: only show new words.
                self.consumed = end;
                self.last_word = words[end - 1].clone();
                return String::new();
            }
        }

        // The last consumed word can grow in place when punctuation attaches
        // to it. Update the shown/queued copy so the word matches the input.
        if self.consumed > 0
            && self.consumed <= words.len()
            && words[self.consumed - 1] != self.last_word
        {
            let latest = words[self.consumed - 1].clone();
            if self.current == self.last_word && self.queue.is_empty() {
                self.current = latest;
            } else if self.queue.back() == Some(&self.last_word) {
                if let Some(back) = self.queue.back_mut() {
                    *back = latest;
                }
            }
        }

        let new_words = if end > self.consumed {
            let count = end - self.consumed;
            for word in &words[self.consumed..end] {
                self.queue.push_back(word.clone());
            }
            self.consumed = end;
            count
        } else {
            0
        };
        if self.consumed > 0 && self.consumed <= words.len() {
            self.last_word = words[self.consumed - 1].clone();
        }

        if self.current.is_empty() {
            if let Some(word) = self.queue.pop_front() {
                self.current = word;
                self.shown_at = now;
            }
        } else if !self.queue.is_empty() {
            if new_words == 1 && self.queue.len() == 1 {
                // A single new word is the current word now; do not hold the
                // previous one for an artificial dwell time.
                if let Some(word) = self.queue.pop_front() {
                    self.current = word;
                    self.shown_at = now;
                }
            } else if now - self.shown_at >= dwell {
                // Several words arrived together (fast speech): show each one
                // in turn so none are skipped.
                if let Some(word) = self.queue.pop_front() {
                    self.current = word;
                    self.shown_at = now;
                }
            }
        }
        self.current.clone()
    }
}

/// Outcome of an overlay visibility decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayDecision {
    pub visible: bool,
    /// The overlay becomes visible again after a hidden pass (first words of a
    /// session or speech resuming after a timeout); captions must start fresh.
    pub reset: bool,
}

impl OverlayDecision {
    fn hidden() -> Self {
        Self {
            visible: false,
            reset: false,
        }
    }
}

/// Decides whether the overlay is painted. `timeout_secs` is an inactivity
/// timeout counted from the last visible text change, both while dictation is
/// still running and after the session ends: when it expires the whole overlay
/// disappears. While a session is active, new or changed words make it appear
/// again, starting from the first word that was not on screen when it hid.
/// `timeout_secs == 0` keeps the caption on screen until the next session.
#[derive(Debug, Default)]
pub struct OverlayLinger {
    visible: bool,
    /// Dictation was active on the previous decision.
    session_active: bool,
    /// Time of the last visible text change; drives the inactivity timeout.
    last_change: Option<f64>,
    last_text: String,
    /// Words that were on screen when the timeout hid the overlay during an
    /// active session. Used to skip the already-shown prefix when speech
    /// resumes; `None` when there is no hidden baseline.
    hidden_words: Option<Vec<String>>,
    /// Index into the full word list where the current caption starts.
    skip: usize,
}

impl OverlayLinger {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Whether dictation was active on the previous decision.
    pub fn was_active(&self) -> bool {
        self.session_active
    }

    /// First word that should be shown on the overlay for the current pass.
    pub fn skip_words(&self) -> usize {
        self.skip
    }

    fn hide_for_timeout(&mut self, words: &[String]) {
        self.visible = false;
        self.hidden_words = Some(words.to_vec());
        self.skip = 0;
        self.last_change = None;
    }

    fn clear_caption(&mut self) {
        self.visible = false;
        self.hidden_words = None;
        self.skip = 0;
        self.last_change = None;
        self.last_text.clear();
    }

    pub fn visible(
        &mut self,
        active: bool,
        words: &[String],
        now: f64,
        timeout_secs: u32,
    ) -> OverlayDecision {
        let text = words.join(" ");
        if active {
            if !self.session_active {
                // New session: forget the previous caption and baseline.
                self.clear_caption();
            }
            self.session_active = true;
            if words.is_empty() {
                self.clear_caption();
                return OverlayDecision::hidden();
            }
            if !self.visible {
                let skip = match &self.hidden_words {
                    Some(baseline) => match first_difference(baseline, words) {
                        Some(index) => index,
                        None => return OverlayDecision::hidden(),
                    },
                    None => 0,
                };
                self.visible = true;
                self.hidden_words = None;
                self.skip = skip;
                self.last_text = text;
                self.last_change = Some(now);
                return OverlayDecision {
                    visible: true,
                    reset: true,
                };
            }
            if text != self.last_text {
                self.last_text = text;
                self.last_change = Some(now);
            }
            if timeout_secs > 0
                && self
                    .last_change
                    .is_some_and(|since| now - since >= f64::from(timeout_secs))
            {
                self.hide_for_timeout(words);
                return OverlayDecision::hidden();
            }
            return OverlayDecision {
                visible: true,
                reset: false,
            };
        }

        // Idle: a just-ended session either starts the final linger countdown
        // or stays hidden if the timeout already hid the overlay while silent.
        if self.session_active {
            self.session_active = false;
            if self.visible {
                self.last_text = text.clone();
                self.last_change = Some(now);
                self.skip = 0;
            } else {
                self.hidden_words = None;
                self.skip = 0;
            }
        }
        if !self.visible {
            return OverlayDecision::hidden();
        }
        if words.is_empty() {
            self.clear_caption();
            return OverlayDecision::hidden();
        }
        if timeout_secs == 0 {
            self.last_text = text;
            self.last_change = Some(now);
            return OverlayDecision {
                visible: true,
                reset: false,
            };
        }
        if text != self.last_text {
            self.last_text = text;
            self.last_change = Some(now);
        }
        let since = *self.last_change.get_or_insert(now);
        if now - since >= f64::from(timeout_secs) {
            self.clear_caption();
            return OverlayDecision::hidden();
        }
        OverlayDecision {
            visible: true,
            reset: false,
        }
    }
}

/// First word that is genuinely new or changed compared with `baseline`.
/// Trailing punctuation attaching to an already shown word (the model often
/// emits a late "." after a pause) and lone punctuation tokens do not count as
/// new speech; otherwise the overlay would pop back up during silence.
fn first_difference(baseline: &[String], words: &[String]) -> Option<usize> {
    let common = baseline.len().min(words.len());
    for index in 0..common {
        if baseline[index] == words[index] {
            continue;
        }
        if word_core(&baseline[index]) != word_core(&words[index]) {
            return Some(index);
        }
    }
    if words.len() > baseline.len() {
        return (baseline.len()..words.len())
            .find(|&index| words[index].chars().any(char::is_alphanumeric));
    }
    None
}

/// Letters and digits of a word, case-folded, so punctuation differences can
/// be ignored when deciding whether speech resumed.
fn word_core(word: &str) -> String {
    word.chars()
        .filter(|ch| ch.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn width(text: &str) -> f32 {
        text.chars().count() as f32 * 10.0
    }

    fn words(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn parses_six_and_eight_digit_colours() {
        assert_eq!(
            parse_hex_color("#FFD400"),
            Some(Color32::from_rgb(255, 212, 0))
        );
        assert_eq!(
            parse_hex_color("ffd400"),
            Some(Color32::from_rgb(255, 212, 0))
        );
        assert_eq!(
            parse_hex_color("#FFD40080"),
            Some(Color32::from_rgba_unmultiplied(255, 212, 0, 0x80))
        );
        assert_eq!(parse_hex_color("#xyz"), None);
        assert_eq!(parse_hex_color("#12345"), None);
        assert_eq!(parse_hex_color(""), None);
        assert_eq!(normalize_hex_color("ffd400"), Some("#FFD400".to_string()));
        assert_eq!(
            normalize_hex_color("#01020380"),
            Some("#01020380".to_string())
        );
        assert_eq!(normalize_hex_color("nope"), None);
    }

    #[test]
    fn formats_colours_for_the_config() {
        assert_eq!(format_hex_color(Color32::from_rgb(255, 212, 0)), "#FFD400");
        assert_eq!(format_hex_color(Color32::from_rgb(1, 2, 3)), "#010203");
    }

    #[test]
    fn single_new_words_replace_immediately() {
        let mut caption = WordCaption::default();
        assert_eq!(caption.update(&[], 0, 0.0, 0.24), "");
        assert_eq!(caption.update(&words("one"), 1, 0.00, 0.24), "one");
        // Arrives only 100 ms later: still shown at once.
        assert_eq!(caption.update(&words("one two"), 2, 0.10, 0.24), "two");
        assert_eq!(
            caption.update(&words("one two three"), 3, 0.16, 0.24),
            "three"
        );
    }

    #[test]
    fn a_burst_is_shown_word_by_word_without_skipping() {
        let mut caption = WordCaption::default();
        assert_eq!(caption.update(&[], 0, 0.0, 0.24), "");
        let all = words("one two three");
        assert_eq!(caption.update(&all, 3, 0.0, 0.24), "one");
        assert_eq!(caption.update(&all, 3, 0.10, 0.24), "one");
        assert_eq!(caption.update(&all, 3, 0.24, 0.24), "two");
        assert_eq!(caption.update(&all, 3, 0.40, 0.24), "two");
        assert_eq!(caption.update(&all, 3, 0.48, 0.24), "three");
        // The last word stays until another arrives.
        assert_eq!(caption.update(&all, 3, 2.00, 0.24), "three");
    }

    #[test]
    fn a_temporary_revision_does_not_clear_the_queue() {
        let mut caption = WordCaption::default();
        assert_eq!(caption.update(&[], 0, 0.0, 0.24), "");
        assert_eq!(caption.update(&words("one two three"), 3, 0.0, 0.24), "one");
        // The complete list briefly shrinks to two words.
        assert_eq!(caption.update(&words("one two"), 2, 0.10, 0.24), "one");
        assert_eq!(
            caption.update(&words("one two three"), 3, 0.24, 0.24),
            "two"
        );
        assert_eq!(
            caption.update(&words("one two three"), 3, 0.48, 0.24),
            "three"
        );
    }

    #[test]
    fn word_caption_ignores_the_live_word() {
        let mut caption = WordCaption::default();
        let words = words("one two three");
        assert_eq!(caption.update(&[], 0, 0.0, 0.24), "");
        assert_eq!(caption.update(&words, 2, 0.0, 0.24), "one");
        assert_eq!(caption.update(&words, 2, 0.30, 0.24), "two");
        assert_eq!(caption.update(&words, 2, 0.60, 0.24), "two");
    }

    #[test]
    fn row_shows_complete_words_up_to_the_complete_count() {
        let mut caption = RowCaption::default();
        assert_eq!(
            caption.update(&words("one two"), 1, 80.0, 28.0, width),
            ("one".to_string(), String::new())
        );
        assert_eq!(
            caption.update(&words("one two"), 2, 80.0, 28.0, width),
            ("one two".to_string(), String::new())
        );
    }

    #[test]
    fn row_wraps_two_rows_and_drops_the_oldest() {
        let mut caption = RowCaption::default();
        // 8 characters fit. The first row starts at the top slot.
        assert_eq!(
            caption.update(&words("one two"), 2, 80.0, 28.0, width),
            ("one two".to_string(), String::new())
        );
        // The next word does not fit: the finished row stays on top and the
        // bottom row starts with the whole word (fills downward).
        assert_eq!(
            caption.update(&words("one two three"), 3, 80.0, 28.0, width),
            ("one two".to_string(), "three".to_string())
        );
        // Wrapping again moves the lower row up and drops the oldest top row.
        assert_eq!(
            caption.update(&words("one two three four"), 4, 80.0, 28.0, width),
            ("three".to_string(), "four".to_string())
        );
    }

    #[test]
    fn row_keeps_a_single_wide_word_whole() {
        let mut caption = RowCaption::default();
        assert_eq!(
            caption.update(&words("extraordinarilylongword"), 1, 40.0, 28.0, width),
            ("extraordinarilylongword".to_string(), String::new())
        );
    }

    #[test]
    fn row_resets_for_a_new_session() {
        let mut caption = RowCaption::default();
        assert_eq!(
            caption.update(&words("one two"), 2, 80.0, 28.0, width),
            ("one two".to_string(), String::new())
        );
        caption.reset();
        assert_eq!(
            caption.update(&words("three"), 1, 80.0, 28.0, width),
            ("three".to_string(), String::new())
        );
    }

    #[test]
    fn row_rechecks_the_width_when_the_live_word_grows() {
        let mut caption = RowCaption::default();
        assert_eq!(
            caption.update(&words("one t"), 2, 80.0, 28.0, width),
            ("one t".to_string(), String::new())
        );
        // The live word grows and no longer fits beside "one".
        assert_eq!(
            caption.update(&words("one three"), 2, 80.0, 28.0, width),
            ("one".to_string(), "three".to_string())
        );
    }

    #[test]
    fn row_shows_punctuation_that_attaches_to_the_last_word() {
        let mut caption = RowCaption::default();
        assert_eq!(
            caption.update(&words("one two"), 2, 200.0, 28.0, width),
            ("one two".to_string(), String::new())
        );
        // ".A" joined the previous word and "three" was added in one update.
        assert_eq!(
            caption.update(&words("one two.A three"), 3, 200.0, 28.0, width),
            ("one two.A three".to_string(), String::new())
        );
    }

    #[test]
    fn word_caption_shows_punctuation_that_attaches_to_the_shown_word() {
        let mut caption = WordCaption::default();
        assert_eq!(caption.update(&[], 0, 0.0, 0.24), "");
        assert_eq!(caption.update(&words("one"), 1, 0.0, 0.24), "one");
        assert_eq!(caption.update(&words("one.A"), 1, 0.10, 0.24), "one.A");
    }

    #[test]
    fn word_caption_settles_on_the_last_committed_word_when_a_session_ends() {
        let mut caption = WordCaption::default();
        let all = words("one two three");
        assert_eq!(caption.update(&[], 0, 0.0, 0.24), "");
        assert_eq!(caption.update(&all, 3, 0.0, 0.24), "one");
        assert!(caption.has_pending());
        let committed = words("one two three.");
        caption.settle_on(&committed);
        assert!(!caption.has_pending());
        assert_eq!(
            caption.update(&committed, committed.len(), 0.05, 0.24),
            "three."
        );
        caption.settle_on(&[]);
        assert_eq!(caption.update(&[], 0, 0.10, 0.24), "");
    }

    #[test]
    fn word_caption_updates_a_queued_word_that_grew_in_place() {
        let mut caption = WordCaption::default();
        assert_eq!(caption.update(&[], 0, 0.0, 0.24), "");
        let all = words("one two");
        assert_eq!(caption.update(&all, 2, 0.0, 0.24), "one");
        let all = words("one two.A");
        assert_eq!(caption.update(&all, 2, 0.10, 0.24), "one");
        assert_eq!(caption.update(&all, 2, 0.24, 0.24), "two.A");
    }

    #[test]
    fn preview_words_appends_the_live_word() {
        assert_eq!(preview_words("", "Ea"), vec!["Ea"]);
        assert_eq!(preview_words("Early in", "mo"), vec!["Early", "in", "mo"]);
        assert_eq!(
            preview_words("soft light snow", "."),
            vec!["soft", "light", "snow."]
        );
        assert_eq!(
            preview_words("soft light snow", ".A"),
            vec!["soft", "light", "snow.A"]
        );
    }

    #[test]
    fn overlay_linger_hides_final_words_after_the_timeout() {
        let mut linger = OverlayLinger::default();
        let final_words = words("one two");
        assert!(!linger.visible(false, &final_words, 0.0, 3).visible);
        let first = linger.visible(true, &final_words, 0.0, 3);
        assert!(first.visible && first.reset);
        // The idle transition starts the final countdown.
        assert!(linger.visible(false, &final_words, 1.0, 3).visible);
        assert!(linger.visible(false, &final_words, 3.9, 3).visible);
        assert!(!linger.visible(false, &final_words, 4.0, 3).visible);
        // Stays hidden while idle even though the committed text remains.
        assert!(!linger.visible(false, &final_words, 5.0, 3).visible);
        // A new session shows the overlay again from the first word.
        let next = linger.visible(true, &words("three"), 6.0, 3);
        assert!(next.visible && next.reset);
        assert_eq!(linger.skip_words(), 0);
    }

    #[test]
    fn overlay_timeout_hides_during_active_silence_and_resumes_on_new_text() {
        let mut linger = OverlayLinger::default();
        let first = words("one two");
        let decision = linger.visible(true, &first, 0.0, 5);
        assert!(decision.visible && decision.reset);
        assert_eq!(linger.skip_words(), 0);
        assert!(linger.visible(true, &first, 4.9, 5).visible);
        // Five seconds without a text change hide the overlay mid-session.
        assert!(!linger.visible(true, &first, 5.0, 5).visible);
        assert!(!linger.visible(true, &first, 8.0, 5).visible);

        // New speech makes it reappear, starting at the first new word.
        let next = words("one two three");
        let decision = linger.visible(true, &next, 8.5, 5);
        assert!(decision.visible && decision.reset);
        assert_eq!(linger.skip_words(), 2);
        assert!(linger.visible(true, &next, 13.4, 5).visible);
        assert!(!linger.visible(true, &next, 13.5, 5).visible);

        // A substantively grown last word (the live preview continuing) is new text.
        let grown = words("one two thirty");
        let decision = linger.visible(true, &grown, 14.0, 5);
        assert!(decision.visible && decision.reset);
        assert_eq!(linger.skip_words(), 2);
    }

    #[test]
    fn overlay_timeout_ignores_late_punctuation_only_changes() {
        let mut linger = OverlayLinger::default();
        let sentence = words("about half hour");
        assert!(linger.visible(true, &sentence, 0.0, 5).visible);
        assert!(!linger.visible(true, &sentence, 5.0, 5).visible);

        // The model commits a trailing period long after the user went silent.
        assert!(
            !linger
                .visible(true, &words("about half hour."), 16.0, 5)
                .visible
        );
        // A lone punctuation token appended at the end is not new speech either.
        assert!(
            !linger
                .visible(true, &words("about half hour ."), 17.0, 5)
                .visible
        );

        // A new word does bring the overlay back, starting at that word.
        let next = words("about half hour. New");
        let decision = linger.visible(true, &next, 18.0, 5);
        assert!(decision.visible && decision.reset);
        assert_eq!(linger.skip_words(), 3);
    }

    #[test]
    fn overlay_timeout_resume_starts_captions_from_the_new_words() {
        let mut linger = OverlayLinger::default();
        let mut rows = RowCaption::default();
        let mut word_caption = WordCaption::default();

        let first = words("one two three");
        let decision = linger.visible(true, &first, 0.0, 5);
        assert!(decision.visible && decision.reset);
        rows.reset();
        word_caption.restart();
        let slice = &first[linger.skip_words()..];
        let (top, bottom) = rows.update(slice, slice.len(), 200.0, 28.0, width);
        assert_eq!(top, "one two three");
        assert!(bottom.is_empty());

        // Silence hides the overlay; captions are cleared while it is hidden.
        assert!(!linger.visible(true, &first, 5.0, 5).visible);
        rows.reset();
        word_caption.reset();

        // Speech resumes with two new words.
        let next = words("one two three four five");
        let decision = linger.visible(true, &next, 6.0, 5);
        assert!(decision.visible && decision.reset);
        assert_eq!(linger.skip_words(), 3);
        rows.reset();
        word_caption.restart();
        let slice = &next[linger.skip_words()..];
        let (top, bottom) = rows.update(slice, slice.len(), 200.0, 28.0, width);
        assert_eq!(top, "four five");
        assert!(bottom.is_empty());
        // One-word mode shows the first resumed word immediately.
        assert_eq!(word_caption.update(slice, slice.len(), 6.0, 0.24), "four");
    }

    #[test]
    fn overlay_stopping_after_a_silence_timeout_keeps_it_hidden() {
        let mut linger = OverlayLinger::default();
        let final_words = words("one two");
        assert!(linger.visible(true, &final_words, 0.0, 5).visible);
        assert!(!linger.visible(true, &final_words, 5.0, 5).visible);
        // Session ends while the caption is already hidden.
        assert!(!linger.visible(false, &final_words, 6.0, 5).visible);
        assert!(!linger.visible(false, &final_words, 7.0, 5).visible);
        // The next session starts clean.
        let decision = linger.visible(true, &words("four"), 9.0, 5);
        assert!(decision.visible && decision.reset);
        assert_eq!(linger.skip_words(), 0);
    }

    #[test]
    fn overlay_linger_zero_keeps_the_caption_visible() {
        let mut linger = OverlayLinger::default();
        let final_words = words("one");
        assert!(linger.visible(true, &final_words, 0.0, 0).visible);
        // Silence during dictation does not hide it when the timeout is NEVER.
        assert!(linger.visible(true, &final_words, 50.0, 0).visible);
        assert!(linger.visible(false, &final_words, 51.0, 0).visible);
        assert!(linger.visible(false, &final_words, 10_000.0, 0).visible);
        // No words to show once the session ends: hide immediately.
        assert!(!linger.visible(false, &[], 10_001.0, 0).visible);
    }

    #[test]
    fn overlay_linger_without_text_hides_and_applying_a_timeout_starts_counting() {
        let mut linger = OverlayLinger::default();
        assert!(!linger.visible(true, &[], 0.0, 3).visible);
        assert!(!linger.visible(false, &[], 1.0, 3).visible);

        // Timeout disabled, then enabled after an idle frame at t = 4.
        let first = linger.visible(true, &words("one"), 2.0, 0);
        assert!(first.visible && first.reset);
        assert!(linger.visible(false, &words("one"), 3.0, 0).visible);
        assert!(linger.visible(false, &words("one"), 4.0, 0).visible);
        assert!(linger.visible(false, &words("one"), 4.1, 2).visible);
        assert!(linger.visible(false, &words("one"), 5.9, 2).visible);
        assert!(!linger.visible(false, &words("one"), 6.0, 2).visible);
    }
}
