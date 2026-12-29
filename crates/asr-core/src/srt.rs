use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};

pub const DEFAULT_MAX_DURATION_MS: u64 = 7_000;
pub const DEFAULT_PAUSE_MS: u64 = 800;
const SENTENCE_MIN_MS: u64 = 1_500;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cue {
    pub start_ms: u64,
    pub end_ms: u64,
    pub lines: Vec<String>,
}

impl Cue {
    #[cfg(test)]
    pub fn text(&self) -> String {
        self.lines.join("\n")
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CueConfig {
    pub max_line_len: usize,
    pub max_lines: usize,
    pub max_duration_ms: u64,
    pub pause_ms: u64,
}

impl CueConfig {
    pub fn new(max_line_len: usize, max_lines: usize) -> Self {
        Self {
            max_line_len,
            max_lines,
            max_duration_ms: DEFAULT_MAX_DURATION_MS,
            pause_ms: DEFAULT_PAUSE_MS,
        }
    }
}

/// Convert scored words into readable, non-overlapping subtitle cues.
pub fn build_cues(words: &[Word], config: CueConfig) -> Vec<Cue> {
    let words = normalize_words(words);
    if words.is_empty() {
        return Vec::new();
    }

    let mut cues = Vec::new();
    let mut current: Vec<Word> = Vec::new();

    for word in words {
        if current.is_empty() {
            current.push(word);
        } else {
            let previous_end = current.last().map_or(0, |item| item.end_ms);
            let gap = word.start_ms.saturating_sub(previous_end);
            let duration = word.end_ms.saturating_sub(current[0].start_ms);
            let candidate_text = join_words(current.iter().chain(std::iter::once(&word)));
            let candidate_lines = wrap_text(&candidate_text, config.max_line_len);
            let exceeds_lines = candidate_lines.len() > config.max_lines;

            if gap >= config.pause_ms || duration > config.max_duration_ms || exceeds_lines {
                flush_cue(&mut cues, &mut current, config);
            }
            current.push(word);
        }

        let duration = current
            .last()
            .map_or(0, |last| last.end_ms.saturating_sub(current[0].start_ms));
        if current.last().is_some_and(|last| ends_sentence(&last.text))
            && duration >= SENTENCE_MIN_MS
        {
            flush_cue(&mut cues, &mut current, config);
        }
    }

    flush_cue(&mut cues, &mut current, config);
    repair_timeline(&mut cues);
    cues
}

fn flush_cue(cues: &mut Vec<Cue>, current: &mut Vec<Word>, config: CueConfig) {
    if current.is_empty() {
        return;
    }
    let start_ms = current[0].start_ms;
    let end_ms = current
        .iter()
        .map(|word| word.end_ms)
        .max()
        .unwrap_or(start_ms)
        .max(start_ms.saturating_add(1));
    let text = join_words(current.iter());
    let lines = wrap_text(&text, config.max_line_len);
    if !lines.is_empty() {
        cues.push(Cue {
            start_ms,
            end_ms,
            lines,
        });
    }
    current.clear();
}

fn repair_timeline(cues: &mut [Cue]) {
    let mut last_end = 0u64;
    for cue in cues {
        if cue.start_ms < last_end {
            cue.start_ms = last_end;
        }
        if cue.end_ms <= cue.start_ms {
            cue.end_ms = cue.start_ms.saturating_add(1);
        }
        last_end = cue.end_ms;
    }
}

fn normalize_words(words: &[Word]) -> Vec<Word> {
    let mut output: Vec<Word> = Vec::with_capacity(words.len());
    for word in words {
        let text = word.text.trim();
        if text.is_empty() {
            continue;
        }
        let start_ms = word.start_ms;
        let end_ms = word.end_ms.max(start_ms.saturating_add(1));

        if !output.is_empty() && is_attachable(text) {
            let previous = output.last_mut().expect("checked non-empty");
            previous.text.push_str(text);
            previous.end_ms = previous.end_ms.max(end_ms);
            continue;
        }

        output.push(Word {
            start_ms,
            end_ms,
            text: text.to_string(),
        });
    }
    output
}

fn is_attachable(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if matches!(first, '\'' | '’' | '-') {
        return true;
    }
    text.chars().all(is_punctuation)
}

fn is_punctuation(character: char) -> bool {
    character.is_ascii_punctuation()
        || matches!(
            character,
            '…' | '—'
                | '–'
                | '‘'
                | '’'
                | '“'
                | '”'
                | '。'
                | '、'
                | '，'
                | '．'
                | '！'
                | '？'
                | '；'
                | '：'
                | '（'
                | '）'
                | '「'
                | '」'
                | '『'
                | '』'
                | '【'
                | '】'
        )
}

fn ends_sentence(text: &str) -> bool {
    let trimmed = text.trim_end_matches(['"', '\'', '”', '’', ')', ']', '}', '」', '』', '】']);
    trimmed.ends_with(['.', '!', '?', '。', '！', '？', '…'])
}

fn join_words<'a>(words: impl IntoIterator<Item = &'a Word>) -> String {
    let mut output = String::new();
    for word in words {
        let text = word.text.trim();
        if text.is_empty() {
            continue;
        }
        if output.is_empty() {
            output.push_str(text);
            continue;
        }
        let previous = output.chars().last();
        let next = text.chars().next();
        if previous.is_some_and(|left| needs_space(left, next)) {
            output.push(' ');
        }
        output.push_str(text);
    }
    output
}

fn needs_space(previous: char, next: Option<char>) -> bool {
    let Some(next) = next else {
        return false;
    };
    if joins_without_space(previous) || joins_without_space(next) {
        return false;
    }
    if matches!(
        next,
        '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '%' | '\''
    ) {
        return false;
    }
    if matches!(previous, '(' | '[' | '{' | '\'' | '‘' | '“') {
        return false;
    }
    if is_punctuation(next) && !matches!(next, '“' | '‘' | '(' | '[' | '{') {
        return false;
    }
    true
}

/// Han, kana, CJK punctuation and full-width forms are written without spaces.
/// Hangul (`AC00..=D7AF`) deliberately stays out: Korean uses spaces between words.
fn joins_without_space(character: char) -> bool {
    matches!(
        character as u32,
        0x2E80..=0x2FFF
            | 0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
    )
}

/// Greedy wrapping with a hard character split for no-space scripts or giant URLs.
pub fn wrap_text(text: &str, max_line_len: usize) -> Vec<String> {
    let max_line_len = max_line_len.max(1);
    let mut lines = Vec::new();
    let mut current = String::new();

    for word in text.split_whitespace() {
        let word_len = word.chars().count();
        if word_len > max_line_len {
            if !current.is_empty() {
                lines.push(std::mem::take(&mut current));
            }
            let chunks = split_chars(word, max_line_len);
            for chunk in chunks {
                if current.chars().count() + chunk.chars().count() <= max_line_len {
                    current.push_str(&chunk);
                } else {
                    if !current.is_empty() {
                        lines.push(std::mem::take(&mut current));
                    }
                    current.push_str(&chunk);
                }
            }
            continue;
        }

        if current.is_empty() {
            current.push_str(word);
        } else if current.chars().count() + 1 + word_len <= max_line_len {
            current.push(' ');
            current.push_str(word);
        } else {
            lines.push(std::mem::take(&mut current));
            current.push_str(word);
        }
    }

    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

fn split_chars(text: &str, max_len: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    for character in text.chars() {
        if current.chars().count() >= max_len {
            chunks.push(std::mem::take(&mut current));
        }
        current.push(character);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Format milliseconds strictly as `HH:MM:SS,mmm`.
pub fn format_timestamp_ms(milliseconds: u64) -> String {
    let hours = milliseconds / 3_600_000;
    let minutes = (milliseconds / 60_000) % 60;
    let seconds = (milliseconds / 1_000) % 60;
    let millis = milliseconds % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02},{millis:03}")
}

pub fn format_srt(cues: &[Cue]) -> String {
    let mut output = String::new();
    let mut index = 0usize;
    for cue in cues {
        if cue.lines.is_empty() {
            continue;
        }
        index += 1;
        output.push_str(&index.to_string());
        output.push('\n');
        output.push_str(&format_timestamp_ms(cue.start_ms));
        output.push_str(" --> ");
        output.push_str(&format_timestamp_ms(cue.end_ms));
        output.push('\n');
        for line in &cue.lines {
            output.push_str(line);
            output.push('\n');
        }
        output.push('\n');
    }
    output
}

pub fn write_srt(path: &Path, cues: &[Cue]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("could not create output directory {}", parent.display()))?;
    }

    let contents = format_srt(cues);
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("could not create a temporary file for {}", path.display()))?;
    temp.write_all(contents.as_bytes())
        .with_context(|| format!("could not write subtitle data for {}", path.display()))?;
    temp.as_file_mut()
        .sync_all()
        .with_context(|| format!("could not flush subtitle data for {}", path.display()))?;

    match temp.persist(path) {
        Ok(_) => Ok(()),
        Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => {
            fs::remove_file(path).with_context(|| {
                format!(
                    "could not replace existing subtitle file {}",
                    path.display()
                )
            })?;
            error
                .file
                .persist(path)
                .map(|_| ())
                .map_err(|error| anyhow::anyhow!("{}", error.error))
                .with_context(|| format!("could not write {}", path.display()))
        }
        Err(error) => Err(anyhow::anyhow!("{}", error.error))
            .with_context(|| format!("could not write {}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(start_ms: u64, end_ms: u64, text: &str) -> Word {
        Word {
            start_ms,
            end_ms,
            text: text.to_string(),
        }
    }

    fn config() -> CueConfig {
        CueConfig::new(42, 2)
    }

    #[test]
    fn timestamp_format_is_strict() {
        assert_eq!(format_timestamp_ms(0), "00:00:00,000");
        assert_eq!(format_timestamp_ms(1), "00:00:00,001");
        assert_eq!(format_timestamp_ms(61_234), "00:01:01,234");
        assert_eq!(format_timestamp_ms(3_661_007), "01:01:01,007");
        assert_eq!(format_timestamp_ms(1_799_999), "00:29:59,999");
        assert_eq!(format_timestamp_ms(1_800_000), "00:30:00,000");
        assert_eq!(format_timestamp_ms(360_000_000), "100:00:00,000");
    }

    #[test]
    fn punctuation_is_attached_to_previous_word() {
        let words = vec![
            word(0, 200, "Hello"),
            word(200, 250, ","),
            word(250, 600, "world"),
            word(600, 650, "!"),
        ];
        let normalized = normalize_words(&words);
        assert_eq!(normalized.len(), 2);
        assert_eq!(normalized[0].text, "Hello,");
        assert_eq!(normalized[1].text, "world!");
    }

    #[test]
    fn wrap_prefers_word_boundaries() {
        assert_eq!(
            wrap_text("one two three four", 9),
            vec!["one two", "three", "four"]
        );
    }

    #[test]
    fn wrap_hard_splits_long_no_space_text() {
        assert_eq!(wrap_text("abcdefghij", 4), vec!["abcd", "efgh", "ij"]);
        assert_eq!(wrap_text("你好世界你好", 3), vec!["你好世", "界你好"]);
    }

    #[test]
    fn cjk_words_are_not_separated_by_spaces() {
        let words = vec![
            word(0, 200, "你好"),
            word(200, 400, "世界"),
            word(400, 600, "！"),
        ];
        let cues = build_cues(&words, config());
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].lines[0], "你好世界！");
    }

    #[test]
    fn korean_words_keep_spaces() {
        let words = vec![
            word(0, 300, "안녕하세요"),
            word(300, 600, "세계"),
            word(600, 900, "!"),
        ];
        let cues = build_cues(&words, config());
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].lines[0], "안녕하세요 세계!");
    }

    #[test]
    fn pause_creates_a_new_cue() {
        let words = vec![word(0, 400, "First"), word(1_500, 1_900, "second")];
        let cues = build_cues(&words, config());
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text(), "First");
        assert_eq!(cues[1].text(), "second");
    }

    #[test]
    fn line_limit_creates_a_new_cue() {
        let words = vec![
            word(0, 500, "aaaaaaaaaa"),
            word(500, 800, "bbbbbbbbbb"),
            word(800, 1_100, "cccccccccc"),
            word(1_100, 1_400, "dddddddddd"),
            word(1_400, 1_700, "eeeeeeeeee"),
        ];
        let cues = build_cues(&words, CueConfig::new(20, 2));
        assert!(cues.len() >= 3);
        for cue in &cues {
            assert!(cue.lines.len() <= 2);
            assert!(cue.lines.iter().all(|line| line.chars().count() <= 20));
        }
    }

    #[test]
    fn duration_limit_creates_a_new_cue() {
        let mut words = Vec::new();
        for index in 0..10 {
            words.push(word(index * 1_000, index * 1_000 + 900, "word"));
        }
        let cues = build_cues(&words, config());
        assert!(cues.len() >= 2);
        for cue in &cues {
            assert!(cue.end_ms - cue.start_ms <= DEFAULT_MAX_DURATION_MS);
        }
    }

    #[test]
    fn sentence_end_closes_a_mature_cue() {
        let words = vec![
            word(0, 900, "This"),
            word(900, 1_700, "works."),
            word(1_750, 2_200, "Next"),
        ];
        let cues = build_cues(&words, config());
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text(), "This works.");
        assert_eq!(cues[1].text(), "Next");
    }

    #[test]
    fn overlapping_words_are_repaired_into_a_monotonic_timeline() {
        let words = vec![
            word(0, 2_000, "one"),
            word(1_000, 3_000, "two"),
            word(2_500, 4_000, "three"),
        ];
        let cues = build_cues(&words, config());
        for pair in cues.windows(2) {
            assert!(pair[0].end_ms <= pair[1].start_ms);
        }
        assert!(cues.iter().all(|cue| cue.end_ms > cue.start_ms));
    }

    #[test]
    fn srt_serialization_matches_expected_bytes() {
        let cues = vec![Cue {
            start_ms: 1_234,
            end_ms: 5_678,
            lines: vec!["Hello there".to_string(), "world".to_string()],
        }];
        assert_eq!(
            format_srt(&cues),
            "1\n00:00:01,234 --> 00:00:05,678\nHello there\nworld\n\n"
        );
    }

    #[test]
    fn empty_input_produces_empty_srt() {
        assert_eq!(format_srt(&build_cues(&[], config())), "");
    }

    #[test]
    fn writer_creates_parents_and_replaces_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("out.srt");
        let cue = Cue {
            start_ms: 0,
            end_ms: 1_000,
            lines: vec!["first".to_string()],
        };
        write_srt(&path, std::slice::from_ref(&cue)).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "1\n00:00:00,000 --> 00:00:01,000\nfirst\n\n"
        );

        let replacement = Cue {
            start_ms: 1_000,
            end_ms: 2_000,
            lines: vec!["second".to_string()],
        };
        write_srt(&path, &[replacement]).unwrap();
        let contents = fs::read_to_string(&path).unwrap();
        assert!(contents.contains("second"));
        assert!(!contents.contains("first"));
    }
}
