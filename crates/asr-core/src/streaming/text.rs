//! Incremental text assembly for streaming CTC output.

/// Accumulates the current uncommitted segment. GigaAM-v4 E2E CTC emits
/// characters directly (with capitalization and punctuation), so no
/// SentencePiece splitting is needed.
#[derive(Debug, Default, Clone)]
pub struct TextAssembler {
    current: String,
}

impl TextAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_piece(&mut self, piece: &str) {
        if piece.is_empty() || is_special(piece) {
            return;
        }
        self.current.push_str(piece);
    }

    /// Trimmed hypothesis for the active segment.
    pub fn partial(&self) -> &str {
        self.current.trim()
    }

    pub fn is_empty(&self) -> bool {
        self.current.trim().is_empty()
    }

    /// Commit and clear the active segment.
    pub fn take_segment(&mut self) -> String {
        let text = self.current.trim().to_string();
        self.current.clear();
        text
    }

    pub fn clear(&mut self) {
        self.current.clear();
    }
}

fn is_special(piece: &str) -> bool {
    matches!(
        piece,
        "<blk>" | "<unk>" | "<pad>" | "<s>" | "</s>" | "<blank>"
    )
}

/// Text to append to `previous` so that `segment` follows it cleanly.
///
/// Inserts a single space unless previous text is empty or already ends in
/// whitespace, or the new segment starts with punctuation that should attach
/// to the previous word.
pub fn append_segment(previous: &str, segment: &str) -> String {
    let segment = segment.trim();
    if segment.is_empty() {
        return String::new();
    }
    format!("{}{segment}", separator(previous, segment))
}

/// Separator that should precede `segment` after `previous` text.
pub fn separator(previous: &str, segment: &str) -> &'static str {
    let segment = segment.trim_start();
    if previous.is_empty()
        || previous.chars().last().is_some_and(char::is_whitespace)
        || segment.starts_with(attach_punctuation())
    {
        ""
    } else {
        " "
    }
}

fn attach_punctuation() -> &'static [char] {
    &['.', ',', '!', '?', ';', ':', ')', ']', '}']
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_pieces_and_trims_on_commit() {
        let mut assembler = TextAssembler::new();
        assembler.push_piece(" ");
        assembler.push_piece("H");
        assembler.push_piece("e");
        assembler.push_piece("l");
        assembler.push_piece("l");
        assembler.push_piece("o");
        assert_eq!(assembler.partial(), "Hello");
        assert_eq!(assembler.take_segment(), "Hello");
        assert_eq!(assembler.partial(), "");
    }

    #[test]
    fn special_tokens_are_ignored() {
        let mut assembler = TextAssembler::new();
        assembler.push_piece("<unk>");
        assembler.push_piece("ok");
        assert_eq!(assembler.take_segment(), "ok");
    }

    #[test]
    fn segments_get_a_single_separator() {
        assert_eq!(append_segment("", "Hello"), "Hello");
        assert_eq!(append_segment("Hello", "world"), " world");
        assert_eq!(append_segment("Hello ", "world"), "world");
        assert_eq!(append_segment("Hello", ", world"), ", world");
        assert_eq!(append_segment("Hello", "  "), "");
    }
}
