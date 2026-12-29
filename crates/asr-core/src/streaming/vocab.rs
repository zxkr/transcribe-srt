//! Character-level E2E CTC vocabulary from the streaming bundle's model YAML.

use anyhow::{Result, bail};

#[derive(Debug, Clone)]
pub struct CtcVocabulary {
    pieces: Vec<String>,
    blank: usize,
}

impl CtcVocabulary {
    pub fn new(pieces: Vec<String>, num_classes: usize) -> Result<Self> {
        if pieces.is_empty() {
            bail!("CTC vocabulary is empty");
        }
        if pieces.len() + 1 != num_classes {
            bail!(
                "CTC vocabulary has {} pieces for {num_classes} classes; expected one blank",
                pieces.len()
            );
        }
        Ok(Self {
            pieces,
            blank: num_classes - 1,
        })
    }

    pub fn blank(&self) -> usize {
        self.blank
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn piece(&self, id: usize) -> Option<&str> {
        self.pieces.get(id).map(String::as_str)
    }

    /// Decode RNN-T token ids into text with SentencePiece piece semantics:
    /// `<unk>`/special symbols are skipped, byte-fallback pieces are joined
    /// into UTF-8, and the `▁` word-boundary marker becomes a space.
    pub fn decode_rnnt_tokens(&self, tokens: &[usize]) -> String {
        let mut text = String::new();
        let mut bytes: Vec<u8> = Vec::new();
        let flush_bytes = |bytes: &mut Vec<u8>, text: &mut String| {
            if !bytes.is_empty() {
                if let Ok(decoded) = std::str::from_utf8(bytes) {
                    text.push_str(decoded);
                } else {
                    text.push_str(&String::from_utf8_lossy(bytes));
                }
                bytes.clear();
            }
        };
        for &id in tokens {
            let Some(piece) = self.pieces.get(id).map(String::as_str) else {
                continue;
            };
            if matches!(
                piece,
                "<unk>" | "<blk>" | "<pad>" | "<s>" | "</s>" | "<blank>"
            ) {
                continue;
            }
            if let Some(hex) = piece
                .strip_prefix("<0x")
                .and_then(|rest| rest.strip_suffix('>'))
                && let Ok(byte) = u8::from_str_radix(hex, 16)
            {
                bytes.push(byte);
                continue;
            }
            flush_bytes(&mut bytes, &mut text);
            text.push_str(piece);
        }
        flush_bytes(&mut bytes, &mut text);
        let replaced = text.replace('\u{2581}', " ");
        replaced.strip_prefix(' ').unwrap_or(&replaced).to_string()
    }

    /// Greedy CTC collapse over one chunk of logits `[frames, classes]`.
    ///
    /// `previous` is the argmax token of the last frame of the previous chunk
    /// (including blank), so repeated tokens across a chunk boundary collapse
    /// exactly as they would in one pass.
    pub fn decode_greedy(
        &self,
        logits: &[f32],
        frames: usize,
        classes: usize,
        previous: &mut usize,
    ) -> Vec<usize> {
        let mut tokens = Vec::new();
        if classes == 0 || frames == 0 {
            return tokens;
        }
        for frame in 0..frames {
            let start = frame * classes;
            let Some(row) = logits.get(start..start + classes) else {
                break;
            };
            let mut best = 0usize;
            let mut best_value = f32::NEG_INFINITY;
            for (index, value) in row.iter().copied().enumerate() {
                if value > best_value {
                    best_value = value;
                    best = index;
                }
            }
            if best != self.blank && best != *previous {
                tokens.push(best);
            }
            *previous = best;
        }
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> CtcVocabulary {
        CtcVocabulary::new(vec![" ".into(), "a".into(), "b".into()], 4).unwrap()
    }

    #[test]
    fn blank_is_the_last_class() {
        let vocab = vocab();
        assert_eq!(vocab.blank(), 3);
        assert_eq!(vocab.piece(1), Some("a"));
    }

    #[test]
    fn repeated_tokens_across_chunk_boundary_collapse() {
        let vocab = vocab();
        // classes: 0=space, 1=a, 2=b, 3=blank
        let first = [0.1, 0.8, 0.1, 0.1];
        let second = [0.1, 0.8, 0.1, 0.1];
        let mut previous = vocab.blank();
        let mut tokens = vocab.decode_greedy(&first, 1, 4, &mut previous);
        tokens.extend(vocab.decode_greedy(&second, 1, 4, &mut previous));
        assert_eq!(tokens, vec![1]);
        assert_eq!(previous, 1);
    }

    #[test]
    fn rnnt_pieces_decode_with_word_boundaries() {
        let vocab = CtcVocabulary::new(
            vec!["<unk>".into(), "▁t".into(), "▁hi".into(), "!".into()],
            5,
        )
        .unwrap();
        assert_eq!(vocab.decode_rnnt_tokens(&[1, 2, 3]), "t hi!");
        assert_eq!(vocab.decode_rnnt_tokens(&[0, 1, 2]), "t hi");
    }

    #[test]
    fn blank_between_repeats_emits_twice() {
        let vocab = vocab();
        let mut previous = vocab.blank();
        let mut tokens = Vec::new();
        for row in [
            [0.1, 0.8, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.8],
            [0.1, 0.8, 0.1, 0.1],
        ] {
            tokens.extend(vocab.decode_greedy(&row, 1, 4, &mut previous));
        }
        assert_eq!(tokens, vec![1, 1]);
    }
}
