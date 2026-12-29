//! Minimal pure-Rust SentencePiece `ModelProto` parser and decoder.
//!
//! Only the piece table is needed by the exporter and streaming RNN-T engine:
//! the protobuf wire format is decoded directly without `protoc` or any C++
//! dependency. Decoding follows `SentencePieceProcessor::Decode` for the
//! common piece kinds (normal, user-defined, byte fallback; control pieces are
//! ignored).

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
    Other(u32),
}

impl PieceKind {
    fn from_raw(value: u32) -> Self {
        match value {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            other => Self::Other(other),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Piece {
    pub piece: String,
    pub score: f32,
    pub kind: PieceKind,
}

#[derive(Debug, Clone)]
pub struct SentencePieceModel {
    pub pieces: Vec<Piece>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Wire;
impl Wire {
    const VARINT: u32 = 0;
    const FIXED64: u32 = 1;
    const LEN: u32 = 2;
    const FIXED32: u32 = 5;
}

fn read_varint(bytes: &[u8], cursor: &mut usize) -> Result<u64> {
    let mut value: u64 = 0;
    let mut shift = 0u32;
    loop {
        if *cursor >= bytes.len() {
            bail!("truncated protobuf varint");
        }
        let byte = bytes[*cursor];
        *cursor += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
        if shift >= 64 {
            bail!("protobuf varint is too long");
        }
    }
}

fn read_key(bytes: &[u8], cursor: &mut usize) -> Result<(u32, u32)> {
    let key = read_varint(bytes, cursor)?;
    Ok(((key >> 3) as u32, (key & 0x7) as u32))
}

fn read_len_slice<'a>(bytes: &'a [u8], cursor: &mut usize) -> Result<&'a [u8]> {
    let len = read_varint(bytes, cursor)? as usize;
    let end = cursor
        .checked_add(len)
        .filter(|&end| end <= bytes.len())
        .context("truncated protobuf length-delimited field")?;
    let slice = &bytes[*cursor..end];
    *cursor = end;
    Ok(slice)
}

fn skip_field(bytes: &[u8], cursor: &mut usize, wire: u32) -> Result<()> {
    match wire {
        Wire::VARINT => {
            read_varint(bytes, cursor)?;
        }
        Wire::FIXED64 => {
            *cursor = cursor.checked_add(8).context("truncated fixed64")?;
            if *cursor > bytes.len() {
                bail!("truncated fixed64");
            }
        }
        Wire::LEN => {
            read_len_slice(bytes, cursor)?;
        }
        Wire::FIXED32 => {
            *cursor = cursor.checked_add(4).context("truncated fixed32")?;
            if *cursor > bytes.len() {
                bail!("truncated fixed32");
            }
        }
        other => bail!("unsupported protobuf wire type {other}"),
    }
    Ok(())
}

fn parse_piece(bytes: &[u8]) -> Result<Piece> {
    let mut cursor = 0usize;
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut kind = PieceKind::Normal;
    while cursor < bytes.len() {
        let (field, wire) = read_key(bytes, &mut cursor)?;
        match (field, wire) {
            (1, Wire::LEN) => {
                let raw = read_len_slice(bytes, &mut cursor)?;
                piece = String::from_utf8(raw.to_vec())
                    .context("SentencePiece piece is not valid UTF-8")?;
            }
            (2, Wire::FIXED32) => {
                if cursor + 4 > bytes.len() {
                    bail!("truncated SentencePiece score");
                }
                let mut raw = [0u8; 4];
                raw.copy_from_slice(&bytes[cursor..cursor + 4]);
                cursor += 4;
                score = f32::from_le_bytes(raw);
            }
            (3, Wire::VARINT) => {
                let value = read_varint(bytes, &mut cursor)?;
                kind = PieceKind::from_raw(value as u32);
            }
            (_, wire) => skip_field(bytes, &mut cursor, wire)?,
        }
    }
    Ok(Piece { piece, score, kind })
}

impl SentencePieceModel {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        Self::parse(&bytes)
            .with_context(|| format!("invalid SentencePiece model {}", path.display()))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut cursor = 0usize;
        let mut pieces = Vec::new();
        while cursor < bytes.len() {
            let (field, wire) = read_key(bytes, &mut cursor)?;
            if field == 1 && wire == Wire::LEN {
                let raw = read_len_slice(bytes, &mut cursor)?;
                pieces.push(parse_piece(raw)?);
            } else {
                skip_field(bytes, &mut cursor, wire)?;
            }
        }
        if pieces.is_empty() {
            bail!("SentencePiece model contains no pieces");
        }
        Ok(Self { pieces })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Build a piece table from raw vocabulary strings (used for bundles that
    /// only ship the text vocabulary; id 0 is treated as `<unk>`).
    pub fn from_vocabulary(pieces: Vec<String>) -> Self {
        let pieces = pieces
            .into_iter()
            .enumerate()
            .map(|(index, piece)| Piece {
                kind: if index == 0 && piece == "<unk>" {
                    PieceKind::Unknown
                } else {
                    PieceKind::Normal
                },
                piece,
                score: 0.0,
            })
            .collect();
        Self { pieces }
    }

    pub fn vocabulary(&self) -> Vec<String> {
        self.pieces
            .iter()
            .map(|piece| piece.piece.clone())
            .collect()
    }

    pub fn piece(&self, id: usize) -> Option<&Piece> {
        self.pieces.get(id)
    }

    /// Decode token ids the way SentencePiece's `Decode` does: control symbols
    /// are skipped, byte fallback pieces are reassembled into UTF-8, and the
    /// `▁` word-boundary marker is rendered as a space.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut text = String::new();
        let mut bytes: Vec<u8> = Vec::new();
        let flush_bytes = |bytes: &mut Vec<u8>, text: &mut String| {
            if !bytes.is_empty() {
                if let Ok(decoded) = std::str::from_utf8(bytes) {
                    text.push_str(decoded);
                }
                bytes.clear();
            }
        };
        for &id in ids {
            let Some(piece) = self.pieces.get(id) else {
                continue;
            };
            match piece.kind {
                PieceKind::Control | PieceKind::Unused => continue,
                PieceKind::Unknown => {}
                PieceKind::Byte => {
                    if let Some(hex) = piece
                        .piece
                        .strip_prefix("<0x")
                        .and_then(|s| s.strip_suffix('>'))
                        && let Ok(byte) = u8::from_str_radix(hex, 16)
                    {
                        bytes.push(byte);
                        continue;
                    }
                    flush_bytes(&mut bytes, &mut text);
                }
                PieceKind::Normal | PieceKind::UserDefined | PieceKind::Other(_) => {
                    flush_bytes(&mut bytes, &mut text);
                }
            }
            text.push_str(&piece.piece);
        }
        flush_bytes(&mut bytes, &mut text);
        // SentencePiece strips a leading U+2581 marker and replaces internal
        // markers with spaces.
        let text = text.replace('\u{2581}', " ");
        text.strip_prefix(' ').map(str::to_string).unwrap_or(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_decodes_minimal_pieces() {
        // Hand-built ModelProto with three pieces: "\u{2581}hi", "!", "<unk>".
        let mut model = Vec::new();
        for (text, kind) in [("▁hi", 1u32), ("!", 1), ("<unk>", 2)] {
            let mut piece = Vec::new();
            piece.push(0x0a);
            piece.push(text.len() as u8);
            piece.extend_from_slice(text.as_bytes());
            piece.push(0x18);
            piece.push(kind as u8);
            model.push(0x0a);
            model.push(piece.len() as u8);
            model.extend_from_slice(&piece);
        }
        let parsed = SentencePieceModel::parse(&model).unwrap();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed.pieces[0].piece, "▁hi");
        assert_eq!(parsed.decode(&[0, 1]), "hi!");
    }
}
