# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-29

First public release.

### Added

- `transcribe-desktop`: live Windows/Linux dictation with a tray icon, configurable global
  hotkey, whole-word Unicode typing without clipboard use, and input plus Windows playback
  loopback capture as independent lanes.
- Always-on-top, click-through subtitle overlay with configurable width/position, transparency,
  font size, colours, source labels, one-row and one-word caption modes, live in-progress word
  preview, and an inactivity timeout that hides the panel when there is no text.
- On-demand model downloads in Settings → Model for two INT8 streaming bundles hosted on Hugging
  Face: GigaAM-v4 (ru/en) and GigaAM-Multilingual-v2 (21 languages). Downloads are explicit,
  staged, SHA-256 verified, and pinned to immutable revisions.
- `transcribe-srt` batch CLI: GigaAM CTC/RNN-T transcription to SRT with Silero VAD chunking,
  MP3/FLAC/OGG/Opus/MP4/MKV/WAV input via Symphonia, and readable cue segmentation.
- `transcribe-srt-quantizer`: pure-Rust exporter and quantizer from official SberDevices /
  ai-sage GigaAM safetensors to streaming ONNX bundles, with manifest, provenance, verification,
  and experimental INT4 support.
- Windows per-user NSIS installer and portable zip, Linux tar archive (best effort), and CI for
  Windows and Linux. Releases include the desktop app, CLI, and quantizer.
- Hugging Face model repositories with model cards, checksum manifests, and upstream license
  notices, keeping all ASR weights out of this repository.

### Fixed

- Streaming RNN-T chunks pass the actual frontend feature count so encoder position and cache
  state match across chunks.
- Overlay and Settings startup are flash-free on Windows; the overlay window stays alive and is
  fully transparent when idle.
- Typed words and overlay words stay identical for completed text; in-progress words appear only
  in the overlay, and punctuation/growing words update in place.
- Pending text is held rather than dropped when focus briefly leaves the target window.
