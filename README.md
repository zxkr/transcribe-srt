# transcribe-srt

Local speech dictation and audio/video → timed `.srt` subtitles on ONNX Runtime, written in Rust.
The desktop app captures a microphone and/or system audio, types completed words into the focused
window, and paints a click-through subtitle overlay. The CLI turns media files into `.srt` files.
No audio leaves the machine, and no ASR weights are stored in this repository.

- **Models:** a compact, extensible catalog. The first available model family is
  **GigaAM-v4** (Russian + English) and **GigaAM-Multilingual-v2** (21 languages), MIT licensed by
  SberDevices / Sber AI and exported to streaming ONNX by this project's pure-Rust quantizer.
- **Desktop:** always-on-top click-through subtitles, whole-word typing, input/output capture
  lanes, configurable appearance and hotkey.
- **CLI:** batch transcription with Silero VAD chunking, CTC/RNN-T decoding, and readable SRT
  segmentation.
- **Models on demand:** the desktop app downloads its INT8 model bundles from Hugging Face only
  when you click **Download** in Settings. Nothing is fetched at startup.

## Install

Download a build from [Releases](https://github.com/zxkr/transcribe-srt/releases):

- Windows: per-user NSIS installer or portable zip (`transcribe-desktop.exe`,
  `transcribe-srt.exe`, `transcribe-srt-quantizer.exe`).
- Linux (X11, best effort): tar archive with the same binaries, launcher, and desktop entry
  (built on Ubuntu 24.04, so it needs glibc 2.39+; build from source on older distributions).
- macOS is not supported.

The Windows installer does not require administrator rights. Config and downloaded models stay in
your user profile and survive uninstall.

### First run and models

1. Start `transcribe-desktop` from the Start menu (or from the installed folder). Settings opens
   automatically on the first run, or whenever the configured model is not available yet.
2. Open **Settings → Model**.
3. Click **Download** next to one of:
   - **GigaAM-v4 · RNN-T streaming (INT8)** — Russian and English, about 241 MiB.
   - **GigaAM-Multilingual-v2 · RNN-T streaming (INT8)** — 21 languages, about 770 MiB.
4. Pick the bundle, streaming step (160/320/640 ms), and language (Multilingual only), then
   **Apply**.

The download is staged, checked against SHA-256 hashes embedded in the app, and only installed
after validation. The Model dropdown lists installed catalog models only. Default model folders:

- Windows: `%LOCALAPPDATA%\transcribe-srt\models\<model-id>`
- Linux: `$XDG_CACHE_HOME/transcribe-srt/models/<model-id>` or
  `~/.cache/transcribe-srt/models/<model-id>`

The streaming bundles are for the desktop app; they are not batch CLI models. The CLI reads a
local batch ONNX bundle passed with `-m/--model-dir` and does not download models.

## Desktop usage

- **Single instance:** only one copy runs per user. Launching the app again shows a message
  pointing to the tray icon instead of starting a second instance.
- **Hotkey:** `Ctrl+Space` by default; change it in Settings → Activation with **RECORD**. Toggle
  or push-to-talk.
- **Audio:** microphone input (on by default) and Windows playback loopback (off by default) are
  independent lanes and are never mixed. Output capture is Windows-only.
- **Typing:** completed words only, never the in-progress word, with a leading space and no
  backspaces. The clipboard is never read or written. Text is held if focus briefly leaves the
  target window.
- **Overlay:** rounded dark panel, bold text, previews the word being spoken, and clears after
  the configured inactivity timeout (5 s by default; `NEVER` = 0). Each source can get its own
  colour and label. It is fully transparent when there is no text. One-row mode fills two lines
  top-down; one-word mode queues words so fast speech does not skip them.
- **Privacy:** audio is held in memory and zeroized on stop; nothing is uploaded. Debug builds
  may write local diagnostics to `desktop.log` (including transcript snippets); release builds
  write no log file. See [SECURITY.md](SECURITY.md).

Settings are saved in `%APPDATA%\transcribe-srt\config.toml` (Windows) or the XDG config directory.
Settings → Overlay includes font size, width, X/Y position, caption mode, timeout, transparency,
labels, colours, and a live preview.

## CLI

```text
transcribe-srt [OPTIONS] <INPUT>

  -o, --output <PATH>        Output .srt path (default: <input_stem>.srt)
  -m, --model-dir <DIR>      Local batch ONNX bundle directory
  -t, --threads <NUM>        Intra-op CPU threads (default: physical cores)
      --gigaam-model <MODEL>   v4 (default) or multilingual-v2
      --gigaam-decoder <DEC>   ctc (default) or rnnt; multilingual-v2 is always rnnt
      --language <TAG>       Multilingual-v2 language: auto, ru, en, de, ... or ru-en
      --quantized            Prefer INT8 files over FP32 when both exist
      --max-line-len <NUM>   Maximum characters per line (default: 42)
      --max-lines <NUM>      Maximum lines per block (default: 2)
      --vad / --no-vad       Silero VAD chunking on (default) or energy chunking
      --verbose              Print model paths, CPU features, and timing
```

Example:

```bash
transcribe-srt interview.mp4 -o interview.srt -t 8 -m ./models/gigaam-v4-ctc-batch
```

The CLI defaults to the per-user cache folders `gigaam-v4-ctc-batch-int8` (v4 CTC),
`gigaam-v4-rnnt-batch-int8` (v4 RNN-T), and `gigaam-multilingual-v2-rnnt-batch-int8`
(Multilingual-v2 RNN-T); legacy `gigaam-*-e2e-*` folders are still read. Batch bundles are not
hosted or downloaded by this project: supply your own compatible ONNX batch bundle. See
[docs/MODEL-EXPORT.md](docs/MODEL-EXPORT.md) for the exporter. ASR weights are never included in
this repository.

## Build from source

Requirements: Rust 1.95 (the repository includes `rust-toolchain.toml`), a C compiler toolchain,
and on Linux the ALSA/X11/Wayland/GL development packages. ONNX Runtime is fetched/embedded by
`ort` at build time; no system Python, ffmpeg, CUDA, or ONNX Runtime installation is required.

```bash
cargo build --workspace --bins        # debug: desktop, CLI, quantizer
cargo test --workspace --locked
```

For a distribution build use `cargo build --release --workspace --bins` (fat LTO; slow). The
quantizer is not a default workspace member and can also be built with
`cargo build -p quantizer --bin transcribe-srt-quantizer`. It exports streaming ONNX bundles from
official `ai-sage/GigaAM-v4` and `ai-sage/GigaAM-Multilingual-v2` safetensors snapshots; see
[docs/MODEL-EXPORT.md](docs/MODEL-EXPORT.md).

## Platform support

| Platform | Desktop | CLI and core |
|---|---|---|
| Windows 10/11 x86-64 | Full: tray, WASAPI loopback, click-through overlay, installer | Yes |
| Linux X11 x86-64 | Best effort: microphone, hotkeys, typing, streaming, overlay; no tray, output loopback, or click-through | Yes |
| macOS | Not supported | Core crates only |

## Documentation and contributing

- [AGENTS.md](AGENTS.md) — architecture and invariants for contributors and coding agents.
- [CONTRIBUTING.md](CONTRIBUTING.md) — build, test, and release notes.
- [docs/MODEL-EXPORT.md](docs/MODEL-EXPORT.md) — quantizer graph/weight contract.
- [CHANGELOG.md](CHANGELOG.md) · [SECURITY.md](SECURITY.md) ·
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## License and credits

Application code is MIT licensed. GigaAM weights and code are MIT licensed by
SberDevices / Sber AI; Silero VAD is MIT licensed by Silero Team. This project is not affiliated
with, sponsored by, or endorsed by SberDevices / Sber AI. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the license files in this repository.
