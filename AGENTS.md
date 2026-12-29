# Agent and contributor guide

Read this before changing the workspace. It lists the constraints that are easy to break.
User-facing usage is in `README.md`; the quantizer graph contract is in `docs/MODEL-EXPORT.md`.

## Ground rules

- Rust 1.95, edition 2024. `unsafe_code = "forbid"` applies workspace-wide; only the documented
  Win32 shims in `crates/desktop/src/platform/windows.rs` are exempt.
- Never commit, stage, or package ASR weights or audio. `audio/` stays on disk and gitignored;
  local models live in the per-user cache. Only `crates/asr-core/resources/silero_vad.onnx` is
  allowed in the tree.
- Use debug builds while iterating. Do not run release builds or create commits/tags unless
  explicitly asked.
- Keep product-level identity and copy provider-neutral. GigaAM is the first supported model
  family, not the product name; keep provider-specific code, flags, labels, and docs scoped to the
  model layer. Current GigaAM models must originate from official SberDevices / ai-sage
  checkpoints and this project's quantizer. No third-party ONNX exports or implicit fallbacks.
- Local-first: no network at startup or during model scanning. Only an explicit Settings
  Download click or an explicit Hugging Face command may access the network.
- Keep the public docs set small: `README.md`, `AGENTS.md`, `CHANGELOG.md`,
  `THIRD_PARTY_NOTICES.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/MODEL-EXPORT.md`. Do not
  add ADRs, roadmaps, or session notes.

## Workspace

| Path | Purpose |
|---|---|
| `src/` | `transcribe-srt` batch CLI (audio/video → SRT); local batch bundles only, no download flag. |
| `crates/asr-core` | Batch pipeline, model loading, download verification, catalog, streaming engine. |
| `crates/quantizer` | `transcribe-srt-quantizer`: official safetensors → streaming ONNX exporter, quantizer, verifier. |
| `crates/desktop` | `transcribe-desktop`: tray, audio lanes, inference, typing, overlay, Settings, Win32 shims. |
| `vendor/egui-winit` | Minimal patched `egui-winit` 0.38.1 via `[patch.crates-io]`. |
| `models/list.json` | Embedded catalog: ids, HF repos, pinned revisions, sizes, SHA-256. |
| `packaging/` | NSIS installer, Linux launchers, and desktop entry. |
| `assets/` | Icon masters (`icon.svg`, `icon-active.svg`), runtime PNGs, and packaging `icon.ico`. |
| `crates/asr-core/resources/` | Bundled `silero_vad.onnx` and `SILERO_LICENSE_MIT`, embedded by `vad.rs`. |

## Build and verify

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked
cargo test --workspace --locked
cargo build --workspace --bins --locked   # debug: desktop, CLI, quantizer
```

`default-members` excludes the quantizer; use `-p quantizer` or `--workspace` for it. Release
workflows build all three binaries.

## Model rules

- Canonical id: `<family>-<head>-<mode>-<precision>`, lowercase kebab-case. The same id is used
  for the model-list entry, Hugging Face repo, and local install directory:
  - `gigaam-v4-rnnt-streaming-int8` — `GigaAM-v4 · RNN-T streaming (INT8)`
  - `gigaam-multilingual-v2-rnnt-streaming-int8` — `GigaAM-Multilingual-v2 · RNN-T streaming (INT8)`
- Only these two streaming INT8 bundles are hosted. There is no batch download, no INT4/FP32
  hosted variant, and no unpinned fallback. The CLI takes a local batch bundle with
  `-m/--model-dir`.
- Use official family spelling and UTF-8 (including `·`). Quantizer file prefixes
  (`v4_rnnt_dynamic`, `multilingual_v2_rnnt_dynamic`) are part of the manifest contract.
- CLI default cache folders use the canonical batch names (`gigaam-v4-ctc-batch-int8`,
  `gigaam-v4-rnnt-batch-int8`, `gigaam-multilingual-v2-rnnt-batch-int8`); legacy
  `gigaam-*-e2e-*` folders remain read-only fallbacks.
- The desktop Model dropdown lists only installed catalog entries; stray local folders in the
  models cache are ignored.
- Downloads require a real namespace and a 40-character commit SHA. `download.rs` verifies size
  and SHA-256, stages under `.downloads/<id>`, validates the bundle, then installs it. A download
  never replaces a ready or loading model.
- Model cards and licenses live in the Hugging Face model repositories. Pin every uploaded
  commit SHA in `models/list.json`; never copy weights or cards into this repository.
- Keep Silero VAD bundled at `crates/asr-core/resources/silero_vad.onnx`, with the corrected MIT
  license beside it and shipped in releases. Record source/version/hash in
  `THIRD_PARTY_NOTICES.md`.
- Keep Hugging Face model repos model-only: license, metadata, files, provenance, and limitations;
  no app-specific instructions or app licenses.

## Desktop invariants

- Threads communicate only through channel types in `crates/desktop/src/messages.rs`:
  `UI/tray/hotkey → Controller → {audio, inference, typing, tray/hotkey}`.
- `audio.rs`: one independent, never-mixed lane per enabled source (microphone or Windows WASAPI
  loopback): cpal callback → ring buffer → downmix → 16 kHz mono → one `Chunk` every 160 ms.
  Never write audio to disk; zeroize PCM. Output capture is off by default.
- `inference.rs`: one `StreamingGigaAm` per active lane. Serve `Start`, `Chunk`, `AudioEnded`
  (flush), `Cancel`, `Shutdown`; updates and flushes carry the source.
- `main.rs` / `single_instance.rs`: Settings opens on first run (no config file) or when the
  configured model is incomplete. A per-user file lock prevents a second instance; a second launch
  shows a message and exits.
- `controller.rs`: owns session state, config apply, hotkey handling, model loading, and one
  `Planner` per lane. A hotkey while loading queues `pending_start`; starting hides Settings. A
  downloaded model is auto-selected only when no model is ready; otherwise the card offers **Use**.
- `typer.rs`: type completed words only — never the live word, never backspace finished words.
  One Unicode `SendInput` per word with its leading space, 15 ms apart. Never touch the clipboard.
  Hold pending text across transient focus loss. With two sources, typed text is arrival-ordered
  and label-free; a punctuation-only commit from a lane that did not type last stays in its caption.
- `subtitle.rs` / `overlay.rs`: `RowCaption` fills the top row, then a lower row, dropping the
  oldest top row on the next wrap. `WordCaption` queues under fast speech (~0.24 s dwell) and
  never skips words. Update shown/queued words in place when they grow; ignore transient shrink.
  `OverlayLinger` owns the inactivity timeout and resume. The overlay is a persistent, borderless,
  click-through, always-on-top viewport; it is fully transparent with no text and is never
  destroyed/recreated mid-session. Keep DWM chrome removal, the cloak flow, and the vendored
  `has_shadow(false)` patch. Settings starts transparent/undecorated/shadowless and restores chrome
  when revealed.
- `crates/desktop/build.rs` embeds `assets/icon.ico` into `transcribe-desktop.exe` only (CLI and
  quantizer keep the default executable icon).
- `icon.rs` embeds and resizes the static `assets/icon.png` / `icon-active.png` exports. The SVG
  masters (`assets/icon.svg`, `assets/icon-active.svg`) are canonical; active state is red with an
  amber dot and uses Windows 11 `IsPromoted` through the narrow registry shim.
- `config.rs`: TOML in `%APPDATA%\transcribe-srt\config.toml` (XDG config on Linux). Keep defaults
  and migrations in sync with README. Current defaults include `word_stream`, two-row overlay,
  font 28, input `#FFD400`, output `#FF5A5A`, labels on, timeout 5 s (0 = never), transparency
  35%, width 76%, x 50%, y 90%, future context 640 ms, `Ctrl+Space`, input on/output off, INT8.
  At least one audio source must stay enabled.
- Windows is the full-featured target (tray, WASAPI loopback, click-through). Linux X11 is best
  effort, without tray, output loopback, or click-through. macOS is unsupported. Keep Win32 calls
  in `platform/windows.rs`; prefer safe egui/eframe APIs elsewhere.
- Both desktop builds are windowed. Debug builds log to `desktop.log`; release builds initialize no
  logging subscriber and never create a log file.

## Change checklist

- Run the build/format/clippy/test commands above; update tests with behavior changes.
- Touching models, streaming, or downloads: follow the model rules and keep every revision pinned.
- Keep README, this guide, and `THIRD_PARTY_NOTICES.md` consistent with behavior. Do
  not document drafts or placeholder-only features.
- Never add weights, audio, local paths, secrets, or machine-specific config.
