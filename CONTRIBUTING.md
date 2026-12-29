# Contributing

Thanks for helping improve transcribe-srt. Read [AGENTS.md](AGENTS.md) first: it documents the
architecture and the invariants that are easy to break.

## Development setup

- Install Rust 1.95 (the repository has `rust-toolchain.toml`). CI uses the same version.
- Windows needs the MSVC build tools; Linux desktop builds need:

  ```bash
  sudo apt-get install -y pkg-config libasound2-dev libxkbcommon-dev libxkbcommon-x11-dev \
    libx11-dev libxcursor-dev libxi-dev libxrandr-dev libwayland-dev libgl1-mesa-dev libegl1-mesa-dev
  ```

- ONNX Runtime is downloaded/embedded by the `ort` crate at build time. Python, CUDA, and ffmpeg
  are not required.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked
cargo test --workspace --locked
cargo build --workspace --bins        # desktop, CLI, quantizer (debug)
```

`crates/quantizer` is not in `default-members`; use `-p quantizer` or `--workspace` when building
or running it:

```bash
cargo run -p quantizer --bin transcribe-srt-quantizer -- --help
```

Use debug builds while iterating. A release profile uses fat LTO and is slow; release artifacts
are produced by the tagged workflow.

## Workspace map

- `src/` — `transcribe-srt` batch CLI. It reads a local batch bundle with `-m`; there is no
  model-download flag.
- `crates/asr-core` — batch pipeline, model loading, live-download verification, and the
  streaming engine.
- `crates/desktop` — tray app, audio lanes, inference, typing, overlay, and Settings.
- `crates/quantizer` — pure-Rust exporter and quantizer for official GigaAM checkpoints.
- `models/list.json` — the two downloadable streaming INT8 bundles. Models are hosted on
  Hugging Face and are never stored in this repository.

## Models and release changes

- Provider-neutral product copy: GigaAM is the first model family, not the product identity.
- For the current GigaAM family, only official SberDevices / ai-sage checkpoints are exported. Do
  not add third-party ONNX exports or a hosted batch download.
- Model ids, Hugging Face repositories, and install folders all use the same kebab-case id
  (`gigaam-v4-rnnt-streaming-int8`,
  `gigaam-multilingual-v2-rnnt-streaming-int8`).
- Model cards, checksums, and licenses live in the Hugging Face repositories, not here. Pin any
  new upload's commit SHA in `models/list.json`.
- Releases ship `transcribe-desktop`, `transcribe-srt`, and `transcribe-srt-quantizer` on
  Windows and Linux. Update `CHANGELOG.md` and keep `README.md` and behavior consistent.

## Pull requests

- Keep changes focused and describe user-visible behavior changes.
- Add or update tests for config parsing, model/catalog logic, streaming/text assembly, subtitle
  layout, and download verification when you touch those areas.
- Never include audio, model weights, local paths, logs, or secrets.
- Do not claim features that are not implemented or models that are not published.
