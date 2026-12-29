# Third-party notices

This project does not redistribute ASR model weights in the repository. The desktop app downloads
the two streaming bundles from the project's Hugging Face model repositories only when the user
requests them (Settings → Model → Download). The CLI reads local batch bundles only and has no
download flag. All published and imported ASR models are derived from the official SberDevices /
ai-sage GigaAM checkpoints; no third-party ONNX export is used.

## Commercial use summary

This is a practical summary, not legal advice. Review the actual licenses and model cards before a
commercial launch.

- **Application code** (`transcribe-srt`): MIT. Commercial/proprietary use is
  permitted; retain the license notices.
- **GigaAM-v4 and GigaAM-Multilingual-v2 weights and GigaAM code**: **MIT**, by SberDevices /
  Sber AI. Commercial use is permitted; retain the copyright and permission notice. No attribution
  in the product UI is required by the license, but crediting GigaAM (SberDevices / ai-sage) is
  good practice. The upstream MIT text is included as `LICENSE` in each Hugging Face model repository.
- **Model outputs / transcripts**: the model licenses do not add a separate restriction on
  generated text. Copyright in the underlying audio or transcript content is a separate issue.
- **Trademarks / endorsement**: the model licenses do not grant trademark rights or imply
  endorsement by the model authors. This project is not affiliated with, sponsored by, or endorsed
  by SberDevices / Sber AI or Silero.
- **Project-hosted streaming ONNX bundles** (`models/list.json`): **MIT**, inherited from
  GigaAM; exported and quantized directly from the official checkpoints with this project's
  pure-Rust `transcribe-srt-quantizer`. They are downloaded only when the user requests them.
- **Bundled Silero VAD**: **MIT**, by Silero Team. The model remains bundled and offline; its
  notice is reproduced in `crates/asr-core/resources/SILERO_LICENSE_MIT` and shipped with releases.
- **Pure-Rust exporter/quantizer** (`crates/quantizer`): original code following the ONNX
  operator specification and ONNX Runtime's `quantize_dynamic` / contrib-operator documentation
  (no Python at build time or runtime).
- **ONNX tooling crates**: `onnx-rs` (MIT OR Apache-2.0), `safetensors` (Apache-2.0), `half`
  (MIT OR Apache-2.0), `sha2` (MIT OR Apache-2.0), `serde_yaml` (MIT OR Apache-2.0).
- **Rust dependencies**: mostly MIT/Apache-2.0; `symphonia`/`symphonia-opus` are MPL-2.0. If you
  distribute binaries, comply with MPL source-availability requirements for those files.
- **Desktop UI**: `eframe`/`egui` (MIT OR Apache-2.0), `tray-icon`/`muda` (MIT OR Apache-2.0),
  `global-hotkey` (MIT OR Apache-2.0), `enigo` (MIT), `cpal` (Apache-2.0), `rubato` (MIT),
  `ringbuf` (MIT OR Apache-2.0), `crossbeam-channel` (MIT OR Apache-2.0), `windows` (MIT OR
  Apache-2.0), `tracing-subscriber` (MIT). The app loads system fonts at runtime (Segoe
  UI/Consolas/Arial on Windows); no font is redistributed. `assets/icon.svg`,
  `assets/icon-active.svg`, and the exported PNG/ICO icons are original project artwork.

## GigaAM

- Upstream code and models: SberDevices / Sber AI,
  <https://github.com/salute-developers/GigaAM>
- Model repositories: <https://huggingface.co/ai-sage/GigaAM-v4>,
  <https://huggingface.co/ai-sage/GigaAM-Multilingual-v2>
- License: **MIT** (code and weights); upstream notice is included in each HF model repo as `LICENSE`
- Languages: v4 ru+en; Multilingual-v2 covers ru, en, kk, ky, uz, be, fr, es, ba, ka, hy, ro,
  tk, az, tg, de, it, nl, pl, pt, tt.

### Model bundles hosted by this project

The downloadable bundles and their pinned revisions are listed in `models/list.json`; model
cards and licenses live in the two Hugging Face model repositories. Both are dynamic-context
streaming exports produced by this
project's `transcribe-srt-quantizer` directly from the official `ai-sage/GigaAM-v4` and
`ai-sage/GigaAM-Multilingual-v2` checkpoints (MIT), with INT8 encoder steps. The `.onnx.data` files
are external tensor data referenced by their `.onnx` graphs and are part of each bundle. There are
no hosted batch models and no third-party ONNX exports.

Local/quantizer-built bundles remain user-generated and are not published by this project.

## Silero VAD

- Upstream model: <https://github.com/snakers4/silero-vad>, **MIT**, Copyright (c) 2020-present
  Silero Team.
- Bundled file: `crates/asr-core/resources/silero_vad.onnx` (SHA-256
  `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`), from the
  `silero` 0.7.0 crate's packaged model (`Findit-AI/silero`). The wrapper crate is not linked;
  the model is driven directly through `ort`.
- License text: `crates/asr-core/resources/SILERO_LICENSE_MIT`.

## Vendored `egui-winit` patch

`vendor/egui-winit` is a patched copy of `egui-winit` 0.38.1 (upstream commit
`4c9460b644b27168d16fdadf646f4390aab2250f`), licensed MIT OR Apache-2.0, Copyright (c) 2018-2021
Emil Ernerfeldt and contributors. The upstream license texts are kept in
`vendor/egui-winit/LICENSE-MIT` and `vendor/egui-winit/LICENSE-APACHE`. The local patch makes
Windows honour `ViewportBuilder::has_shadow(false)` and DWM-cloaks freshly created transparent,
undecorated, shadowless viewports to prevent a startup caption flash. Keep the patch minimal and
remove it when upstream fixes the Windows shadow/decorations path.

## Rust crates

The binary links the following notable dependencies. Refer to each crate's `LICENSE` for full text:

| Crate | License |
|---|---|
| `ort` / ONNX Runtime | MIT OR Apache-2.0 (ORT); MIT (ONNX Runtime) |
| `realfft` / `rustfft` | MIT OR Apache-2.0 |
| `serde_json` | MIT OR Apache-2.0 |
| `onnx-rs` | MIT OR Apache-2.0 |
| `safetensors` | Apache-2.0 |
| `half` | MIT OR Apache-2.0 |
| `sha2` | MIT OR Apache-2.0 |
| `serde_yaml` | MIT OR Apache-2.0 |
| `symphonia` | MPL-2.0 |
| `symphonia-opus` | MPL-2.0 |
| `rubato` | MIT OR Apache-2.0 |
| `clap` | MIT OR Apache-2.0 |
| `indicatif` | MIT |
| `hf-hub` | Apache-2.0 |
| `anyhow` | MIT OR Apache-2.0 |
| `tempfile` (tests) | MIT OR Apache-2.0 |
| `num_cpus` | MIT OR Apache-2.0 |
| Silero VAD model (bundled) | MIT |

A complete dependency/license inventory can be generated with `cargo deny` or `cargo about`.
