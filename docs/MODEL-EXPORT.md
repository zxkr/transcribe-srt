# GigaAM pure-Rust export notes

Reference notes for `crates/quantizer` (`transcribe-srt-quantizer`): a pure-Rust, no-Python
exporter and quantizer for official `ai-sage` GigaAM RNN-T snapshots and the streaming RNN-T
runtime in `crates/asr-core`.

## Official sources

- `ai-sage/GigaAM-v4` — HF safetensors snapshot, RNN-T only (`cfg.model_name = "rnnt"`),
  `heads.e2e` / `heads.raw` are `RNNTHead` with 1025 classes, weights stored mostly as F16
  (heads and preprocessor F32).
- `ai-sage/GigaAM-Multilingual-v2` — HF safetensors snapshot, RNN-T only, e2e 4027 / raw 2027
  classes, `language_conditioning` with 32 slots × 128 dim, FiLM every 4 layers and late-fusion
  MLP hidden 2048.
- Official v4 **CTC** does not exist as safetensors: only `v4_ctc.ckpt` on the Sber CDN. It is
  out of scope for the pure-Rust exporter. The CLI accepts a local batch ONNX bundle; no batch
  model is hosted in the catalog.
- The streaming runtime consumes only bundles exported directly from these official snapshots.
  Snapshot files are large and are not included in this repository; download them from the
  official model repositories before running `inspect` or `export`.

## Config (both snapshots)

- `config.json` nests the GigaAM config under `cfg`; `encoder.activation` defaults to `swish`
  when omitted (Multilingual-v2) and is `SiLU` for v4.
- `encoder` tuple fields are comma-separated strings; `chunk_size` and `window_size` have
  `stages + 1` entries (the first describes the frontend causal window).
- v4 encoder: dims `768,1024,768`, layers `4,11,4`, heads `12,16,12`, q/v dim 32, ff `4,4,4`,
  conv `5,0,5`, ds `1,2,1`, frontend channels `16,32,64`.
- Multilingual-v2: dims `1024,1280,1024`, layers `7,12,6`, heads `16,20,16`, q/v dim 64,
  ff `4,3,4`, conv `5,3,5`, ds `1,2,1`, frontend channels `16,64,128`.
- Contexts 160/320/640 ms, `left_context = 32`, `max_symbols_per_step` 10 (v4) / 3 (multi).

## Safetensors key layout (official snapshots)

Prefixes (`model.` prefix added by the reader):

```text
encoder.encoder_embed.conv{1,2,3}.{weight,bias}                    F16 [Cout,Cin,3,3]
encoder.encoder_embed.convnext.{depthwise_conv,pointwise_conv1,pointwise_conv2}.{weight,bias}
encoder.encoder_embed.out.{weight,bias}                            [dim, c3 * freq3]
encoder.encoder.out_norm.{scale,eps}                               scalar F16
encoder.encoder.encoders.{s}.input_scale                           [1]
encoders.{s}.proj.weight                                           stack 0/2 [dim,dim]
                                                                   stack 1 [dim, ds*dim0]
encoders.{s}.residual_scales                                       [layers + 1]
encoders.{s}.rope_bank.tables.ed{qdim}_S10000_b10000.{cos,sin}     [1,1,10000,qdim/2]
encoders.{s}.layers.{i}.norm.weight / self_attn.in_norm.weight
layers.{i}.self_attn.{qk_in_proj,vg_in_proj,out_proj}.{weight,bias}
layers.{i}.feed_forward1.* / feed_forward2.*                       (ff2 where kernel > 0)
layers.{i}.conv_module.{in_proj,out_proj,depthwise_conv,weighted_mean.weights}
heads.{e2e,raw}.decoder.{embed.weight,lstm.weight_ih_l0,weight_hh_l0,bias_ih_l0,bias_hh_l0}
heads.{e2e,raw}.joint.{enc,pred,joint_net.1}.{weight,bias}
language_embedding.weight                                          [32,128]
encoder.language_film.projections.{3,7,...}.{weight,bias}          [2*width,128]
language_fusion.kernel.{0,3}.{weight,bias}                         [2048,width+128],[width,2048]
e2e_tokenizer.model / raw_tokenizer.model                          SentencePiece ModelProto
```

## Streaming export architecture

### Frontend (`<prefix>_stream_frontend.onnx`)

Inputs `features` f32 `[1,64,T]`, `feature_lengths` i64 `[1]`, `front_0..3`; outputs
`pre_encoded` f32 `[1,T/4,dim]` (channels-last), `encoded_lengths` i64 `[1]`,
`next_front_0..3`. States: conv1 `[1,1,2,64]`, conv2 `[1,16,1,64]`,
conv3 `[1,32,1,31]`, convnext `[1,64,2,15]` (derived from `frontend_channels` and
`in_channels`; Multilingual-v2 uses `[1,64,1,31]` and `[1,128,2,15]` for the last two).
Conv2/conv3 use stride 2 in both time and frequency without frequency padding; conv1 pads
frequency by 1 on each side and takes 2 causal history frames.

### Encoder step (`<prefix>_stream_step.onnx`)

Inputs: `features` f32 `[1,frames,dim0]`, `feature_lengths`, `context_frames`, `position`,
`cache_valid` (i64 `[1]`), optional `language_vector` f32 `[1,num_slots]`, then `cache_0..N`.
Outputs: `encoded` f32 `[1,dim0,frames]`, `encoded_lengths`, `next_position`,
`next_cache_valid`, `next_cache_0..N`.

State layout per layer: `query, value, mean, convolution`, where `mean`/`convolution` exist
only when `conv_params[s] > 0`. Query/value/mean shapes are `[1, left_context/ds, dim]` and
convolution is `[1, dim, (kernel-1)/2]`. Counts: v4 = 4×3 + 11×2 + 4×3 = 54 states;
Multilingual-v2 = 25×4 = 100 states (all stages have a convolution).

Weight transforms baked into the boxed FP32 graph:

- Linear weights `[out, in]` are transposed to `[in, out]` for `MatMul`; biases stay vectors.
- Stack `proj` (`OrthogonalLinear`) is scaled by `in_channels^-0.5 / 0.3`; forward uses the
  transpose, the residual return path uses the scaled `[hidden, in]` matrix.
- The stage input dimension is `ds * encoder_dim[0]`; after each stack the output is reshaped
  back to `encoder_dim[0]` channels.
- Depthwise convolution keeps `[channels, 1, kernel]`; causal taps `0..=radius` run as a
  `Conv` (`group = channels`) and future taps `radius+1..kernel` are shifted slices masked by
  `(phase + j) < chunk_size` with `phase = (position//ds + arange) % (chunk_size//ds)`.
- Attention combines chunk-local bidirectional attention with a left window
  (`window_size` stage entries, `32` left / `0` right for both models), uses slot-relative
  RoPE positions clamped at 0, fills masked scores with `-10000`, and scales queries by
  `qdim^-0.5`.
- Final `out_norm` is `x * (scale / sqrt(mean(x^2) + eps^2))` with learned scalar
  `scale`/`eps`.

### RNN-T heads

- Decoder `<prefix>_e2e_decoder.onnx`: `x i64 [B,1]`, `hi/ci f32 [1,B,320]` ->
  `dec f32 [B,1,320]`, `ho/co f32 [1,B,320]`. Evaluated with `MatMul`/`Sigmoid`/`Tanh`
  in PyTorch gate order `i,f,g,o` (no ONNX `LSTM` gate reordering); the embedding table is
  gathered directly (blank row is zero).
- Joint `<prefix>_e2e_joint.onnx`: `enc f32 [B,enc_hidden,T]`, `dec f32 [B,320,1]` ->
  `joint f32 [B,T,1,classes]` (ReLU MLP + log-softmax).
- `<prefix>_e2e_tokenizer.model` is copied from the snapshot; the SentencePiece `ModelProto`
  pieces are parsed in pure Rust and emitted as `<prefix>_e2e_vocabulary.txt` and YAML
  `decodings.e2e.vocabulary` (pieces + one blank class).

### Language conditioning (Multilingual-v2)

- `language_vector` is a one-hot slot vector (`auto = 0`, languages in config order from 1).
- Embedding is `language_vector @ language_embedding.weight` -> `[1,128]`.
- FiLM is applied after the layer norm of global layers `every_n - 1` (3,7,11,15,19,23):
  `gamma_beta = Linear(embedding)`, `hidden * (1 + gamma) + beta`.
- Late fusion after the final norm: concatenate the frame with the broadcast language
  embedding (`width + 128`), `Linear -> ReLU -> Linear`, and add residually before the final
  transpose.
- The runtime resolves tags through `asr_core::streaming::manifest::resolve_language_vector`:
  slot 0 is `auto`, `ru-en` averages both slots, and `kz` is accepted as an alias for `kk`
  (matching `LanguageEmbedding.encode_tags`).

### Bundle files

`<prefix>.streaming.json`, `<prefix>.yaml`, `<prefix>_stream_frontend.onnx`,
`<prefix>_stream_step.onnx` (+ `.onnx.data`), optional `_stream_step.int8.onnx` /
`_stream_step.int4.onnx` (+ `.data`), `<prefix>_e2e_{decoder,joint}.onnx`,
`<prefix>_e2e_vocabulary.txt`, `<prefix>_e2e_tokenizer.model`,
`<prefix>.provenance.json`. Prefixes: `v4_rnnt_dynamic` / `multilingual_v2_rnnt_dynamic`.
`StreamingBundle::resolve(dir, StepPrecision)` auto-detects CTC (`*_e2e_ctc.onnx`) vs RNN-T
(`*_e2e_decoder.onnx` + `*_e2e_joint.onnx`) bundles, picks the `e2e` or `raw` head from the YAML
`decodings.<head>.vocabulary`/graph files (preferring `e2e`), and selects the requested encoder
step precision (INT8 default, INT4 experimental, or FP32 fallback).

## Quantization

- **INT8 (default, QOperator)**: `DynamicQuantizeLinear` -> `MatMulInteger`/`ConvInteger` ->
  `Cast` -> per-output-channel `Mul` (+ reshaped bias `Add` for Conv). Weights use per-channel
  symmetric int8 scales (`max_abs/127`, zero point 0), weights below 1024 elements are left in
  FP32, shared weights/activation quantization are deduplicated. `export --int8` also
  quantizes Conv nodes (`ConvInteger`), matching ORT `quantize_dynamic`; `quantize` leaves Conv
  in FP32 unless `--quantize-conv` is passed.
- **INT4 (experimental, opt-in)**: `com.microsoft.MatMulNBits`, bits=4, block size 32/128,
  symmetric nibbles, zero point 8 omitted (ORT's symmetric fast path), `accuracy_level`
  configurable (0–4), default opset raised to 21 (ReduceMean axes converted to input form).
  Requires an AVX2-capable CPU EP; measure before enabling. `export --int4` uses the quantizer
  defaults (`--block-size 128 --accuracy-level 0`); for speed, quantizing with
  `--block-size 32 --accuracy-level 4` is much faster on AVX2 (see verification below).
- External data sidecars are read per tensor slice on input (no whole-sidecar buffering) and
  re-emitted to `<output>.data`; writes go through `.partial` files and are renamed only after
  success. `verify` runs three consecutive stateful encoder steps (carrying caches, position
  and `cache_valid`) and reports max/mean absolute differences, relative L2 and LCS-based top-1
  token agreement (fails on empty/non-finite or above threshold). `--language` verifies
  language-conditioned graphs with the chosen tag instead of `auto`.

## CLI

```text
transcribe-srt-quantizer inspect <snapshot> [--keys]
transcribe-srt-quantizer export <snapshot> -o <bundle-dir> [--head e2e|raw] [--context 640]
    [--int8] [--int4]
transcribe-srt-quantizer quantize <in.onnx> -o <out.onnx> [--quant int8|int4]
    [--min-elements 1024] [--quantize-conv] [--block-size 128] [--accuracy-level 0] [--opset N]
transcribe-srt-quantizer verify <bundle-dir | ref.onnx> [--quantized <onnx>] [--context 640]
    [--threshold 4.0] [--audio <clip>] [--language <tag>]
transcribe-srt-quantizer manifest <bundle-dir> [-o file]
```

## Verification performed

Use `verify` with any local speech clip (the clip is not shipped in the repository):

- Exported FP32 frontend, encoder step, and decoder/joint graphs load in ONNX Runtime and run
  over consecutive stateful chunks for 160/320/640 ms contexts, including cache reset.
- The v4 RNN-T INT8 bundle loads in `StreamingGigaAm`: greedy decoding matches the FP32 export
  and `verify` passes over consecutive stateful steps.
- The Multilingual-v2 FP32 export loads all 25 encoder layers (100 cache states, language
  conditioning and late fusion) in ONNX Runtime and `StreamingGigaAm`; decoding works with
  `--language auto`, `ru`, `en`, and combined tags.
- The Multilingual-v2 INT8 step passes `verify` (for example `max_abs=0.40`, `rel_l2=0.16` over
  three stateful steps with `--language ru`); greedy decoding matches FP32 at 160/320/640 ms
  apart from rare single-token differences that stay within the verification threshold.
- INT4 (`MatMulNBits`) is experimental and opt-in. It is not published in the catalog and its
  speed depends strongly on block size and accuracy level.
- `StreamingGigaAm` passes the frontend's actual feature-frame count as `feature_lengths`, so
  encoder `position` and `cache_valid` track graph state correctly across chunks.
