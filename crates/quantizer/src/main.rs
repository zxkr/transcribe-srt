use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use quantizer::bundle::{ExportOptions, export_bundle};
use quantizer::config::ModelSpec;
use quantizer::quantize::{QuantScheme, QuantizeOptions, QuantizeReport, quantize_onnx};
use quantizer::safetensors_io::SafetensorsFile;
use quantizer::verify::{VerifyOptions, verify_bundle, verify_pair};
use sha2::{Digest, Sha256};

#[derive(Debug, Parser)]
#[command(
    name = "transcribe-srt-quantizer",
    version,
    about = "Pure-Rust safetensors → streaming ONNX exporter and quantizer"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect a model snapshot (config + safetensors keys/shapes).
    Inspect {
        snapshot: PathBuf,
        /// Print every tensor key and shape instead of only a summary.
        #[arg(long)]
        keys: bool,
    },
    /// Export a safetensors snapshot to a streaming ONNX bundle.
    Export {
        snapshot: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Head to export (e2e or raw).
        #[arg(long, default_value = "e2e")]
        head: String,
        /// Future context in milliseconds (160, 320 or 640).
        #[arg(long, default_value_t = 640)]
        context: u32,
        /// Also write an INT8 quantized encoder step graph.
        #[arg(long)]
        int8: bool,
        /// Also write an experimental INT4 encoder step graph.
        #[arg(long)]
        int4: bool,
    },
    /// Quantize an existing FP32 ONNX graph.
    Quantize {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Quantization scheme: int8 (QOperator, default) or int4 (MatMulNBits, experimental).
        #[arg(long, default_value = "int8")]
        quant: String,
        /// Minimum number of weight elements before a weight is quantized.
        #[arg(long, default_value_t = 1024)]
        min_elements: usize,
        /// Also quantize Conv nodes (INT8 only; still quantized weights per channel).
        #[arg(long)]
        quantize_conv: bool,
        /// INT4 block size along K (power of two >= 16).
        #[arg(long, default_value_t = 128)]
        block_size: usize,
        /// INT4 MatMulNBits accuracy_level attribute.
        #[arg(long, default_value_t = 0)]
        accuracy_level: i64,
        /// Target default-domain opset (raised automatically when required).
        #[arg(long)]
        opset: Option<i64>,
    },
    /// Verify a quantized graph or bundle against its FP32 reference.
    Verify {
        /// Bundle directory or reference ONNX file.
        target: PathBuf,
        /// Quantized ONNX graph (required when target is a file).
        #[arg(long)]
        quantized: Option<PathBuf>,
        /// Future context in milliseconds for bundle verification.
        #[arg(long, default_value_t = 640)]
        context: u32,
        /// Maximum allowed absolute output difference.
        #[arg(long, default_value_t = 4.0)]
        threshold: f32,
        /// Optional audio clip for token-agreement verification.
        #[arg(long)]
        audio: Option<PathBuf>,
        /// Language tag for language-conditioned bundles (default auto).
        #[arg(long)]
        language: Option<String>,
    },
    /// Write a size + SHA-256 manifest for a bundle directory.
    Manifest {
        bundle: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    match Cli::parse().command {
        Command::Inspect { snapshot, keys } => inspect(&snapshot, keys),
        Command::Export {
            snapshot,
            output,
            head,
            context,
            int8,
            int4,
        } => export(&snapshot, &output, &head, context, int8, int4),
        Command::Quantize {
            input,
            output,
            quant,
            min_elements,
            quantize_conv,
            block_size,
            accuracy_level,
            opset,
        } => {
            let options = QuantizeOptions {
                scheme: QuantScheme::parse(&quant)?,
                min_elements,
                quantize_conv,
                block_size,
                accuracy_level,
                opset,
                overwrite: true,
            };
            let report = quantize_onnx(&input, &output, &options)?;
            print_quantize_report(&report);
            Ok(())
        }
        Command::Verify {
            target,
            quantized,
            context,
            threshold,
            audio,
            language,
        } => {
            let options = VerifyOptions {
                context_ms: context,
                max_abs_threshold: threshold,
                audio,
                threads: 4,
                language,
            };
            let report = if target.is_dir() {
                verify_bundle(&target, quantized.as_deref(), &options)?
            } else {
                let quantized =
                    quantized.context("--quantized <path> is required when target is a file")?;
                verify_pair(&target, &quantized, &options)?
            };
            println!(
                "reference : {}\ncandidate : {}",
                report.reference.display(),
                report.candidate.display()
            );
            println!(
                "max_abs={:.4} mean_abs={:.4} rel_l2={:.4} threshold={:.4}",
                report.max_abs, report.mean_abs, report.relative_l2, threshold
            );
            println!(
                "tokens: reference={} candidate={} top1_agreement={:.3} exact_match={}",
                report.reference_tokens,
                report.candidate_tokens,
                report.top1_agreement,
                report.exact_token_match
            );
            Ok(())
        }
        Command::Manifest { bundle, output } => manifest(&bundle, output.as_deref()),
    }
}

fn inspect(snapshot: &Path, keys: bool) -> Result<()> {
    let spec = ModelSpec::load(snapshot)?;
    println!("model       : {}", spec.kind.as_str());
    println!("model_name  : {}", spec.model_name);
    println!("stages      : {}", spec.encoder.stages());
    println!("encoder_dim : {:?}", spec.encoder.encoder_dim);
    println!("layers      : {:?}", spec.encoder.num_encoder_layers);
    println!("heads       : {:?}", spec.encoder.num_heads);
    println!("frontend    : {:?}", spec.encoder.frontend_channels);
    println!(
        "contexts    : {:?}",
        spec.streaming
            .contexts
            .iter()
            .map(|context| context.future_context_ms)
            .collect::<Vec<_>>()
    );
    if let Some(head) = spec.heads.e2e.as_ref() {
        println!(
            "e2e classes : {} (pred {}, enc {}, joint {})",
            head.num_classes, head.pred_hidden, head.enc_hidden, head.joint_hidden
        );
    }
    let path = snapshot.join("model.safetensors");
    let file = SafetensorsFile::open(&path)?;
    let tensors = file.describe()?;
    let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_params = 0usize;
    for tensor in &tensors {
        *dtypes.entry(tensor.dtype.clone()).or_default() += 1;
        total_params += tensor.shape.iter().product::<usize>();
    }
    println!("tensors     : {}", tensors.len());
    println!("dtypes      : {dtypes:?}");
    println!("parameters  : {total_params}");
    if keys {
        for tensor in tensors {
            println!("{} {:?} {:?}", tensor.name, tensor.dtype, tensor.shape);
        }
    } else {
        for tensor in tensors.iter().take(25) {
            println!("  {} {:?} {:?}", tensor.name, tensor.dtype, tensor.shape);
        }
        if tensors.len() > 25 {
            println!(
                "  ... ({} more; pass --keys to list all)",
                tensors.len() - 25
            );
        }
    }
    for tokenizer in ["e2e_tokenizer.model", "raw_tokenizer.model"] {
        let path = snapshot.join(tokenizer);
        println!(
            "{tokenizer:<20}: {}",
            if path.is_file() { "present" } else { "missing" }
        );
    }
    Ok(())
}

fn export(
    snapshot: &Path,
    output: &Path,
    head: &str,
    context: u32,
    int8: bool,
    int4: bool,
) -> Result<()> {
    let options = ExportOptions {
        head: head.to_string(),
        future_context_ms: context,
        int8,
        int4,
    };
    let summary = export_bundle(snapshot, output, &options)?;
    println!(
        "exported {} ({}, head {}) to {}",
        summary.model_name,
        summary.prefix,
        head,
        summary.output_dir.display()
    );
    println!(
        "vocabulary: {} pieces + 1 blank = {} classes",
        summary.vocabulary_len, summary.num_classes
    );
    for file in &summary.files {
        println!("  {}", file.display());
    }
    let step_dir = summary
        .output_dir
        .join(format!("{}_stream_step.onnx", summary.prefix));
    let mut quantized = Vec::new();
    let mut run_quantize = |scheme: QuantScheme, suffix: &str| -> Result<()> {
        let options = match scheme {
            QuantScheme::Int8 => QuantizeOptions {
                scheme,
                quantize_conv: true,
                ..QuantizeOptions::default()
            },
            QuantScheme::Int4 => QuantizeOptions {
                scheme,
                block_size: 128,
                ..QuantizeOptions::default()
            },
        };
        let out = summary
            .output_dir
            .join(format!("{}{suffix}", summary.prefix));
        let report = quantize_onnx(&step_dir, &out, &options)?;
        print_quantize_report(&report);
        quantized.push(serde_json::json!({
            "file": out.file_name().map(|name| name.to_string_lossy().to_string()),
            "scheme": report.scheme.as_str(),
            "quantized_matmul": report.quantized_matmul,
            "quantized_conv": report.quantized_conv,
            "skipped_matmul": report.skipped_matmul,
            "quantized_weights": report.quantized_weight_initializers,
            "output_bytes": report.output_bytes,
            "sidecar_bytes": report.sidecar_bytes,
        }));
        Ok(())
    };
    if int8 {
        run_quantize(QuantScheme::Int8, "_stream_step.int8.onnx")?;
    }
    if int4 {
        run_quantize(QuantScheme::Int4, "_stream_step.int4.onnx")?;
    }
    if !quantized.is_empty() {
        let provenance_path = summary
            .output_dir
            .join(format!("{}.provenance.json", summary.prefix));
        if let Ok(text) = fs::read_to_string(&provenance_path)
            && let Ok(mut value) = serde_json::from_str::<serde_json::Value>(&text)
            && let Some(object) = value.as_object_mut()
        {
            object.insert(
                "quantized_step".to_string(),
                serde_json::Value::Array(quantized),
            );
            fs::write(&provenance_path, serde_json::to_string_pretty(&value)?)
                .with_context(|| format!("cannot update {}", provenance_path.display()))?;
        }
    }
    Ok(())
}

fn print_quantize_report(report: &QuantizeReport) {
    println!(
        "quantized {} -> {} ({}, {} MatMul, {} Conv, {} skipped MatMul, {} weights, {} dropped initializers)",
        report.input_path.display(),
        report.output_path.display(),
        report.scheme.as_str(),
        report.quantized_matmul,
        report.quantized_conv,
        report.skipped_matmul,
        report.quantized_weight_initializers,
        report.dropped_initializers,
    );
    println!(
        "sizes: input={} bytes, output={} bytes, sidecar={} bytes",
        report.input_bytes, report.output_bytes, report.sidecar_bytes
    );
}

fn manifest(bundle: &Path, output: Option<&Path>) -> Result<()> {
    if !bundle.is_dir() {
        bail!("{} is not a directory", bundle.display());
    }
    let mut files = BTreeMap::new();
    for entry in
        fs::read_dir(bundle).with_context(|| format!("cannot list {}", bundle.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let mut file =
            fs::File::open(&path).with_context(|| format!("cannot read {}", path.display()))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1024 * 1024];
        let mut size = 0u64;
        loop {
            use std::io::Read;
            let read = file.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            size += read as u64;
            hasher.update(&buffer[..read]);
        }
        let sha256 = hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        files.insert(name, serde_json::json!({ "size": size, "sha256": sha256 }));
    }
    let json = serde_json::to_string_pretty(&files)?;
    if let Some(output) = output {
        fs::write(output, &json).with_context(|| format!("cannot write {}", output.display()))?;
    } else {
        println!("{json}");
    }
    Ok(())
}
