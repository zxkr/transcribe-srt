mod cli;

use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};

use crate::cli::Cli;
use asr_core::audio;
use asr_core::gigaam::GigaAmEngine;
use asr_core::model;
use asr_core::pipeline::{self, AsrBackend};
use asr_core::srt::{self, CueConfig};
use asr_core::vad;

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    cli.validate()?;

    if !avx2_supported() {
        eprintln!(
            "warning: AVX2 is not reported by this CPU. ONNX Runtime's x86-64 build may be slow \
             or fail to start; an AVX2-capable CPU is strongly recommended."
        );
    }

    let threads = cli.effective_threads();
    if threads > num_cpus::get() {
        eprintln!(
            "warning: requested {threads} threads but only {} logical CPUs are available",
            num_cpus::get()
        );
    }

    let environment = ort::init()
        .with_name("transcribe-srt")
        .build()
        .context("could not initialize ONNX Runtime")?;

    let model_dir = cli
        .model_dir
        .clone()
        .unwrap_or_else(|| model::default_model_dir(cli.gigaam_model, cli.gigaam_decoder));

    let model_spinner = spinner("resolving model files");
    let set = model::prepare(&model_dir, cli.quantized, cli.verbose)?;
    if let Some(language) = &cli.language
        && !set.config.supports_language()
    {
        bail!(
            "--language {language} is only supported by GigaAM-Multilingual-v2; \
             this bundle has no language conditioning"
        );
    }
    let description = set.label();
    model_spinner.finish_with_message(format!("model: {description}"));

    if cli.verbose {
        eprintln!("threads         : {threads}");
        eprintln!("cpu features    : {}", cpu_features());
        eprintln!("model directory : {}", set.source_dir.display());
    }

    let decode_spinner = spinner(format!("decoding {}", cli.input.display()));
    let audio = audio::load_16k_mono(&cli.input, &decode_spinner)?;
    let audio_seconds = audio.duration_secs();
    let source_description = format!(
        "{} ch @ {} Hz{}",
        audio.source_channels,
        audio.source_rate,
        if audio.resampled {
            " -> 16 kHz mono"
        } else {
            ""
        }
    );
    decode_spinner.finish_with_message(format!(
        "audio: {source_description}, {:.2}s",
        audio_seconds
    ));
    if audio.truncated {
        eprintln!(
            "warning: the media container ended with an incomplete final packet/page; \
             recovered {:.2}s of complete audio. If this file is still being recorded, \
             wait for the recorder to finish before transcribing.",
            audio_seconds
        );
    }

    let chunks = if cli.vad_enabled() {
        let vad_spinner = spinner("running Silero VAD segmentation");
        let chunks = vad::detect_speech(&environment, &audio.samples)
            .context("VAD segmentation failed; re-run with --no-vad to use energy chunking")?;
        if chunks.is_empty() {
            if vad::audio_is_effectively_silent(&audio.samples) {
                vad_spinner.finish_with_message("VAD: no speech detected");
                Vec::new()
            } else {
                vad_spinner.finish_with_message(
                    "VAD found no speech; falling back to energy-minimum chunks",
                );
                vad::energy_chunks(&audio.samples)
            }
        } else if audio.samples.len() <= vad::MAX_CHUNK_SAMPLES {
            // VAD confirms speech, but the file already fits one model pass.
            // Keeping the full context avoids losing words at internal pauses.
            vad_spinner
                .finish_with_message("VAD: speech found; short file uses one full-context pass");
            vec![vad::SpeechChunk {
                start: 0,
                end: audio.samples.len(),
            }]
        } else {
            vad_spinner.finish_with_message(format!(
                "VAD: {} speech chunk{}",
                chunks.len(),
                if chunks.len() == 1 { "" } else { "s" }
            ));
            chunks
        }
    } else {
        vad::energy_chunks(&audio.samples)
    };

    let output_path = cli.output_path();
    if chunks.is_empty() {
        srt::write_srt(&output_path, &[])?;
        println!("no speech detected; wrote empty subtitle file");
        println!("output      : {}", output_path.display());
        return Ok(());
    }

    let load_spinner = spinner(format!("loading {description} ONNX sessions"));
    let mut backend: Box<dyn AsrBackend> = Box::new(GigaAmEngine::load(
        &set,
        environment.clone(),
        threads,
        cli.language.as_deref(),
    )?);
    if backend.threads() != threads {
        return Err(anyhow!("internal error: thread configuration changed"));
    }
    let label = backend.label().to_string();
    load_spinner.finish_with_message(format!(
        "{label} ready on {threads} thread{}",
        if threads == 1 { "" } else { "s" }
    ));

    finish_with_chunks(&mut *backend, &audio, chunks, &cli, &label, threads)
}

fn finish_with_chunks(
    asr: &mut dyn AsrBackend,
    audio: &audio::Audio16k,
    chunks: Vec<vad::SpeechChunk>,
    cli: &Cli,
    label: &str,
    threads: usize,
) -> Result<()> {
    let output_path = cli.output_path();
    let speech_seconds =
        chunks.iter().map(|chunk| chunk.len()).sum::<usize>() as f64 / audio::TARGET_RATE as f64;

    if chunks.is_empty() {
        srt::write_srt(&output_path, &[])?;
        println!("no speech detected; wrote empty subtitle file");
        println!("output      : {}", output_path.display());
        return Ok(());
    }

    let progress = ProgressBar::new(chunks.len() as u64);
    progress.set_style(
        ProgressStyle::with_template("{spinner:.cyan} [{bar:32.cyan/blue}] {pos}/{len} {msg}")
            .expect("valid progress template")
            .progress_chars("=>-")
            .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"),
    );
    progress.enable_steady_tick(Duration::from_millis(120));

    let (words, stats) = pipeline::transcribe_chunks(asr, &audio.samples, &chunks, &progress)?;
    progress.finish_with_message(format!(
        "transcribed {} words from {:.2}s of speech",
        stats.words,
        stats.speech_ms as f64 / 1000.0
    ));

    let cues = srt::build_cues(&words, CueConfig::new(cli.max_line_len, cli.max_lines));
    srt::write_srt(&output_path, &cues)?;

    let rtf = if stats.speech_ms == 0 {
        0.0
    } else {
        stats.wall.as_secs_f64() / (stats.speech_ms as f64 / 1000.0)
    };
    let realtime = if rtf > 0.0 { 1.0 / rtf } else { 0.0 };

    println!();
    println!("input       : {}", cli.input.display());
    println!(
        "audio       : {:.2}s source, {:.2}s speech",
        audio.duration_secs(),
        speech_seconds
    );
    println!("model       : {label}, {threads} thread(s)");
    println!("transcript  : {} words, {} cue(s)", stats.words, cues.len());
    println!(
        "performance : {:.2}s wall, RTF {:.3} ({realtime:.1}x realtime)",
        stats.wall.as_secs_f64(),
        rtf
    );
    println!("output      : {}", output_path.display());

    Ok(())
}

fn spinner(message: impl Into<String>) -> ProgressBar {
    let spinner = ProgressBar::new_spinner();
    spinner.set_style(
        ProgressStyle::with_template("{spinner:.cyan} {msg}")
            .expect("valid spinner template")
            .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"),
    );
    spinner.enable_steady_tick(Duration::from_millis(120));
    spinner.set_message(message.into());
    spinner
}

fn avx2_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        true
    }
}

fn cpu_features() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        let mut features = Vec::new();
        if std::arch::is_x86_feature_detected!("avx2") {
            features.push("AVX2");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            features.push("FMA");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            features.push("AVX-512F");
        }
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            features.push("AVX-512VNNI");
        }
        if features.is_empty() {
            "baseline x86-64 (no AVX2 detected)".to_string()
        } else {
            features.join(", ")
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        "AArch64 NEON".to_string()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "unknown architecture".to_string()
    }
}
