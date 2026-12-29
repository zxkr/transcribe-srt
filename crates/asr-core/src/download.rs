//! On-demand installation of catalog model bundles.
//!
//! Downloads are explicit: nothing in scanning, startup, or model loading
//! calls into this module. Files are fetched into a staging folder, checked
//! against the size and SHA-256 recorded in `models/list.json`, and only
//! moved into place after the complete bundle validates.

use std::fs;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use crate::catalog::{self, CatalogFile, CatalogModel, ModelKind};
use crate::streaming::manifest::StreamingBundle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadStage {
    Downloading,
    Verifying,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    pub stage: DownloadStage,
    pub downloaded: u64,
    pub total: u64,
}

pub type ProgressSink = Arc<dyn Fn(DownloadProgress) + Send + Sync>;

/// Cooperative cancellation checked between files and by transports during a
/// transfer. A cancelled download keeps its staging folder for a later retry.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// The file-transfer half of an install. Implementations write a complete
/// `file.name` into `directory` (using their own resume mechanism if desired).
pub trait Transport: Send + Sync {
    fn fetch(
        &self,
        repo: &str,
        revision: &str,
        file: &CatalogFile,
        directory: &Path,
        on_bytes: Arc<dyn Fn(u64) + Send + Sync>,
        cancel: &CancelToken,
    ) -> Result<()>;
}

/// Hugging Face transfer using `hf-hub`. The catalog pins a public repo
/// revision; no authentication is required.
pub struct HfHubTransport {
    client: hf_hub::HFClientSync,
}

impl HfHubTransport {
    pub fn new() -> Result<Self> {
        let client = hf_hub::HFClientSync::new()
            .context("could not initialize the Hugging Face client (check TLS/network setup)")?;
        Ok(Self { client })
    }
}

struct HfProgress {
    on_bytes: Arc<dyn Fn(u64) + Send + Sync>,
    reported: AtomicU64,
}

impl HfProgress {
    fn report(&self, bytes: u64) {
        let previous = self.reported.fetch_max(bytes, Ordering::Relaxed);
        if bytes > previous {
            (self.on_bytes)(bytes);
        }
    }
}

impl hf_hub::progress::ProgressHandler for HfProgress {
    fn on_progress(&self, event: &hf_hub::progress::ProgressEvent) {
        use hf_hub::progress::{DownloadEvent, ProgressEvent};
        match event {
            ProgressEvent::Download(DownloadEvent::AggregateProgress {
                bytes_completed, ..
            }) => self.report(*bytes_completed),
            ProgressEvent::Download(DownloadEvent::Progress { files }) => {
                if let Some(bytes) = files.iter().map(|file| file.bytes_completed).max() {
                    self.report(bytes);
                }
            }
            _ => {}
        }
    }
}

impl Transport for HfHubTransport {
    fn fetch(
        &self,
        repo: &str,
        revision: &str,
        file: &CatalogFile,
        directory: &Path,
        on_bytes: Arc<dyn Fn(u64) + Send + Sync>,
        cancel: &CancelToken,
    ) -> Result<()> {
        let (owner, name) = repo
            .split_once('/')
            .with_context(|| format!("invalid Hugging Face repo {repo:?}"))?;
        let repository = self.client.model(owner, name);
        let progress = HfProgress {
            on_bytes,
            reported: AtomicU64::new(0),
        };
        let result = repository
            .download_file()
            .filename(file.name.as_str())
            .local_dir(directory.to_path_buf())
            .revision(revision)
            .progress(progress)
            .send();
        if cancel.is_cancelled() {
            // Keep whatever completed; the staging folder is resumed next time.
            return Ok(());
        }
        result
            .map(|_| ())
            .with_context(|| format!("failed to download {}/{} from {repo}", file.name, revision))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallOutcome {
    Installed,
    Cancelled,
}

/// Install `model` into `dest`, staging under `staging_base`.
///
/// A complete existing destination is accepted without any network access.
/// Otherwise missing files are fetched (reusing verified files already in the
/// staging folder), verified, and moved into `dest` only after the whole set
/// validates.
pub fn install(
    model: &CatalogModel,
    dest: &Path,
    staging_base: &Path,
    transport: &dyn Transport,
    progress: &ProgressSink,
    cancel: &CancelToken,
) -> Result<InstallOutcome> {
    if verify_dir_hashes(model, dest).is_ok() {
        progress(DownloadProgress {
            stage: DownloadStage::Verifying,
            downloaded: model.total_bytes,
            total: model.total_bytes,
        });
        return Ok(InstallOutcome::Installed);
    }

    let staging = catalog::staging_dir(staging_base, model);
    fs::create_dir_all(&staging)
        .with_context(|| format!("cannot create model staging folder {}", staging.display()))?;

    let total = model.total_bytes;
    let mut completed = 0u64;
    for file in &model.files {
        if cancel.is_cancelled() {
            return Ok(InstallOutcome::Cancelled);
        }
        let staged = staging.join(&file.name);
        if staged.is_file() && verify_file(file, &staged).is_ok() {
            completed = completed.saturating_add(file.size);
            progress(DownloadProgress {
                stage: DownloadStage::Downloading,
                downloaded: completed.min(total),
                total,
            });
            continue;
        }
        let _ = fs::remove_file(&staged);

        let mut last_error = None;
        let mut installed = false;
        for _attempt in 0..2 {
            if cancel.is_cancelled() {
                return Ok(InstallOutcome::Cancelled);
            }
            let base = completed;
            let file_size = file.size;
            let sink = Arc::clone(progress);
            let on_bytes = Arc::new(move |bytes: u64| {
                sink(DownloadProgress {
                    stage: DownloadStage::Downloading,
                    downloaded: base.saturating_add(bytes.min(file_size)).min(total),
                    total,
                });
            });
            progress(DownloadProgress {
                stage: DownloadStage::Downloading,
                downloaded: completed.min(total),
                total,
            });
            match transport.fetch(
                &model.repo,
                &model.revision,
                file,
                &staging,
                on_bytes,
                cancel,
            ) {
                Ok(()) if cancel.is_cancelled() => return Ok(InstallOutcome::Cancelled),
                Ok(()) => match verify_file(file, &staged) {
                    Ok(()) => {
                        installed = true;
                        break;
                    }
                    Err(error) => {
                        let _ = fs::remove_file(&staged);
                        last_error = Some(error);
                    }
                },
                Err(error) => {
                    let _ = fs::remove_file(&staged);
                    last_error = Some(error);
                }
            }
        }
        if !installed {
            let error = last_error.unwrap_or_else(|| anyhow::anyhow!("download failed"));
            return Err(error).with_context(|| format!("could not download {}", file.name));
        }
        completed = completed.saturating_add(file.size);
        progress(DownloadProgress {
            stage: DownloadStage::Downloading,
            downloaded: completed.min(total),
            total,
        });
    }

    if cancel.is_cancelled() {
        return Ok(InstallOutcome::Cancelled);
    }
    progress(DownloadProgress {
        stage: DownloadStage::Verifying,
        downloaded: total,
        total,
    });
    verify_dir_hashes(model, &staging)?;

    move_into_place(&staging, dest, model)?;
    let _ = fs::remove_dir(&staging);
    if let Some(parent) = staging.parent() {
        let _ = fs::remove_dir(parent);
    }
    verify_dir(model, dest)?;
    progress(DownloadProgress {
        stage: DownloadStage::Verifying,
        downloaded: total,
        total,
    });
    Ok(InstallOutcome::Installed)
}

/// Fast install check used by scanning: every catalog file exists with the
/// expected size, and the destination validates as the model kind.
pub fn verify_dir(model: &CatalogModel, dir: &Path) -> Result<()> {
    if !catalog::files_present(model, dir) {
        bail!("{} is incomplete", dir.display());
    }
    match model.kind {
        ModelKind::Streaming => {
            let precision = model.step_precision()?;
            StreamingBundle::resolve(dir, precision)
                .with_context(|| format!("{} is not a valid streaming bundle", dir.display()))?;
            Ok(())
        }
        ModelKind::Batch => {
            if !model
                .files
                .iter()
                .any(|file| file.name.to_ascii_lowercase().ends_with(".onnx"))
            {
                bail!("batch model {} lists no ONNX graph", model.id);
            }
            Ok(())
        }
    }
}

/// Complete verification (size + SHA-256 for every file) followed by the kind
/// check. Used before a downloaded bundle is moved into place.
pub fn verify_dir_hashes(model: &CatalogModel, dir: &Path) -> Result<()> {
    for file in &model.files {
        verify_file(file, &dir.join(&file.name))?;
    }
    verify_dir(model, dir)
}

/// True when a streaming catalog entry is completely installed and resolves.
pub fn is_installed(model: &CatalogModel, dir: &Path) -> bool {
    verify_dir(model, dir).is_ok()
}

fn verify_file(file: &CatalogFile, path: &Path) -> Result<()> {
    let meta =
        fs::metadata(path).with_context(|| format!("missing model file {}", path.display()))?;
    if !meta.is_file() {
        bail!("{} is not a file", path.display());
    }
    if meta.len() != file.size {
        bail!(
            "{} has {} bytes, expected {}",
            path.display(),
            meta.len(),
            file.size
        );
    }
    let mut input =
        fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = input
            .read(&mut buffer)
            .with_context(|| format!("cannot read {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    let actual = hasher.finalize();
    let actual = actual
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if actual != file.sha256 {
        bail!(
            "{} failed its SHA-256 check (got {actual}, expected {})",
            path.display(),
            file.sha256
        );
    }
    Ok(())
}

fn move_into_place(staging: &Path, dest: &Path, model: &CatalogModel) -> Result<()> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("cannot create model folder {}", parent.display()))?;
    }
    if !dest.exists() {
        match fs::rename(staging, dest) {
            Ok(()) => return Ok(()),
            Err(_) => {
                fs::create_dir_all(dest)
                    .with_context(|| format!("cannot create model folder {}", dest.display()))?;
            }
        }
    } else {
        fs::create_dir_all(dest)
            .with_context(|| format!("cannot create model folder {}", dest.display()))?;
    }
    for file in &model.files {
        let source = staging.join(&file.name);
        let target = dest.join(&file.name);
        if target.exists() {
            fs::remove_file(&target)
                .with_context(|| format!("cannot replace {}", target.display()))?;
        }
        fs::rename(&source, &target)
            .with_context(|| format!("cannot move {} into place", file.name))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::catalog::CliSelector;

    fn file(name: &str, bytes: &[u8]) -> CatalogFile {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let sha256 = hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        CatalogFile {
            name: name.to_string(),
            size: bytes.len() as u64,
            sha256,
        }
    }

    fn batch_model(files: &[(&str, &[u8])]) -> CatalogModel {
        let files: Vec<CatalogFile> = files.iter().map(|(n, b)| file(n, b)).collect();
        CatalogModel {
            id: "test-batch".into(),
            kind: ModelKind::Batch,
            name: "Test".into(),
            description: "Test batch model".into(),
            rnnt: false,
            head: "e2e".into(),
            multilingual: false,
            precision: "int8".into(),
            contexts_ms: vec![],
            languages: vec!["ru".into()],
            total_bytes: files.iter().map(|f| f.size).sum(),
            repo: "test/test-model".into(),
            revision: "a".repeat(40),
            license: "MIT".into(),
            upstream: "https://example.invalid".into(),
            cli: Some(CliSelector {
                model: "v4".into(),
                decoder: "ctc".into(),
            }),
            files,
        }
    }

    struct FakeTransport {
        payloads: Vec<(String, Vec<u8>)>,
        fetched: Mutex<Vec<String>>,
        calls: AtomicUsize,
        cancel_after_first: AtomicBool,
        corrupt: AtomicBool,
    }

    impl FakeTransport {
        fn new(payloads: &[(&str, &[u8])]) -> Self {
            Self {
                payloads: payloads
                    .iter()
                    .map(|(n, b)| (n.to_string(), b.to_vec()))
                    .collect(),
                fetched: Mutex::new(Vec::new()),
                calls: AtomicUsize::new(0),
                cancel_after_first: AtomicBool::new(false),
                corrupt: AtomicBool::new(false),
            }
        }
    }

    impl Transport for FakeTransport {
        fn fetch(
            &self,
            _repo: &str,
            _revision: &str,
            file: &CatalogFile,
            directory: &Path,
            on_bytes: Arc<dyn Fn(u64) + Send + Sync>,
            cancel: &CancelToken,
        ) -> Result<()> {
            self.fetched.lock().unwrap().push(file.name.clone());
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.corrupt.load(Ordering::SeqCst) {
                fs::write(directory.join(&file.name), b"corrupt")?;
                return Ok(());
            }
            let (_, payload) = self
                .payloads
                .iter()
                .find(|(name, _)| *name == file.name)
                .context("missing fake payload")?;
            on_bytes(payload.len() as u64);
            fs::write(directory.join(&file.name), payload)?;
            if self.cancel_after_first.load(Ordering::SeqCst) {
                cancel.cancel();
            }
            Ok(())
        }
    }

    fn progress_log() -> (ProgressSink, Arc<Mutex<Vec<DownloadProgress>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let clone = Arc::clone(&log);
        let sink: ProgressSink = Arc::new(move |event| clone.lock().unwrap().push(event));
        (sink, log)
    }

    #[test]
    fn installs_verifies_and_moves_bundle() {
        let dir = tempfile::tempdir().unwrap();
        let model = batch_model(&[("model.onnx", b"weights"), ("config.json", b"{}")]);
        let dest = dir.path().join("models").join(&model.id);
        let transport = FakeTransport::new(&[("model.onnx", b"weights"), ("config.json", b"{}")]);
        let (progress, log) = progress_log();
        let outcome = install(
            &model,
            &dest,
            &dir.path().join("models"),
            &transport,
            &progress,
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(outcome, InstallOutcome::Installed);
        assert_eq!(
            fs::read(dest.join("model.onnx")).unwrap(),
            b"weights".to_vec()
        );
        assert!(
            log.lock()
                .unwrap()
                .iter()
                .any(|event| event.stage == DownloadStage::Verifying)
        );
        // A second install is a local no-op.
        let outcome = install(
            &model,
            &dest,
            &dir.path().join("models"),
            &transport,
            &progress,
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(outcome, InstallOutcome::Installed);
        assert_eq!(transport.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn resumes_from_verified_staged_files() {
        let dir = tempfile::tempdir().unwrap();
        let model = batch_model(&[("model.onnx", b"weights"), ("config.json", b"{}")]);
        let root = dir.path().join("models");
        let staging = catalog::staging_dir(&root, &model);
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("model.onnx"), b"weights").unwrap();
        let transport = FakeTransport::new(&[("model.onnx", b"weights"), ("config.json", b"{}")]);
        let dest = root.join(&model.id);
        let (progress, _) = progress_log();
        install(
            &model,
            &dest,
            &root,
            &transport,
            &progress,
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(*transport.fetched.lock().unwrap(), vec!["config.json"]);
    }

    #[test]
    fn rejects_bad_checksum_after_retrying_and_leaves_no_destination() {
        let dir = tempfile::tempdir().unwrap();
        let model = batch_model(&[("model.onnx", b"weights"), ("config.json", b"{}")]);
        let root = dir.path().join("models");
        let transport = FakeTransport::new(&[("model.onnx", b"weights"), ("config.json", b"{}")]);
        transport.corrupt.store(true, Ordering::SeqCst);
        let dest = root.join(&model.id);
        let (progress, _) = progress_log();
        let error = install(
            &model,
            &dest,
            &root,
            &transport,
            &progress,
            &CancelToken::new(),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("SHA-256"));
        assert!(!dest.exists());
        assert_eq!(transport.calls.load(Ordering::SeqCst), 2);
        assert!(
            !catalog::staging_dir(&root, &model)
                .join("model.onnx")
                .exists()
        );
    }

    #[test]
    fn cancellation_keeps_completed_files_for_a_later_resume() {
        let dir = tempfile::tempdir().unwrap();
        let model = batch_model(&[("model.onnx", b"weights"), ("config.json", b"{}")]);
        let root = dir.path().join("models");
        let dest = root.join(&model.id);
        let transport = FakeTransport::new(&[("model.onnx", b"weights"), ("config.json", b"{}")]);
        transport.cancel_after_first.store(true, Ordering::SeqCst);
        let cancel = CancelToken::new();
        let (progress, _) = progress_log();
        assert_eq!(
            install(&model, &dest, &root, &transport, &progress, &cancel).unwrap(),
            InstallOutcome::Cancelled
        );
        assert!(!dest.exists());
        assert!(
            catalog::staging_dir(&root, &model)
                .join("model.onnx")
                .is_file()
        );

        transport.cancel_after_first.store(false, Ordering::SeqCst);
        transport.fetched.lock().unwrap().clear();
        assert_eq!(
            install(
                &model,
                &dest,
                &root,
                &transport,
                &progress,
                &CancelToken::new()
            )
            .unwrap(),
            InstallOutcome::Installed
        );
        assert_eq!(*transport.fetched.lock().unwrap(), vec!["config.json"]);
    }

    #[test]
    fn incomplete_directory_is_not_reported_installed() {
        let dir = tempfile::tempdir().unwrap();
        let model = batch_model(&[("model.onnx", b"weights"), ("config.json", b"{}")]);
        fs::write(dir.path().join("model.onnx"), b"weights").unwrap();
        assert!(!is_installed(&model, dir.path()));
        fs::write(dir.path().join("config.json"), b"{}").unwrap();
        assert!(is_installed(&model, dir.path()));
        fs::write(dir.path().join("config.json"), b"x").unwrap();
        assert!(!is_installed(&model, dir.path()));
    }
}
