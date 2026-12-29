//! The checked-in catalog of downloadable model bundles.
//!
//! The catalog is metadata only: names, Hugging Face locations, and the exact
//! file list (size + SHA-256) of each bundle. Weights are never bundled with
//! the application. The same JSON file is read by the publishing script, so
//! the app and the uploaded files cannot drift apart silently.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::streaming::manifest::StepPrecision;

pub const CATALOG_JSON: &str = include_str!("../../../models/list.json");
pub const DEFAULT_STREAMING_ID: &str = "gigaam-v4-rnnt-streaming-int8";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelKind {
    /// A dynamic-context bundle loaded by `StreamingGigaAm`.
    Streaming,
    /// A batch bundle loaded by the CLI's `model` pipeline.
    Batch,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogFile {
    pub name: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliSelector {
    pub model: String,
    pub decoder: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogModel {
    /// Stable id; also the install folder name for desktop streaming bundles.
    pub id: String,
    pub kind: ModelKind,
    pub name: String,
    pub description: String,
    pub rnnt: bool,
    pub head: String,
    pub multilingual: bool,
    pub precision: String,
    #[serde(default)]
    pub contexts_ms: Vec<u32>,
    #[serde(default)]
    pub languages: Vec<String>,
    pub total_bytes: u64,
    /// `namespace/repo` on Hugging Face.
    pub repo: String,
    /// Commit SHA (or a branch while developing; releases require a SHA).
    pub revision: String,
    pub license: String,
    pub upstream: String,
    /// Present only for batch entries and identifies which CLI selection uses it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cli: Option<CliSelector>,
    pub files: Vec<CatalogFile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Catalog {
    pub schema: u32,
    pub models: Vec<CatalogModel>,
}

impl Catalog {
    pub fn embedded() -> &'static Self {
        static CATALOG: std::sync::OnceLock<Catalog> = std::sync::OnceLock::new();
        CATALOG.get_or_init(|| {
            Self::parse(CATALOG_JSON).expect("embedded model catalog must be valid")
        })
    }

    pub fn parse(json: &str) -> Result<Self> {
        let catalog: Self = serde_json::from_str(json).context("cannot parse model catalog")?;
        catalog.validate()?;
        Ok(catalog)
    }

    fn validate(&self) -> Result<()> {
        if self.schema != 1 {
            bail!(
                "unsupported model catalog schema {} (expected 1)",
                self.schema
            );
        }
        let mut ids = std::collections::BTreeSet::new();
        for model in &self.models {
            validate_model(model)?;
            if !ids.insert(model.id.as_str()) {
                bail!("duplicate model id {:?} in catalog", model.id);
            }
        }
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&CatalogModel> {
        self.models.iter().find(|model| model.id == id)
    }

    /// Desktop streaming entries, in catalog order.
    pub fn streaming(&self) -> impl Iterator<Item = &CatalogModel> {
        self.models
            .iter()
            .filter(|model| model.kind == ModelKind::Streaming)
    }

    /// Batch entry matching a CLI `--gigaam-model` / `--gigaam-decoder` choice.
    pub fn batch_for(&self, model: &str, decoder: &str) -> Option<&CatalogModel> {
        self.models.iter().find(|entry| {
            entry.kind == ModelKind::Batch
                && entry.cli.as_ref().is_some_and(|cli| {
                    cli.model.eq_ignore_ascii_case(model)
                        && cli.decoder.eq_ignore_ascii_case(decoder)
                })
        })
    }
}

impl CatalogModel {
    pub fn is_streaming(&self) -> bool {
        self.kind == ModelKind::Streaming
    }

    pub fn step_precision(&self) -> Result<StepPrecision> {
        if !self.is_streaming() {
            bail!("model {} is not a streaming bundle", self.id);
        }
        StepPrecision::parse(&self.precision)
            .with_context(|| format!("invalid precision for catalog model {}", self.id))
    }

    /// Whether the Hugging Face location is pinned to an immutable commit.
    pub fn download_configured(&self) -> bool {
        repo_parts(&self.repo)
            .is_some_and(|(namespace, repo)| !namespace.is_empty() && !repo.is_empty())
            && is_commit_sha(&self.revision)
    }

    pub fn repo_parts(&self) -> Option<(&str, &str)> {
        repo_parts(&self.repo)
    }
}

fn validate_model(model: &CatalogModel) -> Result<()> {
    if !is_safe_component(&model.id) {
        bail!("catalog model id {:?} is not a safe folder name", model.id);
    }
    if model.name.trim().is_empty() || model.description.trim().is_empty() {
        bail!(
            "catalog model {} has an empty name or description",
            model.id
        );
    }
    if model.head != "e2e" && model.head != "raw" {
        bail!(
            "catalog model {} has invalid head {:?}",
            model.id,
            model.head
        );
    }
    if StepPrecision::parse(&model.precision).is_err() {
        bail!(
            "catalog model {} has invalid precision {:?}",
            model.id,
            model.precision
        );
    }
    let Some((namespace, repo)) = repo_parts(&model.repo) else {
        bail!(
            "catalog model {} has invalid Hugging Face repo {:?}",
            model.id,
            model.repo
        );
    };
    if namespace.trim().is_empty() || !is_safe_repo_part(namespace) {
        bail!(
            "catalog model {} has invalid namespace in {:?}",
            model.id,
            model.repo
        );
    }
    if !is_safe_repo_part(repo) {
        bail!(
            "catalog model {} has invalid repository name in {:?}",
            model.id,
            model.repo
        );
    }
    if model.revision.trim().is_empty() {
        bail!("catalog model {} has an empty revision", model.id);
    }
    match model.kind {
        ModelKind::Streaming => {
            if model.cli.is_some() {
                bail!(
                    "streaming catalog model {} must not have a CLI selector",
                    model.id
                );
            }
            if model.contexts_ms.is_empty() {
                bail!(
                    "streaming catalog model {} has no supported contexts",
                    model.id
                );
            }
        }
        ModelKind::Batch => {
            if !model.contexts_ms.is_empty() {
                bail!(
                    "batch catalog model {} must not list streaming contexts",
                    model.id
                );
            }
            if model.cli.is_none() {
                bail!("batch catalog model {} has no CLI selector", model.id);
            }
        }
    }
    if model.files.is_empty() {
        bail!("catalog model {} lists no files", model.id);
    }
    let mut names = std::collections::BTreeSet::new();
    let mut total = 0u64;
    for file in &model.files {
        if !is_safe_component(&file.name) {
            bail!(
                "catalog model {} has unsafe file name {:?}",
                model.id,
                file.name
            );
        }
        if !names.insert(file.name.as_str()) {
            bail!(
                "catalog model {} lists {:?} more than once",
                model.id,
                file.name
            );
        }
        if file.size == 0 {
            bail!(
                "catalog model {} file {:?} has zero size",
                model.id,
                file.name
            );
        }
        if !is_sha256(&file.sha256) {
            bail!(
                "catalog model {} file {:?} has an invalid SHA-256",
                model.id,
                file.name
            );
        }
        total = total
            .checked_add(file.size)
            .with_context(|| format!("catalog model {} total size overflows", model.id))?;
    }
    if total != model.total_bytes {
        bail!(
            "catalog model {} total_bytes is {} but its files sum to {total}",
            model.id,
            model.total_bytes
        );
    }
    Ok(())
}

fn repo_parts(repo: &str) -> Option<(&str, &str)> {
    let mut parts = repo.split('/');
    let namespace = parts.next()?;
    let name = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    Some((namespace, name))
}

fn is_safe_repo_part(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
}

fn is_safe_component(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && !value.starts_with('.')
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub fn is_commit_sha(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Directory that contains local model bundles.
pub fn models_root() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA")
            && !local.trim().is_empty()
        {
            return PathBuf::from(local).join("transcribe-srt").join("models");
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(cache) = std::env::var("XDG_CACHE_HOME")
            && !cache.trim().is_empty()
        {
            return PathBuf::from(cache).join("transcribe-srt").join("models");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home)
                .join(".cache")
                .join("transcribe-srt")
                .join("models");
        }
    }
    PathBuf::from("models")
}

/// Install folder for a desktop streaming catalog model.
pub fn install_dir(model: &CatalogModel) -> PathBuf {
    models_root().join(&model.id)
}

/// Fresh desktop installs point at the default streaming catalog entry.
pub fn desktop_default_dir() -> PathBuf {
    models_root().join(DEFAULT_STREAMING_ID)
}

/// Staging folder used while downloading `model`; kept on failure/cancel so a
/// retry can reuse verified files.
pub fn staging_dir(base: &Path, model: &CatalogModel) -> PathBuf {
    base.join(".downloads").join(&model.id)
}

/// True when the directory exists and every catalog file is present with the
/// expected size. Full SHA-256 verification happens after a download and in
/// the explicit verify helper.
pub fn files_present(model: &CatalogModel, dir: &Path) -> bool {
    model.files.iter().all(|file| {
        std::fs::metadata(dir.join(&file.name))
            .map(|meta| meta.is_file() && meta.len() == file.size)
            .unwrap_or(false)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_catalog_is_valid_and_has_the_expected_bundles() {
        let catalog = Catalog::embedded();
        assert!(catalog.streaming().count() >= 2);
        let v4 = catalog.get(DEFAULT_STREAMING_ID).unwrap();
        assert!(v4.is_streaming());
        assert!(v4.rnnt);
        assert_eq!(
            v4.files
                .iter()
                .filter(|f| f.name.ends_with(".data"))
                .count(),
            1
        );
        assert!(catalog.models.iter().all(|model| model.is_streaming()));
        assert!(catalog.batch_for("v4", "ctc").is_none());
        assert!(catalog.batch_for("v4", "rnnt").is_none());
    }

    #[test]
    fn embedded_catalog_is_pinned_for_release() {
        let catalog = Catalog::embedded();
        assert_eq!(catalog.streaming().count(), 2);
        for model in catalog.streaming() {
            assert!(model.download_configured(), "{} is not pinned", model.id);
            assert_eq!(model.repo, format!("transcribe-srt/{}", model.id));
        }
    }

    #[test]
    fn download_is_disabled_until_revision_is_a_commit() {
        let catalog = Catalog::embedded();
        for model in catalog.streaming() {
            if model.revision == "main" {
                assert!(!model.download_configured());
            }
        }
        let mut model = catalog.get(DEFAULT_STREAMING_ID).unwrap().clone();
        model.revision = "a".repeat(40);
        assert!(model.download_configured());
        model.revision = "main".into();
        assert!(!model.download_configured());
    }

    #[test]
    fn catalog_rejects_unsafe_names_and_bad_sums() {
        let json = CATALOG_JSON.replacen(
            "\"v4_rnnt_dynamic.streaming.json\"",
            "\"../v4_rnnt_dynamic.streaming.json\"",
            1,
        );
        assert!(Catalog::parse(&json).is_err());

        let mut catalog: Catalog = serde_json::from_str(CATALOG_JSON).unwrap();
        catalog.models[0].total_bytes += 1;
        assert!(catalog.validate().is_err());
    }
}
