//! Catalog-backed model options for the Settings model picker.
//!
//! Scanning is strictly local: it checks the two catalog entries inside the
//! per-user models folder and never performs network access.

use std::path::Path;

use asr_core::catalog::{self, Catalog, CatalogModel};
use asr_core::download;
use asr_core::streaming::manifest::{StepPrecision, StreamingBundle};

use crate::messages::ModelOption;

fn available_precisions(dir: &Path, bundle: &StreamingBundle) -> Vec<StepPrecision> {
    let base = &bundle.manifest.step.file;
    let mut precisions = Vec::new();
    if dir.join(base.replacen(".onnx", ".int8.onnx", 1)).is_file() {
        precisions.push(StepPrecision::Int8);
    }
    if dir.join(base.replacen(".onnx", ".int4.onnx", 1)).is_file() {
        precisions.push(StepPrecision::Int4);
    }
    if precisions.is_empty() {
        precisions.push(StepPrecision::Fp32);
    }
    precisions
}

fn option_from_bundle(dir: &Path, bundle: &StreamingBundle, entry: &CatalogModel) -> ModelOption {
    ModelOption {
        label: entry.name.clone(),
        dir: dir.to_path_buf(),
        available: true,
        downloadable: true,
        catalog_id: Some(entry.id.clone()),
        description: entry.description.clone(),
        download_bytes: entry.total_bytes,
        download_configured: entry.download_configured(),
        incomplete: false,
        rnnt: bundle.decoder.is_some(),
        head: bundle.head.clone(),
        multilingual: bundle.language_slots.is_some(),
        precisions: available_precisions(dir, bundle),
        contexts: bundle.contexts.clone(),
        languages: bundle.languages.clone(),
    }
}

fn option_from_catalog(entry: &CatalogModel, dir: &Path, incomplete: bool) -> ModelOption {
    ModelOption {
        label: entry.name.clone(),
        dir: dir.to_path_buf(),
        available: false,
        downloadable: true,
        catalog_id: Some(entry.id.clone()),
        description: entry.description.clone(),
        download_bytes: entry.total_bytes,
        download_configured: entry.download_configured(),
        incomplete,
        rnnt: entry.rnnt,
        head: entry.head.clone(),
        multilingual: entry.multilingual,
        precisions: vec![entry.step_precision().unwrap_or(StepPrecision::Int8)],
        contexts: entry.contexts_ms.clone(),
        languages: entry.languages.clone(),
    }
}

/// True when `dir` is a loadable streaming bundle. Catalog installs are fully
/// verified; a custom configured folder is accepted if it resolves locally.
pub fn model_complete(dir: &Path) -> bool {
    if let Some(entry) = Catalog::embedded()
        .streaming()
        .find(|entry| catalog::install_dir(entry) == dir)
    {
        return download::is_installed(entry, dir);
    }
    StreamingBundle::resolve(dir, StepPrecision::Int8).is_ok()
}

/// Scan the per-user models folder for the baked-in catalog entries. Only
/// catalog models are offered in the picker; stray local folders are ignored.
pub fn scan() -> Vec<ModelOption> {
    scan_at(&catalog::models_root())
}

fn scan_at(root: &Path) -> Vec<ModelOption> {
    let mut options = Vec::new();
    for entry in Catalog::embedded().streaming() {
        let dir = root.join(&entry.id);
        if download::is_installed(entry, &dir) {
            if let Ok(bundle) = StreamingBundle::resolve(
                &dir,
                entry.step_precision().unwrap_or(StepPrecision::Int8),
            ) {
                options.push(option_from_bundle(&dir, &bundle, entry));
            } else {
                options.push(option_from_catalog(entry, &dir, true));
            }
        } else {
            options.push(option_from_catalog(entry, &dir, dir.exists()));
        }
    }
    options.sort_by(|a, b| {
        (!a.available, a.label.to_lowercase(), a.dir.clone()).cmp(&(
            !b.available,
            b.label.to_lowercase(),
            b.dir.clone(),
        ))
    });
    options
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_catalog_entries_are_listed() {
        let temp = tempfile::tempdir().unwrap();
        let options = scan_at(temp.path());
        let streaming = Catalog::embedded().streaming().count();
        assert_eq!(options.len(), streaming);
        assert!(options.iter().all(|option| option.catalog_id.is_some()));
        assert!(options.iter().all(|option| !option.available));
    }

    #[test]
    fn incomplete_catalog_folder_stays_one_entry() {
        let temp = tempfile::tempdir().unwrap();
        let entry = Catalog::embedded().streaming().next().unwrap();
        let incomplete = temp.path().join(&entry.id);
        std::fs::create_dir_all(&incomplete).unwrap();
        std::fs::write(incomplete.join("random.txt"), b"not a bundle").unwrap();
        let options = scan_at(temp.path());
        let matching: Vec<_> = options
            .iter()
            .filter(|option| option.dir == incomplete)
            .collect();
        assert_eq!(matching.len(), 1);
        assert!(matching[0].incomplete);
        assert!(!matching[0].available);
        assert_eq!(options.len(), Catalog::embedded().streaming().count());
    }
}
