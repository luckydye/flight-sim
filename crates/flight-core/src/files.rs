//! The files under `assets`: the disk's, or in a browser, which has none, those
//! the page has fetched and [`put`] here.
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
pub fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn exists(path: &Path) -> bool {
    path.is_file()
}

/// What lies in the folder `path`.
#[cfg(not(target_arch = "wasm32"))]
pub fn list(path: &Path) -> Result<Vec<PathBuf>, String> {
    let fail = |e: std::io::Error| format!("{}: {e}", path.display());
    std::fs::read_dir(path).map_err(fail)?.map(|entry| entry.map(|entry| entry.path()).map_err(fail)).collect()
}

#[cfg(target_arch = "wasm32")]
pub use fetched::{exists, list, put, read};

#[cfg(target_arch = "wasm32")]
mod fetched {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Mutex, MutexGuard};

    static FILES: Mutex<BTreeMap<PathBuf, Vec<u8>>> = Mutex::new(BTreeMap::new());

    fn files() -> MutexGuard<'static, BTreeMap<PathBuf, Vec<u8>>> {
        FILES.lock().expect("nothing panics holding the files")
    }

    pub fn put(path: PathBuf, bytes: Vec<u8>) {
        files().insert(path, bytes);
    }

    pub fn read(path: &Path) -> Result<Vec<u8>, String> {
        files().get(path).cloned().ok_or_else(|| format!("{}: not fetched", path.display()))
    }

    pub fn exists(path: &Path) -> bool {
        files().contains_key(path)
    }

    pub fn list(path: &Path) -> Result<Vec<PathBuf>, String> {
        let inside: BTreeSet<PathBuf> =
            files().keys().filter_map(|file| Some(path.join(file.strip_prefix(path).ok()?.components().next()?))).collect();
        if inside.is_empty() { Err(format!("{}: nothing of it was fetched", path.display())) } else { Ok(inside.into_iter().collect()) }
    }
}
