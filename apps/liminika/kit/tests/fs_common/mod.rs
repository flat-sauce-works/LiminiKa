// name: apps/liminika/kit/tests/fs_common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared collision-safe RAII temporary directory guard for `feature = "native"` integration
//! tests under `apps/liminika/kit/tests/` (`0 #[allow]`, deterministic cleanup on panic).

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static KIT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Collision-safe RAII temporary directory guard removing its directory tree unconditionally on
/// `Drop` (including unwinds).
pub struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    /// Creates a fresh isolated temporary directory tagged with `label`.
    pub fn new(label: &str) -> Self {
        let seq = KIT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let salt = RandomState::new().hash_one((pid, seq, std::thread::current().id(), label));
        let path = std::env::temp_dir().join(format!("lmnk_kit_{label}_{pid}_{seq}_{salt:016x}"));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create isolated temp dir");
        Self { path }
    }

    /// Borrows the isolated temporary directory path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}
