// name: platform/fs/src/fs_io_tests.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unit tests for non-reallocating `EA-04` secret reads, scrubbing growth on concurrent file
//! expansion, fail-closed `Read` bounds, and ancestor-reparse enforcement in
//! `ensure_local_output_creatable`.

#![cfg(test)]

use std::fs;
use std::io::{self, Read};
#[cfg(windows)]
use std::path::Path;
#[cfg(windows)]
use std::sync::atomic::{AtomicUsize, Ordering as AtomOrd};

#[cfg(windows)]
use liminika_codec::{AclEnforceError, FileAclEnforcer};
use liminika_codec::{CounterNonceSource, PathGuardError, StorageError};

use crate::fs_io::{
    ensure_local_output_creatable, grow_scrubbing_zeroed, read_bounded_from_reader,
    read_secret_seed_into, write_atomic_secret_seed_checked,
};

#[cfg(windows)]
struct AllowAllAclEnforcer {
    calls: std::sync::Arc<AtomicUsize>,
}

#[cfg(windows)]
impl FileAclEnforcer for AllowAllAclEnforcer {
    fn enforce_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
        self.calls.fetch_add(1, AtomOrd::SeqCst);
        Ok(())
    }

    fn verify_owner_only(&self, _path: &Path) -> Result<(), AclEnforceError> {
        self.calls.fetch_add(1, AtomOrd::SeqCst);
        Ok(())
    }
}

/// Scripted [`Read`] source recording the reconstructed base pointer of the destination buffer on
/// every `read()` call so tests can prove zero heap reallocations without `unsafe`.
struct RecordingPtrReader {
    data: Vec<u8>,
    pos: usize,
    chunk_size: usize,
    inject_eintr_at_call: Option<usize>,
    inject_err_at_call: Option<(usize, io::ErrorKind)>,
    return_oversized_n_at_call: Option<usize>,
    calls: usize,
    observed_base_ptrs: Vec<usize>,
}

impl RecordingPtrReader {
    fn new(data: Vec<u8>, chunk_size: usize) -> Self {
        Self {
            data,
            pos: 0,
            chunk_size: chunk_size.max(1),
            inject_eintr_at_call: None,
            inject_err_at_call: None,
            return_oversized_n_at_call: None,
            calls: 0,
            observed_base_ptrs: Vec::new(),
        }
    }
}

impl Read for RecordingPtrReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        let base_addr = (buf.as_ptr() as usize).saturating_sub(self.pos);
        self.observed_base_ptrs.push(base_addr);

        if self.inject_eintr_at_call == Some(self.calls) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "eintr"));
        }
        if let Some((at, kind)) = self.inject_err_at_call
            && at == self.calls
        {
            return Err(io::Error::new(kind, "injected io failure"));
        }
        if self.return_oversized_n_at_call == Some(self.calls) {
            return Ok(buf.len().saturating_add(1));
        }
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let avail = self.data.len() - self.pos;
        let n = avail.min(self.chunk_size).min(buf.len());
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

#[test]
fn secret_read_performs_zero_reallocations_for_seed_bearer_and_large_payloads() {
    for (len, max_bytes, chunk_size) in [
        (32usize, 64u64, 16usize),
        (65usize, 512u64, 32usize),
        (2_048usize, 4_096u64, 512usize),
    ] {
        let payload: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let mut reader = RecordingPtrReader::new(payload.clone(), chunk_size);
        reader.inject_eintr_at_call = Some(2);

        let mut out = Vec::new();
        read_bounded_from_reader(&mut reader, len as u64, max_bytes, &mut out, true)
            .expect("steady-state secret read must succeed");

        assert_eq!(out, payload);
        assert_eq!(
            out.capacity(),
            len + 1,
            "tight initial capacity must equal hinted_len + 1 without doubling"
        );
        assert!(
            reader.observed_base_ptrs.len() >= 3,
            "must exercise chunked reads, EINTR retry, and EOF probe"
        );
        let first_base = reader.observed_base_ptrs[0];
        assert!(
            reader.observed_base_ptrs.iter().all(|&p| p == first_base),
            "destination base pointer shifted during steady-state read: {:?}",
            reader.observed_base_ptrs
        );
        assert_eq!(out.as_ptr() as usize, first_base);
    }
}

#[test]
fn secret_read_concurrent_growth_uses_scrubbing_growth_and_bounds_fail_closed() {
    // 1. Direct proof of `grow_scrubbing_zeroed`: replaced buffer is scrubbed empty while keeping
    //    its original allocation identity, and new buffer holds the copied secret prefix + zeros.
    let mut buf = Vec::with_capacity(16);
    buf.extend_from_slice(&[0x5Au8; 16]);
    let old_ptr = buf.as_ptr() as usize;
    let old = grow_scrubbing_zeroed(&mut buf, 64);
    assert!(old.is_empty(), "displaced buffer must be scrubbed empty");
    assert_eq!(old.as_ptr() as usize, old_ptr);
    assert!(old.capacity() >= 16);
    assert_eq!(buf.len(), 64);
    assert_eq!(&buf[..16], &[0x5Au8; 16]);
    assert!(buf[16..].iter().all(|&b| b == 0));

    // 2. Concurrent growth (`hinted_len = 8 < actual = 80 <= max_bytes = 128`): succeeds via
    //    scrubbing growth helper with intact payload.
    let grown_payload: Vec<u8> = (0..80).map(|i| (i as u8).wrapping_mul(13)).collect();
    let mut reader = RecordingPtrReader::new(grown_payload.clone(), 19);
    let mut out = Vec::new();
    read_bounded_from_reader(&mut reader, 8, 128, &mut out, true)
        .expect("concurrent growth within max_bytes must succeed");
    assert_eq!(out, grown_payload);
    assert!(out.capacity() >= 80 && out.capacity() <= 129);

    // 3. `hinted_len > max_bytes`: fails closed BEFORE any `read()` call and scrubs stale `out`.
    let mut oversized_hint_reader = RecordingPtrReader::new(vec![0xAA; 64], 16);
    let mut stale = vec![0xCCu8; 24];
    let err =
        read_bounded_from_reader(&mut oversized_hint_reader, 64, 32, &mut stale, true).unwrap_err();
    assert_eq!(err, StorageError::LimitExceeded);
    assert_eq!(oversized_hint_reader.calls, 0);
    assert!(stale.is_empty());

    // 4. Live concurrent growth past `max_bytes`: rejects with LimitExceeded and scrubs `out`.
    let mut live_overflow = RecordingPtrReader::new(vec![0xEE; 40], 12);
    let mut out_ovf = Vec::new();
    let ovf_err =
        read_bounded_from_reader(&mut live_overflow, 16, 32, &mut out_ovf, true).unwrap_err();
    assert_eq!(ovf_err, StorageError::LimitExceeded);
    assert!(out_ovf.is_empty());

    // 5. Mid-stream I/O error scrubs `out` across full capacity.
    let mut err_reader = RecordingPtrReader::new(vec![0x77; 48], 16);
    err_reader.inject_err_at_call = Some((2, io::ErrorKind::BrokenPipe));
    let mut out_io = Vec::new();
    let io_err = read_bounded_from_reader(&mut err_reader, 48, 64, &mut out_io, true).unwrap_err();
    assert_eq!(io_err, StorageError::TransientIo(io::ErrorKind::BrokenPipe));
    assert!(out_io.is_empty());

    // 6. Malicious `Read` returning `n > buf.len()` fails closed without panicking and scrubs `out`.
    let mut bad_n_reader = RecordingPtrReader::new(vec![0x33; 32], 16);
    bad_n_reader.return_oversized_n_at_call = Some(1);
    let mut out_bad_n = Vec::new();
    let bad_n_err =
        read_bounded_from_reader(&mut bad_n_reader, 32, 64, &mut out_bad_n, true).unwrap_err();
    assert_eq!(
        bad_n_err,
        StorageError::TransientIo(io::ErrorKind::InvalidData)
    );
    assert!(out_bad_n.is_empty());

    // 7. Zero-ceiling boundary: empty input succeeds; 1-byte input fails closed with LimitExceeded.
    let mut empty_reader = RecordingPtrReader::new(Vec::new(), 1);
    let mut out_zero = Vec::new();
    read_bounded_from_reader(&mut empty_reader, 0, 0, &mut out_zero, true)
        .expect("empty input under max_bytes=0 succeeds");
    assert!(out_zero.is_empty());

    let mut one_byte = RecordingPtrReader::new(vec![0x42], 1);
    assert_eq!(
        read_bounded_from_reader(&mut one_byte, 0, 0, &mut out_zero, true).unwrap_err(),
        StorageError::LimitExceeded
    );
    assert!(out_zero.is_empty());

    // 8. Oversized capacity ceilings (`>= isize::MAX`) fail closed without panicking or reading.
    for (hint, ceiling) in [(isize::MAX as u64, u64::MAX), (u64::MAX, u64::MAX)] {
        let mut huge_reader = RecordingPtrReader::new(vec![0x99; 8], 4);
        let mut out_huge = vec![0xAAu8; 8];
        assert_eq!(
            read_bounded_from_reader(&mut huge_reader, hint, ceiling, &mut out_huge, true)
                .unwrap_err(),
            StorageError::LimitExceeded
        );
        assert_eq!(huge_reader.calls, 0);
        assert!(out_huge.is_empty());
    }
}

#[test]
fn on_disk_secret_seed_and_bearer_reads_allocate_tight_capacity_once() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "liminika_fs_tight_secret_{}_{nanos}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    let nonce = CounterNonceSource::new(91);

    let seed_path = dir.join("ed25519.key");
    let bearer_path = dir.join("gateway.bearer");
    let seed_bytes = [0x4Du8; 32];
    let mut bearer_bytes = vec![b'a'; 64];
    bearer_bytes.push(b'\n');

    #[cfg(windows)]
    let ok_acl = AllowAllAclEnforcer {
        calls: std::sync::Arc::new(AtomicUsize::new(0)),
    };

    #[cfg(windows)]
    {
        write_atomic_secret_seed_checked(&seed_path, &seed_bytes, false, &nonce, &ok_acl)
            .expect("write seed");
        write_atomic_secret_seed_checked(&bearer_path, &bearer_bytes, false, &nonce, &ok_acl)
            .expect("write bearer");
    }
    #[cfg(not(windows))]
    {
        write_atomic_secret_seed_checked(&seed_path, &seed_bytes, false, &nonce)
            .expect("write seed");
        write_atomic_secret_seed_checked(&bearer_path, &bearer_bytes, false, &nonce)
            .expect("write bearer");
    }

    let mut seed_out = Vec::new();
    let mut bearer_out = Vec::new();
    #[cfg(windows)]
    {
        read_secret_seed_into(&seed_path, 64, &mut seed_out, &ok_acl).expect("read seed");
        read_secret_seed_into(&bearer_path, 512, &mut bearer_out, &ok_acl).expect("read bearer");
    }
    #[cfg(not(windows))]
    {
        read_secret_seed_into(&seed_path, 64, &mut seed_out).expect("read seed");
        read_secret_seed_into(&bearer_path, 512, &mut bearer_out).expect("read bearer");
    }

    assert_eq!(seed_out, seed_bytes);
    assert_eq!(seed_out.capacity(), 33);
    assert_eq!(bearer_out, bearer_bytes);
    assert_eq!(bearer_out.capacity(), 66);

    // `ensure_local_output_creatable` rejects ancestor symlinks/junctions BEFORE reporting
    // `AlreadyExists` on an existing target behind the link.
    let target_dir = dir.join("real_target");
    let existing_inside = target_dir.join("existing.key");
    fs::create_dir_all(&target_dir).expect("mkdir target");
    fs::write(&existing_inside, b"occupied").expect("seed occupied");
    let link_dir = dir.join("link_ancestor");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&target_dir, &link_dir).expect("symlink");
    #[cfg(windows)]
    {
        let out = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link_dir.to_string_lossy(),
                &target_dir.to_string_lossy(),
            ])
            .output()
            .expect("cmd mklink /J");
        assert!(
            out.status.success(),
            "mklink /J failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[cfg(any(unix, windows))]
    {
        let direct_through_link = link_dir.join("existing.key");
        assert!(matches!(
            ensure_local_output_creatable(&direct_through_link, false),
            Err(StorageError::PathGuard(
                PathGuardError::SymlinkComponent { .. }
            ))
        ));
        let collapsed_through_link = dir
            .join("nonexistent_prefix")
            .join("..")
            .join("link_ancestor")
            .join("existing.key");
        assert!(matches!(
            ensure_local_output_creatable(&collapsed_through_link, false),
            Err(StorageError::PathGuard(
                PathGuardError::SymlinkComponent { .. }
            ))
        ));
        let _ = fs::remove_dir(&link_dir);
    }

    let _ = fs::remove_dir_all(&dir);
}
