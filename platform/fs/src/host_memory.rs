// name: platform/fs/src/host_memory.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-ASCII, zero-`unsafe`, zero-float host system memory parser and Linux `/proc/meminfo`
//! probe (`0 std::fs` in this module; file I/O delegates strictly to [`crate::fs_io`]).
//!
//! Preserves partial observation (`total_mib` and `available_mib` are independent `Option<u64>`
//! members) and fails closed to unobserved (`None`) rather than collapsing missing or invalid
//! inputs to `0`.

use crate::fs_io::{MAX_PROC_MEMINFO_BYTES, read_linux_proc_meminfo_bounded};

/// Anonymous, pure-integer host system memory reading in MiB (`Copy`, `0` float, `0` PII).
///
/// Unobserved axes stay `None` (`Lacuna::Unobserved`) and are never collapsed to `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct HostMemoryReading {
    /// Total physical host memory in MiB (`Some(v)` strictly when `v > 0`), or `None`.
    pub total_mib: Option<u64>,
    /// Available physical host memory in MiB (`<= total_mib` when both are present), or `None`.
    pub available_mib: Option<u64>,
}

impl HostMemoryReading {
    /// Fully unobserved host memory reading (`None` on both axes).
    pub const UNOBSERVED: Self = Self {
        total_mib: None,
        available_mib: None,
    };

    /// Returns `true` iff neither `total_mib` nor `available_mib` was observed.
    #[inline]
    #[must_use]
    pub const fn is_unobserved(&self) -> bool {
        self.total_mib.is_none() && self.available_mib.is_none()
    }
}

/// Parses one `/proc/meminfo` value tail (after `Key:`) expecting `<unsigned_int> kB`.
///
/// Rejects negative signs, `+`, non-ASCII digits, `u64` overflow, missing or unrecognized units
/// (only `kB` / `KB` / `KiB` are accepted so byte/MiB/GiB units are never silently mis-scaled), and
/// trailing segments.
fn parse_meminfo_kib_value(rest: &[u8]) -> Option<u64> {
    let trimmed = trim_ascii_ws(rest);
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed
        .split(|&b| matches!(b, b' ' | b'\t'))
        .filter(|tok| !tok.is_empty());
    let num_bytes = parts.next()?;
    let unit_bytes = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if !matches!(unit_bytes, b"kB" | b"KB" | b"KiB") {
        return None;
    }
    parse_ascii_u64(num_bytes)
}

#[inline]
fn trim_ascii_ws(mut bytes: &[u8]) -> &[u8] {
    while let Some(&first) = bytes.first() {
        if matches!(first, b' ' | b'\t' | b'\r' | b'\n') {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = bytes.last() {
        if matches!(last, b' ' | b'\t' | b'\r' | b'\n') {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

fn parse_ascii_u64(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut acc: u64 = 0;
    for &b in bytes {
        let digit = u64::from(b - b'0');
        acc = acc.checked_mul(10)?.checked_add(digit)?;
    }
    Some(acc)
}

/// Parses Linux `/proc/meminfo` raw ASCII bytes into an anonymous [`HostMemoryReading`] in MiB.
///
/// Conversion uses conservative integer right-shift (`kib >> 10`). Fails closed to
/// [`HostMemoryReading::UNOBSERVED`] when:
/// - `MemTotal:` is absent, malformed, duplicated, or converts to `0 MiB`,
/// - `MemAvailable:` is malformed or duplicated,
/// - `MemAvailable` exceeds `MemTotal` (in either KiB or converted MiB).
///
/// When `MemTotal:` is valid (`> 0 MiB`) and `MemAvailable:` is absent, returns partial
/// observation `(Some(total_mib), None)`.
#[must_use]
pub fn parse_linux_proc_meminfo(raw: &[u8]) -> HostMemoryReading {
    let mut total_kib: Option<u64> = None;
    let mut avail_kib: Option<u64> = None;

    for raw_line in raw.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if let Some(rest) = line.strip_prefix(b"MemTotal:") {
            if total_kib.is_some() {
                return HostMemoryReading::UNOBSERVED;
            }
            let Some(val) = parse_meminfo_kib_value(rest) else {
                return HostMemoryReading::UNOBSERVED;
            };
            total_kib = Some(val);
        } else if let Some(rest) = line.strip_prefix(b"MemAvailable:") {
            if avail_kib.is_some() {
                return HostMemoryReading::UNOBSERVED;
            }
            let Some(val) = parse_meminfo_kib_value(rest) else {
                return HostMemoryReading::UNOBSERVED;
            };
            avail_kib = Some(val);
        }
    }

    let Some(t_kib) = total_kib else {
        return HostMemoryReading::UNOBSERVED;
    };
    let total_mib = t_kib >> 10;
    if total_mib == 0 {
        return HostMemoryReading::UNOBSERVED;
    }

    let available_mib = match avail_kib {
        Some(a_kib) => {
            if a_kib > t_kib {
                return HostMemoryReading::UNOBSERVED;
            }
            let a_mib = a_kib >> 10;
            if a_mib > total_mib {
                return HostMemoryReading::UNOBSERVED;
            }
            Some(a_mib)
        }
        None => None,
    };

    HostMemoryReading {
        total_mib: Some(total_mib),
        available_mib,
    }
}

/// Probes anonymous physical host system memory in MiB without `unsafe` code or panics.
///
/// Reads bounded `/proc/meminfo` on Linux; returns [`HostMemoryReading::UNOBSERVED`] without
/// touching the filesystem on non-Linux operating systems.
#[must_use]
pub fn probe_host_memory_mib() -> HostMemoryReading {
    match read_linux_proc_meminfo_bounded(MAX_PROC_MEMINFO_BYTES) {
        Some(bytes) => parse_linux_proc_meminfo(&bytes),
        None => HostMemoryReading::UNOBSERVED,
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HostMemoryReading>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_meminfo_parser_converts_kib_to_mib_and_preserves_partial_observation() {
        let sample = b"MemTotal:       32768000 kB\n\
                       MemFree:         4096000 kB\n\
                       MemAvailable:   18432512 kB\n\
                       Buffers:          512000 kB\n";
        let reading = parse_linux_proc_meminfo(sample);
        assert_eq!(reading.total_mib, Some(32_768_000 >> 10));
        assert_eq!(reading.available_mib, Some(18_432_512 >> 10));
        assert!(!reading.is_unobserved());

        // Partial observation: MemTotal valid, MemAvailable absent (e.g. minimal procfs).
        let partial = b"MemTotal:       16384000 kB\r\nMemFree:         2048000 kB\r\n";
        let partial_reading = parse_linux_proc_meminfo(partial);
        assert_eq!(partial_reading.total_mib, Some(16_384_000 >> 10));
        assert_eq!(partial_reading.available_mib, None);

        // Zero available is a valid boundary observation when total > 0.
        let zero_avail = b"MemTotal: 4096 kB\nMemAvailable: 0 kB\n";
        let zero_avail_reading = parse_linux_proc_meminfo(zero_avail);
        assert_eq!(zero_avail_reading.total_mib, Some(4));
        assert_eq!(zero_avail_reading.available_mib, Some(0));

        // Non-UTF-8 unrelated lines do not disturb ASCII MemTotal / MemAvailable extraction.
        let mixed = b"Junk:\xff\xfe\nMemTotal: 8192 kB\nMemAvailable: 4096 KiB\n";
        let mixed_reading = parse_linux_proc_meminfo(mixed);
        assert_eq!(mixed_reading.total_mib, Some(8));
        assert_eq!(mixed_reading.available_mib, Some(4));
    }

    #[test]
    fn proc_meminfo_parser_fails_closed_on_zero_total_inconsistency_bad_units_and_overflow() {
        let cases: &[&[u8]] = &[
            b"",
            b"MemFree: 1024 kB\n",
            b"MemAvailable: 1024 kB\n",
            b"MemTotal: 0 kB\nMemAvailable: 0 kB\n",
            b"MemTotal: 1023 kB\nMemAvailable: 512 kB\n",
            b"MemTotal: 8192 kB\nMemAvailable: 8193 kB\n",
            b"MemTotal: 8192 MB\nMemAvailable: 4096 MB\n",
            b"MemTotal: 8192\nMemAvailable: 4096\n",
            b"MemTotal: -8192 kB\nMemAvailable: 4096 kB\n",
            b"MemTotal: +8192 kB\nMemAvailable: 4096 kB\n",
            b"MemTotal: 8192 kB extra\nMemAvailable: 4096 kB\n",
            b"MemTotal: 99999999999999999999999999 kB\n",
            b"MemTotal: 8192 kB\nMemTotal: 16384 kB\n",
            b"MemTotal: 8192 kB\nMemAvailable: 1024 kB\nMemAvailable: 2048 kB\n",
            b"MemTotal: 8192 kB\nMemAvailable: bad kB\n",
        ];
        for raw in cases {
            assert_eq!(
                parse_linux_proc_meminfo(raw),
                HostMemoryReading::UNOBSERVED,
                "expected fail-closed UNOBSERVED for {raw:?}"
            );
        }

        // u64::MAX KiB shifts cleanly without overflow.
        let max_kib = format!("MemTotal: {} kB\nMemAvailable: {} kB\n", u64::MAX, u64::MAX);
        let max_res = parse_linux_proc_meminfo(max_kib.as_bytes());
        assert_eq!(max_res.total_mib, Some(u64::MAX >> 10));
        assert_eq!(max_res.available_mib, Some(u64::MAX >> 10));
    }

    #[test]
    fn probe_host_memory_mib_is_panic_free_on_all_targets() {
        let reading = probe_host_memory_mib();
        if let (Some(total), Some(avail)) = (reading.total_mib, reading.available_mib) {
            assert!(total > 0);
            assert!(avail <= total);
        }
        #[cfg(not(target_os = "linux"))]
        assert_eq!(reading, HostMemoryReading::UNOBSERVED);
    }
}
