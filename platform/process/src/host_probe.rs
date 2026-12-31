// name: platform/process/src/host_probe.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-ASCII, zero-`unsafe`, zero-float host physical resource subprocess probes (`0 std::process`,
//! `0 std::fs`, `0 std::env`, `0 std::time` in this module; executable resolution and bounded
//! subprocess execution delegate strictly to [`crate::acl`] and [`crate::launcher`]).
//!
//! Exposes strictly anonymous integer MiB `Copy` readings (`0` device names, `0` driver strings,
//! `0` hostnames, `0` executable paths, `0` stderr text).

/// Bounded timeout (`2,000 ms`) for read-only physical host resource probes.
#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
const HOST_PROBE_TIMEOUT_MS: u32 = 2_000;

/// Bounded stdout ceiling (`16 KiB`) for read-only physical host resource probes.
#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
const HOST_PROBE_MAX_STDOUT_BYTES: usize = 16 * 1024;

/// Anonymous, pure-integer device memory reading in MiB (`Copy`, `0` float, `0` PII).
///
/// Unobserved axes stay `None` (`Lacuna::Unobserved`) and are never collapsed to `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct DeviceMemoryReading {
    /// Free device memory in MiB (`<= total_mib` when both are present), or `None`.
    pub free_mib: Option<u64>,
    /// Total device memory in MiB (`Some(v)` strictly when `v > 0`), or `None`.
    pub total_mib: Option<u64>,
}

impl DeviceMemoryReading {
    /// Fully unobserved device memory reading (`None` on both axes).
    pub const UNOBSERVED: Self = Self {
        free_mib: None,
        total_mib: None,
    };

    /// Returns `true` iff neither `free_mib` nor `total_mib` was observed.
    #[inline]
    #[must_use]
    pub const fn is_unobserved(&self) -> bool {
        self.free_mib.is_none() && self.total_mib.is_none()
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CsvMetricCell {
    Value(u64),
    UnobservedSentinel,
    Invalid,
}

fn parse_csv_metric_column(raw: &[u8]) -> CsvMetricCell {
    let trimmed = trim_ascii_ws(raw);
    if trimmed.is_empty() {
        return CsvMetricCell::Invalid;
    }
    if trimmed.eq_ignore_ascii_case(b"[not supported]")
        || trimmed.eq_ignore_ascii_case(b"not supported")
        || trimmed.eq_ignore_ascii_case(b"[n/a]")
        || trimmed.eq_ignore_ascii_case(b"n/a")
    {
        return CsvMetricCell::UnobservedSentinel;
    }
    match parse_ascii_u64(trimmed) {
        Some(v) => CsvMetricCell::Value(v),
        None => CsvMetricCell::Invalid,
    }
}

/// Parses single-line ASCII output of `sysctl -n hw.memsize` (total bytes) into total MiB using
/// conservative integer right-shift (`bytes >> 20`).
///
/// Fails closed (`None`) on empty input, multiple non-empty lines, signed/non-digit values,
/// `u64` overflow, or total `< 1 MiB`.
#[must_use]
pub fn parse_sysctl_hw_memsize(raw: &[u8]) -> Option<u64> {
    let mut selected: Option<&[u8]> = None;
    for raw_line in raw.split(|&b| b == b'\n') {
        let trimmed = trim_ascii_ws(raw_line);
        if trimmed.is_empty() {
            continue;
        }
        if selected.is_some() {
            return None;
        }
        selected = Some(trimmed);
    }
    let bytes = parse_ascii_u64(selected?)?;
    let total_mib = bytes >> 20;
    if total_mib == 0 {
        return None;
    }
    Some(total_mib)
}

/// Parses pure-ASCII CSV output of
/// `nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits` into an
/// anonymous [`DeviceMemoryReading`] in MiB.
///
/// # Multi-Device Deterministic Rule
/// Evaluates strictly the **first non-empty row (primary device index `0`)** and never sums free
/// or total memory across multiple devices. Summing across devices would inflate reported
/// headroom for single-device workloads, and selecting a secondary idle device would mask memory
/// pressure on the active primary device.
///
/// Fails closed to [`DeviceMemoryReading::UNOBSERVED`] on missing rows, column count `!= 2`,
/// non-integer/negative/overflow values, `total_mib == 0`, or `free_mib > total_mib`. Explicit
/// driver sentinels (`[Not Supported]`, `N/A`) preserve partial observation (`None` on that axis).
#[must_use]
pub fn parse_nvidia_smi_memory_csv(raw: &[u8]) -> DeviceMemoryReading {
    let Some(first_line) = raw
        .split(|&b| b == b'\n')
        .map(trim_ascii_ws)
        .find(|line| !line.is_empty())
    else {
        return DeviceMemoryReading::UNOBSERVED;
    };

    let mut cols = first_line.split(|&b| b == b',');
    let Some(free_col) = cols.next() else {
        return DeviceMemoryReading::UNOBSERVED;
    };
    let Some(total_col) = cols.next() else {
        return DeviceMemoryReading::UNOBSERVED;
    };
    if cols.next().is_some() {
        return DeviceMemoryReading::UNOBSERVED;
    }

    let free_mib = match parse_csv_metric_column(free_col) {
        CsvMetricCell::Value(v) => Some(v),
        CsvMetricCell::UnobservedSentinel => None,
        CsvMetricCell::Invalid => return DeviceMemoryReading::UNOBSERVED,
    };
    let total_mib = match parse_csv_metric_column(total_col) {
        CsvMetricCell::Value(v) => Some(v),
        CsvMetricCell::UnobservedSentinel => None,
        CsvMetricCell::Invalid => return DeviceMemoryReading::UNOBSERVED,
    };

    if let Some(total) = total_mib {
        if total == 0 {
            return DeviceMemoryReading::UNOBSERVED;
        }
        if let Some(free) = free_mib
            && free > total
        {
            return DeviceMemoryReading::UNOBSERVED;
        }
    }

    DeviceMemoryReading {
        free_mib,
        total_mib,
    }
}

/// Probes total physical host memory in MiB on macOS via verified `/usr/sbin/sysctl -n hw.memsize`
/// (`None` on non-macOS operating systems, missing binary, timeout, or parse failure).
///
/// Available host memory is intentionally left unobserved (`None`) on macOS rather than relying
/// on fragile human-oriented `vm_stat` text output.
#[must_use]
pub fn probe_host_memory_total_mib() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let sysctl = crate::acl::resolve_trusted_unix_probe(&["/usr/sbin/sysctl"])?;
        let raw = crate::launcher::run_bounded_ascii_probe(
            &sysctl,
            &["-n", "hw.memsize"],
            HOST_PROBE_TIMEOUT_MS,
            HOST_PROBE_MAX_STDOUT_BYTES,
        )?;
        parse_sysctl_hw_memsize(&raw)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Probes anonymous primary compute device memory (`free_mib`, `total_mib`) in MiB via a verified
/// system `nvidia-smi` binary (`DeviceMemoryReading::UNOBSERVED` when unavailable, unsupported,
/// timed out, or malformed; never panics and never invokes a shell or `PATH` lookup).
///
/// Note: rejects leaf symlinks fail-closed under CWE-426 defense (`validate_executable_path`).
#[must_use]
pub fn probe_device_memory_mib() -> DeviceMemoryReading {
    #[cfg(windows)]
    let exe = crate::acl::resolve_trusted_nvidia_smi();
    #[cfg(target_os = "linux")]
    let exe = crate::acl::resolve_trusted_unix_probe(&[
        "/usr/bin/nvidia-smi",
        "/usr/local/bin/nvidia-smi",
        "/bin/nvidia-smi",
    ]);
    #[cfg(not(any(windows, target_os = "linux")))]
    let exe: Option<std::path::PathBuf> = None;

    #[cfg(any(windows, target_os = "linux"))]
    {
        let Some(path) = exe else {
            return DeviceMemoryReading::UNOBSERVED;
        };
        let Some(raw) = crate::launcher::run_bounded_ascii_probe(
            &path,
            &[
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            HOST_PROBE_TIMEOUT_MS,
            HOST_PROBE_MAX_STDOUT_BYTES,
        ) else {
            return DeviceMemoryReading::UNOBSERVED;
        };
        parse_nvidia_smi_memory_csv(&raw)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = exe;
        DeviceMemoryReading::UNOBSERVED
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DeviceMemoryReading>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sysctl_hw_memsize_parser_converts_bytes_to_mib_and_fails_closed() {
        // 32 GiB exact -> 32,768 MiB.
        assert_eq!(parse_sysctl_hw_memsize(b"34359738368\n"), Some(32_768));
        // 16 GiB + 512 KiB truncates conservatively via >> 20.
        assert_eq!(parse_sysctl_hw_memsize(b"  17180393472 \r\n"), Some(16_384));
        // u64::MAX shifts safely without overflow.
        let max_str = format!("{}\n", u64::MAX);
        assert_eq!(
            parse_sysctl_hw_memsize(max_str.as_bytes()),
            Some(u64::MAX >> 20)
        );

        for bad in [
            b"" as &[u8],
            b"   \n",
            b"0\n",
            b"1048575\n",
            b"-17179869184\n",
            b"+17179869184\n",
            b"17179869184\n8589934592\n",
            b"17179869184 bytes\n",
            b"9999999999999999999999999999\n",
            b"not_a_number\n",
        ] {
            assert_eq!(
                parse_sysctl_hw_memsize(bad),
                None,
                "expected None for {bad:?}"
            );
        }
    }

    #[test]
    fn nvidia_smi_csv_parser_handles_single_multi_gpu_partial_and_malformed_rows() {
        // Standard single-device row.
        assert_eq!(
            parse_nvidia_smi_memory_csv(b"9711, 12282\r\n"),
            DeviceMemoryReading {
                free_mib: Some(9_711),
                total_mib: Some(12_282),
            }
        );

        // Multi-device output selects primary device 0 and NEVER sums across rows.
        assert_eq!(
            parse_nvidia_smi_memory_csv(b"\n  1024, 12282\n23500, 24576\n"),
            DeviceMemoryReading {
                free_mib: Some(1_024),
                total_mib: Some(12_282),
            }
        );

        // Zero free memory is valid when total > 0 (critical saturation).
        assert_eq!(
            parse_nvidia_smi_memory_csv(b"0, 8192\n"),
            DeviceMemoryReading {
                free_mib: Some(0),
                total_mib: Some(8_192),
            }
        );

        // Driver-reported [Not Supported] / N/A preserves partial observation on the other axis.
        assert_eq!(
            parse_nvidia_smi_memory_csv(b"[Not Supported], 12282\n"),
            DeviceMemoryReading {
                free_mib: None,
                total_mib: Some(12_282),
            }
        );
        assert_eq!(
            parse_nvidia_smi_memory_csv(b"4096, N/A\n"),
            DeviceMemoryReading {
                free_mib: Some(4_096),
                total_mib: None,
            }
        );
        assert_eq!(
            parse_nvidia_smi_memory_csv(b"[N/A], [Not Supported]\n"),
            DeviceMemoryReading::UNOBSERVED
        );

        // Malformed, inconsistent (free > total), zero total, float, signed, or overflow fail closed.
        for bad in [
            b"" as &[u8],
            b"   \r\n",
            b"12282\n",
            b"1024, 12282, 50\n",
            b"0, 0\n",
            b"12283, 12282\n",
            b"-100, 12282\n",
            b"1024.5, 12282\n",
            b"1024 MiB, 12282 MiB\n",
            b"NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n",
            b"99999999999999999999999999, 12282\n",
            b"abc, 12282\n",
            b", 12282\n",
        ] {
            assert_eq!(
                parse_nvidia_smi_memory_csv(bad),
                DeviceMemoryReading::UNOBSERVED,
                "expected UNOBSERVED for {bad:?}"
            );
        }
    }

    #[test]
    fn live_host_probes_never_panic_and_enforce_consistency_invariants() {
        let mem_total = probe_host_memory_total_mib();
        if let Some(total) = mem_total {
            assert!(total > 0);
        }
        #[cfg(not(target_os = "macos"))]
        assert_eq!(mem_total, None);

        let dev = probe_device_memory_mib();
        if let Some(total) = dev.total_mib {
            assert!(total > 0);
            if let Some(free) = dev.free_mib {
                assert!(free <= total);
            }
        }
    }
}
