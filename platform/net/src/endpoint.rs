// name: platform/net/src/endpoint.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict numeric loopback-only endpoint validator (`0 std::net`, `0 unsafe`).
//!
//! Accepts strictly literal IPv4 loopback (`127.0.0.0/8`, `port != 0`) or literal IPv6 loopback
//! (`[::1]:<port>`, `port != 0`). Rejects hostnames (including `localhost` to eliminate DNS
//! rebinding), schemes, paths, wildcard `0.0.0.0`, LAN addresses, public IPs, port `0`, and
//! control characters.

use core::fmt;

use liminika_runtime::NetPortError;

/// Validated numeric loopback IP address (`0 std::net` value representation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopbackHost {
    /// IPv4 loopback address (`octets[0] == 127`).
    V4([u8; 4]),
    /// IPv6 loopback address (`::1`).
    V6([u8; 16]),
}

/// Verified numeric loopback endpoint (`is_loopback() && port != 0`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopbackEndpoint {
    host: LoopbackHost,
    port: u16,
}

impl LoopbackEndpoint {
    /// Constructs a validated `127.0.0.1:<port>` endpoint (`port != 0`).
    ///
    /// # Errors
    /// Returns [`NetPortError::InvalidEndpoint`] when `port == 0`.
    #[inline]
    pub const fn ipv4_loopback(port: u16) -> Result<Self, NetPortError> {
        if port == 0 {
            return Err(NetPortError::InvalidEndpoint);
        }
        Ok(Self {
            host: LoopbackHost::V4([127, 0, 0, 1]),
            port,
        })
    }

    /// Constructs a validated `[::1]:<port>` endpoint (`port != 0`).
    ///
    /// # Errors
    /// Returns [`NetPortError::InvalidEndpoint`] when `port == 0`.
    #[inline]
    pub const fn ipv6_loopback(port: u16) -> Result<Self, NetPortError> {
        if port == 0 {
            return Err(NetPortError::InvalidEndpoint);
        }
        Ok(Self {
            host: LoopbackHost::V6([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]),
            port,
        })
    }

    /// Parses a literal numeric loopback endpoint (`127.x.y.z:<port>` or `[::1]:<port>`).
    ///
    /// # Errors
    /// Returns [`NetPortError::InvalidEndpoint`] on hostnames, schemes, port `0`, LAN/public IPs,
    /// or control bytes.
    pub fn parse_numeric_loopback(raw: &str) -> Result<Self, NetPortError> {
        if raw.is_empty()
            || raw
                .bytes()
                .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
            || raw.contains('/')
            || raw.contains('@')
        {
            return Err(NetPortError::InvalidEndpoint);
        }

        if let Some(rest) = raw.strip_prefix('[') {
            let Some((ip_part, port_part)) = rest.split_once("]:") else {
                return Err(NetPortError::InvalidEndpoint);
            };
            let port = parse_nonzero_port(port_part)?;
            let v6 = parse_ipv6_loopback_literal(ip_part)?;
            return Ok(Self {
                host: LoopbackHost::V6(v6),
                port,
            });
        }

        let Some((ip_part, port_part)) = raw.rsplit_once(':') else {
            return Err(NetPortError::InvalidEndpoint);
        };
        if ip_part.contains(':') {
            return Err(NetPortError::InvalidEndpoint);
        }
        let port = parse_nonzero_port(port_part)?;
        let v4 = parse_ipv4_loopback_literal(ip_part)?;
        Ok(Self {
            host: LoopbackHost::V4(v4),
            port,
        })
    }

    /// Returns the validated numeric loopback host address.
    #[inline]
    #[must_use]
    pub const fn host(self) -> LoopbackHost {
        self.host
    }

    /// Returns the non-zero TCP port number.
    #[inline]
    #[must_use]
    pub const fn port(self) -> u16 {
        self.port
    }

    /// Formats the canonical HTTP/1.1 `Host` header value (`127.0.0.1:8080` or `[::1]:8080`).
    #[must_use]
    pub fn host_header_value(self) -> String {
        match self.host {
            LoopbackHost::V4([a, b, c, d]) => format!("{a}.{b}.{c}.{d}:{}", self.port),
            LoopbackHost::V6(_) => format!("[::1]:{}", self.port),
        }
    }
}

impl fmt::Debug for LoopbackEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LoopbackEndpoint({})", self.host_header_value())
    }
}

impl fmt::Display for LoopbackEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.host_header_value())
    }
}

fn parse_nonzero_port(raw: &str) -> Result<u16, NetPortError> {
    if raw.is_empty() || raw.len() > 5 || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(NetPortError::InvalidEndpoint);
    }
    if raw.len() > 1 && raw.starts_with('0') {
        return Err(NetPortError::InvalidEndpoint);
    }
    let port = raw
        .parse::<u16>()
        .map_err(|_| NetPortError::InvalidEndpoint)?;
    if port == 0 {
        return Err(NetPortError::InvalidEndpoint);
    }
    Ok(port)
}

fn parse_ipv4_loopback_literal(raw: &str) -> Result<[u8; 4], NetPortError> {
    let mut octets = [0u8; 4];
    let mut count = 0usize;
    for part in raw.split('.') {
        if count >= 4
            || part.is_empty()
            || part.len() > 3
            || !part.bytes().all(|b| b.is_ascii_digit())
            || (part.len() > 1 && part.starts_with('0'))
        {
            return Err(NetPortError::InvalidEndpoint);
        }
        octets[count] = part
            .parse::<u8>()
            .map_err(|_| NetPortError::InvalidEndpoint)?;
        count += 1;
    }
    if count != 4 || octets[0] != 127 {
        return Err(NetPortError::InvalidEndpoint);
    }
    Ok(octets)
}

fn parse_ipv6_loopback_literal(raw: &str) -> Result<[u8; 16], NetPortError> {
    if raw == "::1" || raw == "0:0:0:0:0:0:0:1" || raw == "0000:0000:0000:0000:0000:0000:0000:0001"
    {
        return Ok([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    }
    Err(NetPortError::InvalidEndpoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_strict_numeric_loopback_and_rejects_dns_lan_public_and_port_zero() {
        let v4 = LoopbackEndpoint::parse_numeric_loopback("127.0.0.1:8080").expect("v4 loopback");
        assert_eq!(v4.host(), LoopbackHost::V4([127, 0, 0, 1]));
        assert_eq!(v4.port(), 8080);
        assert_eq!(v4.host_header_value(), "127.0.0.1:8080");

        let v4_alt =
            LoopbackEndpoint::parse_numeric_loopback("127.0.1.5:11434").expect("127/8 loopback");
        assert_eq!(v4_alt.host(), LoopbackHost::V4([127, 0, 1, 5]));

        let v6 = LoopbackEndpoint::parse_numeric_loopback("[::1]:8080").expect("v6 loopback");
        assert_eq!(v6.port(), 8080);
        assert_eq!(v6.host_header_value(), "[::1]:8080");

        for bad in [
            "",
            "localhost:8080",
            "LOCALHOST:8080",
            "http://127.0.0.1:8080",
            "127.0.0.1:0",
            "[::1]:0",
            "0.0.0.0:8080",
            "192.168.1.10:8080",
            "10.0.0.1:8080",
            "8.8.8.8:8080",
            "[::]:8080",
            "[fe80::1]:8080",
            "[2001:db8::1]:8080",
            "127.0.0.1:8080\r\nX-Inject: 1",
            "127.0.0.1:08080",
            "127.0.0.1",
            "127.0.0.1:99999",
            "127.0.0.01:8080",
            "user@127.0.0.1:8080",
        ] {
            assert_eq!(
                LoopbackEndpoint::parse_numeric_loopback(bad),
                Err(NetPortError::InvalidEndpoint),
                "expected rejection for `{bad}`"
            );
        }
        assert_eq!(
            LoopbackEndpoint::ipv4_loopback(0),
            Err(NetPortError::InvalidEndpoint)
        );
        assert_eq!(
            LoopbackEndpoint::ipv6_loopback(0),
            Err(NetPortError::InvalidEndpoint)
        );
    }
}
