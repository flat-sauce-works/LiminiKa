// name: substrate/interpretation/codec/src/loopback.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` strict numeric loopback endpoint and bind-specification value types (`0 std::net`,
//! `0 unsafe`, `0` external deps, WASM-compatible, domain-agnostic).
//!
//! Single-source-of-truth numeric loopback parser shared across `platform/net`, `liminika-llama`,
//! and `liminika-kit::gateway`:
//! - [`LoopbackHost`]: sealed literal IPv4 `127.0.0.0/8` or IPv6 `::1`.
//! - [`LoopbackEndpoint`]: verified numeric loopback host with non-zero port (`1..=65535`).
//! - [`LoopbackBindSpec`]: explicit listener bind specification allowing `:0` for OS-assigned
//!   ephemeral loopback ports without ever weakening [`LoopbackEndpoint`].
//!
//! Rejects hostnames (including `localhost` to eliminate host-name rebinding), schemes, paths, `@`,
//! wildcard `0.0.0.0` / `::`, LAN/public IPs, leading zeros, whitespace, and control bytes.

use core::fmt;

use crate::ports::NetError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LoopbackHostInner {
    V4([u8; 4]),
    V6,
}

/// Sealed validated numeric loopback IP address (`0 std::net` value representation).
///
/// External crates cannot construct non-loopback addresses (`127.0.0.0/8` or `::1` only).
///
/// 1. Raw struct literal construction is rejected (`E0451`):
///
/// ```compile_fail,E0451
/// use liminika_codec::LoopbackHost;
///
/// let _ = LoopbackHost { inner: () };
/// ```
///
/// 2. Direct enum variant forgery (`V4([8, 8, 8, 8])`) does not exist (`E0599`):
///
/// ```compile_fail,E0599
/// use liminika_codec::LoopbackHost;
///
/// let _ = LoopbackHost::V4([8, 8, 8, 8]);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopbackHost {
    inner: LoopbackHostInner,
}

impl LoopbackHost {
    /// Canonical IPv4 loopback host (`127.0.0.1`).
    #[inline]
    #[must_use]
    pub const fn ipv4_localhost() -> Self {
        Self {
            inner: LoopbackHostInner::V4([127, 0, 0, 1]),
        }
    }

    /// Canonical IPv6 loopback host (`::1`).
    #[inline]
    #[must_use]
    pub const fn ipv6_loopback() -> Self {
        Self {
            inner: LoopbackHostInner::V6,
        }
    }

    /// Validates raw IPv4 octets, accepting strictly `127.0.0.0/8`.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidEndpoint`] when `octets[0] != 127`.
    #[inline]
    pub const fn from_ipv4_octets(octets: [u8; 4]) -> Result<Self, NetError> {
        if octets[0] != 127 {
            return Err(NetError::InvalidEndpoint);
        }
        Ok(Self {
            inner: LoopbackHostInner::V4(octets),
        })
    }

    /// Validates raw IPv6 octets, accepting strictly `::1`.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidEndpoint`] when `octets != [0; 15] ++ [1]`.
    #[inline]
    pub const fn from_ipv6_octets(octets: [u8; 16]) -> Result<Self, NetError> {
        let mut i = 0usize;
        while i < 15 {
            if octets[i] != 0 {
                return Err(NetError::InvalidEndpoint);
            }
            i += 1;
        }
        if octets[15] != 1 {
            return Err(NetError::InvalidEndpoint);
        }
        Ok(Self::ipv6_loopback())
    }

    /// Returns IPv4 loopback octets when this host is IPv4 (`127.x.y.z`), or `None` for IPv6 `::1`.
    #[inline]
    #[must_use]
    pub const fn ipv4_octets(self) -> Option<[u8; 4]> {
        match self.inner {
            LoopbackHostInner::V4(octets) => Some(octets),
            LoopbackHostInner::V6 => None,
        }
    }

    /// Returns `true` when this host is IPv6 loopback (`::1`).
    #[inline]
    #[must_use]
    pub const fn is_ipv6(self) -> bool {
        matches!(self.inner, LoopbackHostInner::V6)
    }
}

impl fmt::Debug for LoopbackHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.inner {
            LoopbackHostInner::V4([a, b, c, d]) => write!(f, "LoopbackHost({a}.{b}.{c}.{d})"),
            LoopbackHostInner::V6 => f.write_str("LoopbackHost(::1)"),
        }
    }
}

impl fmt::Display for LoopbackHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.inner {
            LoopbackHostInner::V4([a, b, c, d]) => write!(f, "{a}.{b}.{c}.{d}"),
            LoopbackHostInner::V6 => f.write_str("::1"),
        }
    }
}

/// Verified numeric loopback endpoint (`is_loopback() && port != 0`, `0 std::net`, WASM-clean).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopbackEndpoint {
    host: LoopbackHost,
    port: u16,
}

impl LoopbackEndpoint {
    /// Constructs a validated `127.0.0.1:<port>` endpoint (`port != 0`).
    ///
    /// # Errors
    /// Returns [`NetError::InvalidEndpoint`] when `port == 0`.
    #[inline]
    pub const fn ipv4_loopback(port: u16) -> Result<Self, NetError> {
        Self::from_host_and_port(LoopbackHost::ipv4_localhost(), port)
    }

    /// Constructs a validated `[::1]:<port>` endpoint (`port != 0`).
    ///
    /// # Errors
    /// Returns [`NetError::InvalidEndpoint`] when `port == 0`.
    #[inline]
    pub const fn ipv6_loopback(port: u16) -> Result<Self, NetError> {
        Self::from_host_and_port(LoopbackHost::ipv6_loopback(), port)
    }

    /// Constructs a validated `127.x.y.z:<port>` endpoint (`octets[0] == 127 && port != 0`).
    ///
    /// # Errors
    /// Returns [`NetError::InvalidEndpoint`] when `octets[0] != 127` or `port == 0`.
    #[inline]
    pub const fn from_ipv4_octets(octets: [u8; 4], port: u16) -> Result<Self, NetError> {
        let Ok(host) = LoopbackHost::from_ipv4_octets(octets) else {
            return Err(NetError::InvalidEndpoint);
        };
        Self::from_host_and_port(host, port)
    }

    /// Constructs a validated loopback endpoint from a sealed [`LoopbackHost`] and non-zero port.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidEndpoint`] when `port == 0`.
    #[inline]
    pub const fn from_host_and_port(host: LoopbackHost, port: u16) -> Result<Self, NetError> {
        if port == 0 {
            return Err(NetError::InvalidEndpoint);
        }
        Ok(Self { host, port })
    }

    /// Parses a literal numeric loopback endpoint (`127.x.y.z:<port>` or `[::1]:<port>`).
    ///
    /// # Errors
    /// Returns [`NetError::InvalidEndpoint`] on hostnames, schemes, port `0`, LAN/public IPs,
    /// leading zeros, whitespace, or control bytes.
    pub fn parse_numeric_loopback(raw: &str) -> Result<Self, NetError> {
        let (host, port) = parse_loopback_host_and_port(raw, false)?;
        Self::from_host_and_port(host, port)
    }

    /// Returns the validated numeric loopback host address.
    #[inline]
    #[must_use]
    pub const fn host(self) -> LoopbackHost {
        self.host
    }

    /// Returns IPv4 loopback octets when IPv4, or `None` for IPv6 `[::1]`.
    #[inline]
    #[must_use]
    pub const fn ipv4_octets(self) -> Option<[u8; 4]> {
        self.host.ipv4_octets()
    }

    /// Returns `true` when this endpoint is IPv6 `[::1]`.
    #[inline]
    #[must_use]
    pub const fn is_ipv6(self) -> bool {
        self.host.is_ipv6()
    }

    /// Returns the non-zero numeric port number.
    #[inline]
    #[must_use]
    pub const fn port(self) -> u16 {
        self.port
    }

    /// Formats the canonical `host:port` authority value (`127.0.0.1:8080` or `[::1]:8080`).
    #[must_use]
    pub fn authority_string(self) -> String {
        match self.host.ipv4_octets() {
            Some([a, b, c, d]) => format!("{a}.{b}.{c}.{d}:{}", self.port),
            None => format!("[::1]:{}", self.port),
        }
    }

    /// Returns `true` strictly when `raw_host` parses as this exact numeric loopback endpoint.
    #[must_use]
    pub fn matches_host_header(self, raw_host: &str) -> bool {
        Self::parse_numeric_loopback(raw_host) == Ok(self)
    }
}

impl fmt::Debug for LoopbackEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LoopbackEndpoint({})", self.authority_string())
    }
}

impl fmt::Display for LoopbackEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.authority_string())
    }
}

/// Verified numeric loopback bind specification allowing `:0` for OS-assigned ephemeral ports.
///
/// Separates OS-assigned ephemeral `:0` listener binding from connected/resolved non-zero
/// [`LoopbackEndpoint`] values so client endpoint validation never accepts port `0`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopbackBindSpec {
    host: LoopbackHost,
    port: u16,
}

impl LoopbackBindSpec {
    /// Creates a bind specification targeting an explicit non-zero [`LoopbackEndpoint`].
    #[inline]
    #[must_use]
    pub const fn from_endpoint(endpoint: LoopbackEndpoint) -> Self {
        Self {
            host: endpoint.host(),
            port: endpoint.port(),
        }
    }

    /// Creates an OS-assigned ephemeral bind specification on `127.0.0.1:0`.
    #[inline]
    #[must_use]
    pub const fn ephemeral_ipv4_localhost() -> Self {
        Self {
            host: LoopbackHost::ipv4_localhost(),
            port: 0,
        }
    }

    /// Creates an OS-assigned ephemeral bind specification on `[::1]:0`.
    #[inline]
    #[must_use]
    pub const fn ephemeral_ipv6_loopback() -> Self {
        Self {
            host: LoopbackHost::ipv6_loopback(),
            port: 0,
        }
    }

    /// Creates an OS-assigned ephemeral bind specification on a sealed [`LoopbackHost`].
    #[inline]
    #[must_use]
    pub const fn ephemeral_on(host: LoopbackHost) -> Self {
        Self { host, port: 0 }
    }

    /// Parses a literal numeric loopback bind address (`127.x.y.z:<port>` or `[::1]:<port>`),
    /// allowing `:0` for OS-assigned ephemeral binding while rejecting hostnames, wildcards,
    /// LAN/public IPs, schemes, leading zeros, and control characters.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidEndpoint`] on any non-loopback or malformed address.
    pub fn parse_numeric_loopback_allow_ephemeral(raw: &str) -> Result<Self, NetError> {
        let (host, port) = parse_loopback_host_and_port(raw, true)?;
        Ok(Self { host, port })
    }

    /// Returns the sealed numeric loopback host.
    #[inline]
    #[must_use]
    pub const fn host(self) -> LoopbackHost {
        self.host
    }

    /// Returns the requested bind port (`0` selects an OS-assigned ephemeral loopback port).
    #[inline]
    #[must_use]
    pub const fn port(self) -> u16 {
        self.port
    }
}

impl fmt::Debug for LoopbackBindSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.host.ipv4_octets() {
            Some([a, b, c, d]) => write!(f, "LoopbackBindSpec({a}.{b}.{c}.{d}:{})", self.port),
            None => write!(f, "LoopbackBindSpec([::1]:{})", self.port),
        }
    }
}

fn parse_loopback_host_and_port(
    raw: &str,
    allow_port_zero: bool,
) -> Result<(LoopbackHost, u16), NetError> {
    if raw.is_empty()
        || raw
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
        || raw.contains('/')
        || raw.contains('@')
    {
        return Err(NetError::InvalidEndpoint);
    }

    if let Some(rest) = raw.strip_prefix('[') {
        let Some((ip_part, port_part)) = rest.split_once("]:") else {
            return Err(NetError::InvalidEndpoint);
        };
        let port = parse_port(port_part, allow_port_zero)?;
        let v6 = parse_ipv6_loopback_literal(ip_part)?;
        let host = LoopbackHost::from_ipv6_octets(v6)?;
        return Ok((host, port));
    }

    let Some((ip_part, port_part)) = raw.rsplit_once(':') else {
        return Err(NetError::InvalidEndpoint);
    };
    if ip_part.contains(':') {
        return Err(NetError::InvalidEndpoint);
    }
    let port = parse_port(port_part, allow_port_zero)?;
    let v4 = parse_ipv4_loopback_literal(ip_part)?;
    let host = LoopbackHost::from_ipv4_octets(v4)?;
    Ok((host, port))
}

fn parse_port(raw: &str, allow_zero: bool) -> Result<u16, NetError> {
    if raw.is_empty() || raw.len() > 5 || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(NetError::InvalidEndpoint);
    }
    if raw.len() > 1 && raw.starts_with('0') {
        return Err(NetError::InvalidEndpoint);
    }
    let port = raw.parse::<u16>().map_err(|_| NetError::InvalidEndpoint)?;
    if !allow_zero && port == 0 {
        return Err(NetError::InvalidEndpoint);
    }
    Ok(port)
}

fn parse_ipv4_loopback_literal(raw: &str) -> Result<[u8; 4], NetError> {
    let mut octets = [0u8; 4];
    let mut count = 0usize;
    for part in raw.split('.') {
        if count >= 4
            || part.is_empty()
            || part.len() > 3
            || !part.bytes().all(|b| b.is_ascii_digit())
            || (part.len() > 1 && part.starts_with('0'))
        {
            return Err(NetError::InvalidEndpoint);
        }
        octets[count] = part.parse::<u8>().map_err(|_| NetError::InvalidEndpoint)?;
        count += 1;
    }
    if count != 4 || octets[0] != 127 {
        return Err(NetError::InvalidEndpoint);
    }
    Ok(octets)
}

fn parse_ipv6_loopback_literal(raw: &str) -> Result<[u8; 16], NetError> {
    if raw == "::1" || raw == "0:0:0:0:0:0:0:1" || raw == "0000:0000:0000:0000:0000:0000:0000:0001"
    {
        return Ok([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    }
    Err(NetError::InvalidEndpoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_r1_loopback_endpoint_and_bind_spec_enforces_strict_numeric_grammar() {
        let v4 = LoopbackEndpoint::parse_numeric_loopback("127.0.0.1:8080").expect("v4");
        assert_eq!(v4.host(), LoopbackHost::ipv4_localhost());
        assert_eq!(v4.ipv4_octets(), Some([127, 0, 0, 1]));
        assert!(!v4.is_ipv6());
        assert_eq!(v4.port(), 8080);
        assert_eq!(v4.authority_string(), "127.0.0.1:8080");
        assert_eq!(format!("{v4}"), "127.0.0.1:8080");
        assert_eq!(format!("{v4:?}"), "LoopbackEndpoint(127.0.0.1:8080)");
        assert!(v4.matches_host_header("127.0.0.1:8080"));
        assert!(!v4.matches_host_header("localhost:8080"));
        assert_eq!(
            LoopbackEndpoint::from_ipv4_octets([127, 0, 1, 5], 11434)
                .expect("127/8")
                .authority_string(),
            "127.0.1.5:11434"
        );
        assert_eq!(
            LoopbackEndpoint::from_ipv4_octets([10, 0, 0, 1], 8080),
            Err(NetError::InvalidEndpoint)
        );
        assert_eq!(
            LoopbackEndpoint::from_ipv4_octets([127, 0, 0, 1], 0),
            Err(NetError::InvalidEndpoint)
        );

        let v6 = LoopbackEndpoint::parse_numeric_loopback("[::1]:9090").expect("v6");
        assert!(v6.is_ipv6());
        assert_eq!(v6.ipv4_octets(), None);
        assert_eq!(v6.authority_string(), "[::1]:9090");
        assert!(v6.matches_host_header("[0:0:0:0:0:0:0:1]:9090"));

        let spec = LoopbackBindSpec::from_endpoint(v4);
        assert_eq!(spec.host(), LoopbackHost::ipv4_localhost());
        assert_eq!(spec.port(), 8080);
        let eph = LoopbackBindSpec::ephemeral_on(LoopbackHost::ipv6_loopback());
        assert_eq!(eph, LoopbackBindSpec::ephemeral_ipv6_loopback());
        assert_eq!(format!("{eph:?}"), "LoopbackBindSpec([::1]:0)");
        assert_eq!(
            LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral("127.0.0.1:0"),
            Ok(LoopbackBindSpec::ephemeral_ipv4_localhost())
        );
        assert_eq!(
            LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral("0.0.0.0:0"),
            Err(NetError::InvalidEndpoint)
        );
    }
}
