// name: platform/net/src/endpoint.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict numeric loopback-only endpoint validator (`0 std::net`, `0 unsafe`).
//!
//! Accepts strictly literal IPv4 loopback (`127.0.0.0/8`, `port != 0`) or literal IPv6 loopback
//! (`[::1]:<port>`, `port != 0`) for [`LoopbackEndpoint`], plus an explicit [`LoopbackBindSpec`]
//! permitting OS-assigned ephemeral `:0` loopback ports strictly for listener binding. Rejects
//! hostnames (including `localhost` to eliminate DNS rebinding), schemes, paths, wildcard
//! `0.0.0.0` / `::`, LAN addresses, public IPs, and control characters.

use core::fmt;

use liminika_codec::NetError;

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
/// use liminika_platform_net::LoopbackHost;
///
/// let _ = LoopbackHost { inner: () };
/// ```
///
/// 2. Direct enum variant forgery (`V4([8, 8, 8, 8])`) does not exist (`E0599`):
///
/// ```compile_fail,E0599
/// use liminika_platform_net::LoopbackHost;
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
    /// or control bytes.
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

    /// Returns the non-zero TCP port number.
    #[inline]
    #[must_use]
    pub const fn port(self) -> u16 {
        self.port
    }

    /// Formats the canonical HTTP/1.1 `Host` header value (`127.0.0.1:8080` or `[::1]:8080`).
    #[must_use]
    pub fn host_header_value(self) -> String {
        match self.host.ipv4_octets() {
            Some([a, b, c, d]) => format!("{a}.{b}.{c}.{d}:{}", self.port),
            None => format!("[::1]:{}", self.port),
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

/// Verified numeric loopback bind specification for [`crate::TcpLoopbackListener`].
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
    /// allowing `:0` for OS-assigned ephemeral binding while rejecting DNS, wildcards, LAN/public
    /// IPs, schemes, leading zeros, and control characters.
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
    fn accepts_strict_numeric_loopback_and_rejects_dns_lan_public_and_port_zero() {
        let v4 = LoopbackEndpoint::parse_numeric_loopback("127.0.0.1:8080").expect("v4 loopback");
        assert_eq!(v4.host(), LoopbackHost::ipv4_localhost());
        assert_eq!(v4.host().ipv4_octets(), Some([127, 0, 0, 1]));
        assert!(!v4.host().is_ipv6());
        assert_eq!(v4.port(), 8080);
        assert_eq!(v4.host_header_value(), "127.0.0.1:8080");

        let v4_alt =
            LoopbackEndpoint::parse_numeric_loopback("127.0.1.5:11434").expect("127/8 loopback");
        assert_eq!(
            v4_alt.host(),
            LoopbackHost::from_ipv4_octets([127, 0, 1, 5]).expect("127/8 host")
        );

        let v6 = LoopbackEndpoint::parse_numeric_loopback("[::1]:8080").expect("v6 loopback");
        assert_eq!(v6.host(), LoopbackHost::ipv6_loopback());
        assert!(v6.host().is_ipv6());
        assert_eq!(v6.port(), 8080);
        assert_eq!(v6.host_header_value(), "[::1]:8080");

        // Sealed host constructors reject non-loopback octets fail-closed.
        assert_eq!(
            LoopbackHost::from_ipv4_octets([8, 8, 8, 8]),
            Err(NetError::InvalidEndpoint)
        );
        assert_eq!(
            LoopbackHost::from_ipv4_octets([0, 0, 0, 0]),
            Err(NetError::InvalidEndpoint)
        );
        assert_eq!(
            LoopbackHost::from_ipv6_octets([0u8; 16]),
            Err(NetError::InvalidEndpoint)
        );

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
                Err(NetError::InvalidEndpoint),
                "expected rejection for `{bad}`"
            );
        }
        assert_eq!(
            LoopbackEndpoint::ipv4_loopback(0),
            Err(NetError::InvalidEndpoint)
        );
        assert_eq!(
            LoopbackEndpoint::ipv6_loopback(0),
            Err(NetError::InvalidEndpoint)
        );

        // BindSpec accepts explicit non-zero and ephemeral :0 strictly on loopback.
        let eph4 = LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral("127.0.0.1:0")
            .expect("ephemeral v4");
        assert_eq!(eph4, LoopbackBindSpec::ephemeral_ipv4_localhost());
        let eph6 = LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral("[::1]:0")
            .expect("ephemeral v6");
        assert_eq!(eph6, LoopbackBindSpec::ephemeral_ipv6_loopback());
        for bad_bind in [
            "0.0.0.0:0",
            "0.0.0.0:8080",
            "[::]:0",
            "[::]:8080",
            "localhost:0",
            "127.0.0.1:00",
            "192.168.1.1:0",
        ] {
            assert_eq!(
                LoopbackBindSpec::parse_numeric_loopback_allow_ephemeral(bad_bind),
                Err(NetError::InvalidEndpoint),
                "expected bind-spec rejection for `{bad_bind}`"
            );
        }
    }
}
