// name: apps/liminika/kit/src/gateway/security.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Transport-agnostic reusable inbound security boundary (`0 std::net`, `0` HTTP wire parser
//! dependency, `0` external deps, `0 unsafe`, WASM-compatible).
//!
//! External HTTP libraries, WASM host bridges, and this crate's reference HTTP/1.1 engine all
//! route through [`InboundSecurityPolicy::authorize_request`] strictly BEFORE reading any
//! request body, enforcing:
//! - Strict numeric loopback `Host` header parity (`127.x.y.z:<port>` / `[::1]:<port>`).
//! - Unconditional `Origin` rejection (`403`, zero CORS headers emitted).
//! - Strict `Sec-Fetch-Site` rejection for any value other than `"none"` (`403`).
//! - Self-contained `EA-04` constant-time Bearer token verification (`401`, `0` new `declassify`).
//! - Pre-body payload ceiling enforcement (`413`).
//! - Mandatory outbound security headers and CR/LF/NUL injection refusal.

use core::fmt;
use core::hint::black_box;
use std::io::Read;

use liminika_runtime::{scrub_bytes, scrub_slot_in_place, scrub_vec_capacity};

use crate::gateway::GatewayError;

/// Maximum permitted length in bytes for a [`ConfinedInboundBearerToken`].
pub const MAX_INBOUND_BEARER_TOKEN_BYTES: usize = 256;

/// Default maximum permitted request body size (`64 KiB`).
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024;

/// Hard upper ceiling on configurable request body size (`1 MiB`).
pub const HARD_MAX_BODY_BYTES: usize = 1024 * 1024;

/// Mandatory security headers attached unconditionally to every gateway response.
pub const MANDATORY_SECURITY_HEADERS: &[(&str, &str)] = &[
    ("X-Content-Type-Options", "nosniff"),
    ("Cache-Control", "no-store"),
];

/// Strictly `Copy`, zero-`String` pre-body security rejection reason (`EA-04` monitored).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SecurityReject {
    /// Missing, malformed, non-loopback, or mismatched `Host` header (`403 Forbidden`).
    ForbiddenHost,
    /// Request carried an `Origin` header (`403 Forbidden`, cross-site blocked with zero CORS).
    CrossSiteOrigin,
    /// Request carried a `Sec-Fetch-Site` header with a value other than `"none"` (`403 Forbidden`).
    CrossSiteFetchMetadata,
    /// Missing, malformed, or mismatched `Authorization: Bearer <secret>` credential (`401`).
    Unauthorized,
    /// Declared `Content-Length` exceeded the policy ceiling (`413 Payload Too Large`).
    PayloadTooLarge,
}

impl SecurityReject {
    /// Returns the canonical HTTP status code for this rejection.
    #[inline]
    #[must_use]
    pub const fn http_status_code(self) -> u16 {
        match self {
            Self::ForbiddenHost | Self::CrossSiteOrigin | Self::CrossSiteFetchMetadata => 403,
            Self::Unauthorized => 401,
            Self::PayloadTooLarge => 413,
        }
    }

    /// Returns the canonical HTTP/1.1 reason phrase for this rejection.
    #[inline]
    #[must_use]
    pub const fn reason_phrase(self) -> &'static str {
        match self {
            Self::ForbiddenHost | Self::CrossSiteOrigin | Self::CrossSiteFetchMetadata => {
                "Forbidden"
            }
            Self::Unauthorized => "Unauthorized",
            Self::PayloadTooLarge => "Payload Too Large",
        }
    }
}

impl fmt::Display for SecurityReject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForbiddenHost => f.write_str("forbidden or mismatched Host header"),
            Self::CrossSiteOrigin => f.write_str("cross-site Origin header rejected"),
            Self::CrossSiteFetchMetadata => f.write_str("cross-site Sec-Fetch-Site rejected"),
            Self::Unauthorized => f.write_str("missing or invalid Bearer authorization"),
            Self::PayloadTooLarge => f.write_str("declared payload exceeds configured ceiling"),
        }
    }
}

impl std::error::Error for SecurityReject {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ExpectedHostKind {
    V4([u8; 4]),
    V6,
}

/// Validated numeric loopback `Host` expectation (`127.x.y.z:<port>` or `[::1]:<port>`,
/// `port != 0`), keeping zero differential interpretation against `platform/net::LoopbackEndpoint`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpectedLoopbackHost {
    kind: ExpectedHostKind,
    port: u16,
}

impl ExpectedLoopbackHost {
    /// Constructs an expected `127.0.0.1:<port>` numeric loopback host (`port != 0`).
    ///
    /// # Errors
    /// Returns [`GatewayError::InvalidEndpoint`] when `port == 0`.
    #[inline]
    pub const fn ipv4_loopback(port: u16) -> Result<Self, GatewayError> {
        Self::from_ipv4_octets([127, 0, 0, 1], port)
    }

    /// Constructs an expected `[::1]:<port>` numeric loopback host (`port != 0`).
    ///
    /// # Errors
    /// Returns [`GatewayError::InvalidEndpoint`] when `port == 0`.
    #[inline]
    pub const fn ipv6_loopback(port: u16) -> Result<Self, GatewayError> {
        if port == 0 {
            return Err(GatewayError::InvalidEndpoint);
        }
        Ok(Self {
            kind: ExpectedHostKind::V6,
            port,
        })
    }

    /// Constructs an expected `127.x.y.z:<port>` numeric loopback host (`octets[0] == 127 && port != 0`).
    ///
    /// # Errors
    /// Returns [`GatewayError::InvalidEndpoint`] on non-loopback octets or port `0`.
    #[inline]
    pub const fn from_ipv4_octets(octets: [u8; 4], port: u16) -> Result<Self, GatewayError> {
        if octets[0] != 127 || port == 0 {
            return Err(GatewayError::InvalidEndpoint);
        }
        Ok(Self {
            kind: ExpectedHostKind::V4(octets),
            port,
        })
    }

    /// Projects a verified physical `LoopbackEndpoint` without re-parsing (`feature = "serve"`).
    ///
    /// # Errors
    /// Returns [`GatewayError::InvalidEndpoint`] if endpoint invariants fail closed.
    #[cfg(feature = "serve")]
    #[inline]
    pub const fn from_loopback_endpoint(
        ep: liminika_platform_net::LoopbackEndpoint,
    ) -> Result<Self, GatewayError> {
        match ep.host().ipv4_octets() {
            Some(octets) => Self::from_ipv4_octets(octets, ep.port()),
            None => Self::ipv6_loopback(ep.port()),
        }
    }

    /// Parses a literal numeric loopback host (`127.x.y.z:<port>` or `[::1]:<port>`) with the
    /// exact grammar enforced by `platform/net::LoopbackEndpoint::parse_numeric_loopback`.
    ///
    /// # Errors
    /// Returns [`GatewayError::InvalidEndpoint`] on hostnames (`localhost`), wildcards, LAN/public
    /// IPs, schemes, userinfo, port `0`, leading zeros, or control bytes.
    pub fn parse_numeric_loopback(raw: &str) -> Result<Self, GatewayError> {
        if raw.is_empty()
            || raw
                .bytes()
                .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
            || raw.contains('/')
            || raw.contains('@')
        {
            return Err(GatewayError::InvalidEndpoint);
        }

        if let Some(rest) = raw.strip_prefix('[') {
            let Some((ip_part, port_part)) = rest.split_once("]:") else {
                return Err(GatewayError::InvalidEndpoint);
            };
            let port = parse_nonzero_port(port_part)?;
            if ip_part == "::1"
                || ip_part == "0:0:0:0:0:0:0:1"
                || ip_part == "0000:0000:0000:0000:0000:0000:0000:0001"
            {
                return Self::ipv6_loopback(port);
            }
            return Err(GatewayError::InvalidEndpoint);
        }

        let Some((ip_part, port_part)) = raw.rsplit_once(':') else {
            return Err(GatewayError::InvalidEndpoint);
        };
        if ip_part.contains(':') {
            return Err(GatewayError::InvalidEndpoint);
        }
        let port = parse_nonzero_port(port_part)?;
        let octets = parse_ipv4_loopback_octets(ip_part)?;
        Self::from_ipv4_octets(octets, port)
    }

    /// Returns IPv4 octets when IPv4 loopback, or `None` for IPv6 `[::1]`.
    #[inline]
    #[must_use]
    pub const fn ipv4_octets(self) -> Option<[u8; 4]> {
        match self.kind {
            ExpectedHostKind::V4(octets) => Some(octets),
            ExpectedHostKind::V6 => None,
        }
    }

    /// Returns `true` when this expected host is IPv6 `[::1]`.
    #[inline]
    #[must_use]
    pub const fn is_ipv6(self) -> bool {
        matches!(self.kind, ExpectedHostKind::V6)
    }

    /// Returns the non-zero port number.
    #[inline]
    #[must_use]
    pub const fn port(self) -> u16 {
        self.port
    }

    /// Formats the canonical HTTP/1.1 `Host` header value (`127.0.0.1:8080` or `[::1]:8080`).
    #[must_use]
    pub fn canonical_host_header(self) -> String {
        match self.kind {
            ExpectedHostKind::V4([a, b, c, d]) => format!("{a}.{b}.{c}.{d}:{}", self.port),
            ExpectedHostKind::V6 => format!("[::1]:{}", self.port),
        }
    }

    /// Returns `true` strictly when `raw_host` parses as the exact expected numeric loopback host
    /// and port (rejecting DNS names, leading zeros, mismatched ports, or extra characters).
    #[must_use]
    pub fn matches_host_header(self, raw_host: &str) -> bool {
        Self::parse_numeric_loopback(raw_host) == Ok(self)
    }
}

impl fmt::Debug for ExpectedLoopbackHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ExpectedLoopbackHost({})", self.canonical_host_header())
    }
}

impl fmt::Display for ExpectedLoopbackHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_host_header())
    }
}

/// Self-contained Move-only `EA-04` Bearer credential with redacted `Debug`, full-capacity `Drop`
/// zeroization, and fixed-iteration constant-time verification (`0` new `declassify` calls).
///
/// 1. Move-only ownership prevents accidental copying (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_kit::ConfinedInboundBearerToken;
///
/// fn consume(_: ConfinedInboundBearerToken) {}
/// fn reject_reuse(tok: ConfinedInboundBearerToken) {
///     consume(tok);
///     consume(tok);
/// }
/// ```
///
/// 2. Short-circuit equality (`PartialEq`) is intentionally absent (`E0369`):
///
/// ```compile_fail,E0369
/// use liminika_kit::ConfinedInboundBearerToken;
///
/// fn reject_eq(a: ConfinedInboundBearerToken, b: ConfinedInboundBearerToken) -> bool {
///     a == b
/// }
/// ```
pub struct ConfinedInboundBearerToken {
    bytes: [u8; MAX_INBOUND_BEARER_TOKEN_BYTES],
    len: usize,
}

impl ConfinedInboundBearerToken {
    /// Constructs a validated [`ConfinedInboundBearerToken`] from owned UTF-8/ASCII token bytes
    /// (`1..=MAX_INBOUND_BEARER_TOKEN_BYTES`, visible ASCII `0x21..=0x7E` only).
    ///
    /// Copies the validated secret into a fixed-length stack/struct buffer and immediately scrubs
    /// the caller's `Vec<u8>` across its full allocation capacity on both success and failure.
    ///
    /// # Errors
    /// Returns [`GatewayError::InvalidBearerToken`] on empty, oversized, whitespace, CR/LF, NUL,
    /// control, or non-ASCII bytes.
    pub fn from_bytes(mut bytes: Vec<u8>) -> Result<Self, GatewayError> {
        let valid = !bytes.is_empty()
            && bytes.len() <= MAX_INBOUND_BEARER_TOKEN_BYTES
            && bytes.iter().all(|&b| (0x21..=0x7E).contains(&b));
        if !valid {
            scrub_vec_capacity(&mut bytes);
            return Err(GatewayError::InvalidBearerToken);
        }
        let mut fixed = [0u8; MAX_INBOUND_BEARER_TOKEN_BYTES];
        let len = bytes.len();
        fixed[..len].copy_from_slice(&bytes);
        scrub_vec_capacity(&mut bytes);
        Ok(Self { bytes: fixed, len })
    }

    /// Constructs a validated [`ConfinedInboundBearerToken`] directly from a `&str` slice with zero
    /// intermediate heap copy of the secret.
    ///
    /// # Errors
    /// Returns [`GatewayError::InvalidBearerToken`] on invalid token syntax or length.
    pub fn from_str_checked(raw: &str) -> Result<Self, GatewayError> {
        let bytes = raw.as_bytes();
        let valid = !bytes.is_empty()
            && bytes.len() <= MAX_INBOUND_BEARER_TOKEN_BYTES
            && bytes.iter().all(|&b| (0x21..=0x7E).contains(&b));
        if !valid {
            return Err(GatewayError::InvalidBearerToken);
        }
        let mut fixed = [0u8; MAX_INBOUND_BEARER_TOKEN_BYTES];
        let len = bytes.len();
        fixed[..len].copy_from_slice(bytes);
        Ok(Self { bytes: fixed, len })
    }

    /// Compares `candidate` against the stored secret in fixed-iteration constant time without
    /// short-circuiting or secret-length branching.
    #[must_use]
    pub fn verify_raw_token(&self, candidate: &[u8]) -> bool {
        let expected_len = self.len;
        let cand_len = candidate.len();
        let mut diff: usize = expected_len ^ cand_len;

        // Always scan MAX_INBOUND_BEARER_TOKEN_BYTES iterations reading `self.bytes[i]`
        // unconditionally (zero-padded past `self.len`) so secret length never controls a branch.
        let mut i = 0usize;
        while i < MAX_INBOUND_BEARER_TOKEN_BYTES {
            let e = self.bytes[i];
            let c = if i < cand_len { candidate[i] } else { 0 };
            diff |= usize::from(e ^ c);
            i += 1;
        }
        black_box(diff) == 0 && expected_len > 0 && cand_len <= MAX_INBOUND_BEARER_TOKEN_BYTES
    }

    /// Verifies an HTTP `Authorization` header (`Bearer <secret>`) in constant time.
    #[must_use]
    pub fn verify_authorization_header(&self, raw_header: Option<&str>) -> bool {
        let Some(header) = raw_header else {
            // Execute full fixed-length scan against empty slice so missing-header timing matches.
            let _ = self.verify_raw_token(&[]);
            return false;
        };
        let Some(candidate) = header.strip_prefix("Bearer ") else {
            let _ = self.verify_raw_token(&[]);
            return false;
        };
        let syntax_ok =
            !candidate.is_empty() && candidate.bytes().all(|b| (0x21..=0x7E).contains(&b));
        let matched = self.verify_raw_token(candidate.as_bytes());
        syntax_ok && matched
    }
}

impl fmt::Debug for ConfinedInboundBearerToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedInboundBearerToken([REDACTED])")
    }
}

impl Drop for ConfinedInboundBearerToken {
    fn drop(&mut self) {
        scrub_bytes(&mut self.bytes);
        scrub_slot_in_place(&mut self.len, 0);
    }
}

/// Move-only `EA-04` reusable byte buffer that scrubs its entire allocation capacity on every
/// reset (`scrub_and_reset`) and on `Drop` so sensitive headers and bodies leave zero RAM residue.
pub struct ConfinedByteBuffer {
    buf: Vec<u8>,
}

impl ConfinedByteBuffer {
    /// Allocates an empty buffer with initial capacity `cap`.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    /// Appends one byte if `self.len() < limit`, scrubbing any replaced heap allocation if the
    /// buffer must grow.
    ///
    /// # Errors
    /// Returns [`GatewayError::HeaderLimitExceeded`] when `self.len() >= limit`.
    pub fn push_byte(&mut self, byte: u8, limit: usize) -> Result<(), GatewayError> {
        if self.buf.len() >= limit {
            return Err(GatewayError::HeaderLimitExceeded);
        }
        if self.buf.len() == self.buf.capacity() {
            let next_cap = self.buf.capacity().saturating_mul(2).max(64).min(limit);
            let mut grown = Vec::with_capacity(next_cap);
            grown.extend_from_slice(&self.buf);
            let mut old = core::mem::replace(&mut self.buf, grown);
            scrub_vec_capacity(&mut old);
        }
        self.buf.push(byte);
        Ok(())
    }

    /// Reads exactly `len` bytes from `reader` into this buffer, failing closed on EOF or timeout.
    ///
    /// # Errors
    /// Returns [`GatewayError::TimedOut`], [`GatewayError::MalformedRequest`] (unexpected EOF),
    /// or [`GatewayError::Io`].
    pub fn read_exact_from<R: Read>(
        &mut self,
        reader: &mut R,
        len: usize,
    ) -> Result<(), GatewayError> {
        self.scrub_and_reset();
        if len == 0 {
            return Ok(());
        }
        if len > self.buf.capacity() {
            let mut old = core::mem::replace(&mut self.buf, Vec::with_capacity(len));
            scrub_vec_capacity(&mut old);
        }
        self.buf.resize(len, 0);
        let mut read_total = 0usize;
        while read_total < len {
            match reader.read(&mut self.buf[read_total..len]) {
                Ok(0) => {
                    self.scrub_and_reset();
                    return Err(GatewayError::MalformedRequest);
                }
                Ok(n) => read_total += n,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                    ) =>
                {
                    self.scrub_and_reset();
                    return Err(GatewayError::TimedOut);
                }
                Err(err) => {
                    self.scrub_and_reset();
                    return Err(GatewayError::Io(err.kind()));
                }
            }
        }
        Ok(())
    }

    /// Scopes crate-internal read access to populated bytes inside a closure so no raw slice can
    /// outlive the request turn before [`Self::scrub_and_reset`] runs.
    #[inline]
    pub(crate) fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        f(&self.buf)
    }

    /// Returns the number of populated bytes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` when empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Zero-scrubs the ENTIRE allocated capacity (`0..capacity`) without releasing the allocation,
    /// then resets length to `0` for safe Keep-Alive buffer reuse.
    pub fn scrub_and_reset(&mut self) {
        scrub_vec_capacity(&mut self.buf);
    }
}

impl fmt::Debug for ConfinedByteBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedByteBuffer([REDACTED])")
    }
}

impl Drop for ConfinedByteBuffer {
    fn drop(&mut self) {
        scrub_vec_capacity(&mut self.buf);
    }
}

/// Transport-agnostic pre-body metadata passed into [`InboundSecurityPolicy::authorize_request`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InboundRequestMeta<'a> {
    /// Raw `Host` header value (`None` when missing).
    pub host: Option<&'a str>,
    /// `true` when any `Origin` header appeared (regardless of value).
    pub has_origin: bool,
    /// Raw `Sec-Fetch-Site` header value (`None` when absent).
    pub sec_fetch_site: Option<&'a str>,
    /// Raw `Authorization` header value (`None` when absent).
    pub authorization: Option<&'a str>,
    /// Declared `Content-Length` in bytes (`0` when absent).
    pub content_length: usize,
}

/// Sealed zero-size witness minted strictly by [`InboundSecurityPolicy::authorize_request`] once
/// `Host`, cross-site defenses, constant-time Bearer auth, and body ceiling all pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthorizedRequestGuard {
    _sealed: (),
}

/// Reusable pre-body security policy decoupled from HTTP wire parsing.
///
/// Callers plugging in external HTTP frameworks or WASM hosts construct one
/// [`InboundSecurityPolicy`] and validate every incoming request via [`Self::authorize_request`]
/// before reading any body bytes.
pub struct InboundSecurityPolicy {
    expected_host: ExpectedLoopbackHost,
    bearer_token: ConfinedInboundBearerToken,
    max_body_bytes: usize,
}

impl InboundSecurityPolicy {
    /// Constructs a fail-closed inbound security policy requiring exact numeric loopback `Host`,
    /// cross-site header rejection, constant-time Bearer authentication, and a bounded body ceiling.
    ///
    /// # Errors
    /// Returns [`GatewayError::InvalidConfig`] when `max_body_bytes > HARD_MAX_BODY_BYTES`.
    pub fn new(
        expected_host: ExpectedLoopbackHost,
        bearer_token: ConfinedInboundBearerToken,
        max_body_bytes: usize,
    ) -> Result<Self, GatewayError> {
        if max_body_bytes > HARD_MAX_BODY_BYTES {
            return Err(GatewayError::InvalidConfig);
        }
        Ok(Self {
            expected_host,
            bearer_token,
            max_body_bytes,
        })
    }

    /// Returns the expected numeric loopback host.
    #[inline]
    #[must_use]
    pub const fn expected_host(&self) -> ExpectedLoopbackHost {
        self.expected_host
    }

    /// Returns the configured maximum request body byte ceiling.
    #[inline]
    #[must_use]
    pub const fn max_body_bytes(&self) -> usize {
        self.max_body_bytes
    }

    /// Validates pre-body security invariants in deterministic fail-closed order:
    /// 1. Strict numeric loopback `Host` match (`403`).
    /// 2. Unconditional `Origin` rejection (`403`, zero CORS).
    /// 3. Strict `Sec-Fetch-Site == "none"` enforcement when present (`403`).
    /// 4. Constant-time Bearer token verification (`401`).
    /// 5. Declared `Content-Length <= max_body_bytes` (`413`).
    ///
    /// # Errors
    /// Returns [`SecurityReject`] on the first failed check without reading body bytes.
    pub fn authorize_request(
        &self,
        meta: &InboundRequestMeta<'_>,
    ) -> Result<AuthorizedRequestGuard, SecurityReject> {
        let Some(host) = meta.host else {
            return Err(SecurityReject::ForbiddenHost);
        };
        if !self.expected_host.matches_host_header(host) {
            return Err(SecurityReject::ForbiddenHost);
        }
        if meta.has_origin {
            return Err(SecurityReject::CrossSiteOrigin);
        }
        if let Some(sfs) = meta.sec_fetch_site
            && !sfs.eq_ignore_ascii_case("none")
        {
            return Err(SecurityReject::CrossSiteFetchMetadata);
        }
        if !self
            .bearer_token
            .verify_authorization_header(meta.authorization)
        {
            return Err(SecurityReject::Unauthorized);
        }
        if meta.content_length > self.max_body_bytes {
            return Err(SecurityReject::PayloadTooLarge);
        }
        Ok(AuthorizedRequestGuard { _sealed: () })
    }
}

impl fmt::Debug for InboundSecurityPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "InboundSecurityPolicy {{ expected_host: {:?}, bearer_token: {:?}, max_body_bytes: {} }}",
            self.expected_host, self.bearer_token, self.max_body_bytes
        )
    }
}

/// Returns `true` when `b` is a valid RFC 9110 HTTP token character (`tchar`).
#[inline]
#[must_use]
pub const fn is_rfc9110_tchar(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'#'
            | b'$'
            | b'%'
            | b'&'
            | b'\''
            | b'*'
            | b'+'
            | b'-'
            | b'.'
            | b'^'
            | b'_'
            | b'`'
            | b'|'
            | b'~'
            | b'0'..=b'9'
            | b'A'..=b'Z'
            | b'a'..=b'z'
    )
}

/// Validates an outbound HTTP header value against CR, LF, NUL, and forbidden control bytes.
///
/// # Errors
/// Returns [`GatewayError::HeaderInjection`] if `value` contains disallowed control bytes.
pub(crate) fn validate_outbound_header_value(value: &str) -> Result<(), GatewayError> {
    if value
        .bytes()
        .any(|b| b == b'\r' || b == b'\n' || b == 0 || (b < 0x20 && b != b'\t') || b == 0x7F)
    {
        return Err(GatewayError::HeaderInjection);
    }
    Ok(())
}

/// Validates an application-supplied outbound HTTP header name and value against CR/LF/NUL
/// injection, invalid `tchar` names, forbidden control bytes, and security/framing header
/// overrides (including `Content-Type`).
///
/// # Errors
/// Returns [`GatewayError::HeaderInjection`] if validation fails.
pub fn validate_outbound_header(name: &str, value: &str) -> Result<(), GatewayError> {
    if name.is_empty() || !name.bytes().all(is_rfc9110_tchar) {
        return Err(GatewayError::HeaderInjection);
    }
    validate_outbound_header_value(value)?;
    // Forbid handlers from overriding security, framing, Content-Type, or CORS headers.
    let reserved = name.eq_ignore_ascii_case("content-length")
        || name.eq_ignore_ascii_case("content-type")
        || name.eq_ignore_ascii_case("transfer-encoding")
        || name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("x-content-type-options")
        || name.eq_ignore_ascii_case("cache-control")
        || name
            .as_bytes()
            .get(..15)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"access-control-"));
    if reserved {
        return Err(GatewayError::HeaderInjection);
    }
    Ok(())
}

/// Validates an outbound SSE `event:` or `id:` label against CR, LF, NUL, and control characters.
///
/// # Errors
/// Returns [`GatewayError::HeaderInjection`] if `raw` contains CR, LF, NUL, or ASCII controls.
pub fn validate_sse_label(raw: &str) -> Result<(), GatewayError> {
    if raw
        .bytes()
        .any(|b| b == b'\r' || b == b'\n' || b == 0 || b < 0x20 || b == 0x7F)
    {
        return Err(GatewayError::HeaderInjection);
    }
    Ok(())
}

/// Validates outbound SSE `data:` payload bytes against CR (`\r`) and NUL (`\0`) injection
/// (`\n` line breaks are safely prefixed line-by-line with `data: ` by the SSE writer).
///
/// # Errors
/// Returns [`GatewayError::HeaderInjection`] when `raw` contains `\r` or `\0`.
pub fn validate_sse_data(raw: &str) -> Result<(), GatewayError> {
    if raw.bytes().any(|b| b == b'\r' || b == 0) {
        return Err(GatewayError::HeaderInjection);
    }
    Ok(())
}

fn parse_nonzero_port(raw: &str) -> Result<u16, GatewayError> {
    if raw.is_empty() || raw.len() > 5 || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(GatewayError::InvalidEndpoint);
    }
    if raw.len() > 1 && raw.starts_with('0') {
        return Err(GatewayError::InvalidEndpoint);
    }
    let port = raw
        .parse::<u16>()
        .map_err(|_| GatewayError::InvalidEndpoint)?;
    if port == 0 {
        return Err(GatewayError::InvalidEndpoint);
    }
    Ok(port)
}

fn parse_ipv4_loopback_octets(raw: &str) -> Result<[u8; 4], GatewayError> {
    let mut octets = [0u8; 4];
    let mut count = 0usize;
    for part in raw.split('.') {
        if count >= 4
            || part.is_empty()
            || part.len() > 3
            || !part.bytes().all(|b| b.is_ascii_digit())
            || (part.len() > 1 && part.starts_with('0'))
        {
            return Err(GatewayError::InvalidEndpoint);
        }
        octets[count] = part
            .parse::<u8>()
            .map_err(|_| GatewayError::InvalidEndpoint)?;
        count += 1;
    }
    if count != 4 || octets[0] != 127 {
        return Err(GatewayError::InvalidEndpoint);
    }
    Ok(octets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confined_byte_buffer_and_bearer_token_scrub_in_place() {
        let mut cbuf = ConfinedByteBuffer::with_capacity(32);
        for &b in b"CANARY_SECRET_BODY_1234" {
            cbuf.push_byte(b, 32).expect("push");
        }
        assert_eq!(cbuf.with_bytes(<[u8]>::len), 23);
        cbuf.scrub_and_reset();
        assert!(cbuf.is_empty());
        assert_eq!(cbuf.buf.capacity(), 32);

        // Verify drop-path scrubbing on ConfinedInboundBearerToken directly via explicit scrub call.
        let mut tok =
            ConfinedInboundBearerToken::from_str_checked("canary-bearer-xyz").expect("tok");
        assert!(tok.verify_authorization_header(Some("Bearer canary-bearer-xyz")));
        assert!(!tok.verify_authorization_header(None));
        assert!(!tok.verify_authorization_header(Some("Basic Zm9vOmJhcg==")));
        assert_eq!(
            validate_outbound_header("Content-Type", "text/html"),
            Err(GatewayError::HeaderInjection)
        );
        scrub_bytes(&mut tok.bytes);
        tok.len = 0;
        assert!(tok.bytes.iter().all(|&b| b == 0));
    }
}
