// name: platform/net/src/endpoint.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict numeric loopback-only endpoint re-exports (`0 std::net`, `0 unsafe`).
//!
//! Single-source-of-truth numeric loopback value types ([`LoopbackHost`], [`LoopbackEndpoint`],
//! [`LoopbackBindSpec`]) live in pure `R1` `liminika_codec::loopback` and are re-exported here
//! so `platform/net`, `liminika-llama`, and `liminika-kit::gateway` share one parser with zero
//! differential interpretation.

pub use liminika_codec::{LoopbackBindSpec, LoopbackEndpoint, LoopbackHost};

#[cfg(test)]
mod tests {
    use liminika_codec::NetError;

    use super::*;

    #[test]
    fn accepts_strict_numeric_loopback_and_rejects_dns_lan_public_and_port_zero() {
        let v4 = LoopbackEndpoint::parse_numeric_loopback("127.0.0.1:8080").expect("v4 loopback");
        assert_eq!(v4.host(), LoopbackHost::ipv4_localhost());
        assert_eq!(v4.host().ipv4_octets(), Some([127, 0, 0, 1]));
        assert!(!v4.host().is_ipv6());
        assert_eq!(v4.port(), 8080);
        assert_eq!(v4.authority_string(), "127.0.0.1:8080");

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
        assert_eq!(v6.authority_string(), "[::1]:8080");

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
