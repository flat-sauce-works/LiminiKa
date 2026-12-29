// name: substrate/interpretation/runtime/tests/trace_verify_common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared deterministic helpers used by both `trace_verify_replay` and `shadow_replay_and_mirror`
//! integration test binaries (every `pub` item is invoked by both binaries).

use liminika_kernel::{
    KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    POLICY_TAG_LOCAL_ONLY, PolicyTag, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame,
    ScopeMasks, TemporalKind,
};
use liminika_runtime::{
    AeadCipherPort, AeadScheme, CoreCryptoError, DigestPort, GraphBlueprint, HashScheme,
    PageLocator, ParentBinding, RootDomain, SpaceBlueprint, scrub_bytes,
};

pub fn test_scope(focal: u16, read: u16, write: u16) -> ScopeFrame {
    ScopeFrame::from_masks(ScopeMasks { focal, read, write })
}

pub struct DeterministicTestCipher;

fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl DeterministicTestCipher {
    pub fn digest_32(&self, chunks: &[&[u8]]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut h = 0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37));
            for c in chunks {
                h = fnv_mix(h, c);
                h = fnv_mix(h, &(c.len() as u64).to_le_bytes());
            }
            dst.copy_from_slice(&h.to_le_bytes());
        }
        out
    }
}

impl DigestPort for DeterministicTestCipher {
    fn digest_chunks(
        &self,
        scheme: HashScheme,
        chunks: &[&[u8]],
        out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let need = scheme.digest_len();
        if out.len() < need {
            return Err(CoreCryptoError::BufferTooSmall);
        }
        out[..32].copy_from_slice(&self.digest_32(chunks));
        Ok(need)
    }
}

impl AeadCipherPort for DeterministicTestCipher {
    fn seal_in_place(
        &self,
        _scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag_out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let ks = self.digest_32(&[b"KS", key, nonce]);
        for (i, b) in buffer.iter_mut().enumerate() {
            *b ^= ks[i % 32] ^ (i.wrapping_mul(31) as u8);
        }
        let mac = self.digest_32(&[b"MAC", key, nonce, aad, buffer]);
        tag_out[..16].copy_from_slice(&mac[..16]);
        Ok(16)
    }

    fn open_in_place(
        &self,
        _scheme: AeadScheme,
        key: &[u8],
        nonce: &[u8],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8],
    ) -> Result<(), CoreCryptoError> {
        let mac = self.digest_32(&[b"MAC", key, nonce, aad, buffer]);
        if mac[..16] != *tag {
            scrub_bytes(buffer);
            return Err(CoreCryptoError::AuthenticationFailed);
        }
        let ks = self.digest_32(&[b"KS", key, nonce]);
        for (i, b) in buffer.iter_mut().enumerate() {
            *b ^= ks[i % 32] ^ (i.wrapping_mul(31) as u8);
        }
        Ok(())
    }
}

fn make_topology(ports: u8, local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = ports;
    for (i, slot) in topo.ports.iter_mut().enumerate().take(usize::from(ports)) {
        let tag = if local_only {
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY)
        } else {
            PolicyTag::NONE
        };
        let restrict = if local_only {
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
        } else {
            0
        };
        let role = if i == 0 {
            PORT_ROLE_ANCHOR
        } else {
            PORT_ROLE_SUBSPACE
        };
        *slot = PortSpec::new(tag, restrict, role);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    let mask = (1u16 << ports) - 1;
    topo.lanes[0] = LaneSpec::new(mask, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo
}

pub fn build_multi_parent_blueprint(extra_confined_roots: usize) -> GraphBlueprint {
    let bounds = [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
    ];
    let res = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
    let mk = |name: &str,
              parents: Vec<ParentBinding>,
              req_mask: u8,
              local_only: bool,
              sig: u32,
              ports: u8,
              domain: RootDomain| SpaceBlueprint {
        name: name.to_string(),
        parents,
        required_parent_mask: req_mask,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: TemporalKind::Temporal,
        is_local_only: local_only,
        locality_sig_hint: sig,
        space_tag: 1,
        topology: make_topology(ports, local_only),
        bound_specs: bounds,
        residual: res,
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode: None,
        root_domain: Some(domain),
    };

    // S0: guard_a (public root), S1: helper_b (public root),
    // S2: join_child (parents = S0 | S1, required_parents = S0 [mask = 0b01]).
    let mut spaces = vec![
        mk(
            "guard_a",
            Vec::new(),
            0,
            false,
            0x10_10_10_10,
            4,
            RootDomain::State,
        ),
        mk(
            "helper_b",
            Vec::new(),
            0,
            false,
            0x20_20_20_20,
            4,
            RootDomain::Contact,
        ),
        mk(
            "join_child",
            vec![
                ParentBinding { parent: 0, port: 1 },
                ParentBinding { parent: 1, port: 1 },
            ],
            0b01,
            false,
            0x30_30_30_30,
            2,
            RootDomain::State,
        ),
    ];
    for c in 0..extra_confined_roots {
        spaces.push(mk(
            &format!("confined_root_{c}"),
            Vec::new(),
            0,
            true,
            0xA0_00_00_01u32.wrapping_add(c as u32),
            2,
            RootDomain::State,
        ));
    }
    GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}
