//! Two-way NEON Keccak-f\[1600\] for AArch64 with the SHA3 extension.
//!
//! EF's `keccak256` NEON backend uses `EOR3`/`RAX1`/`BCAX` but rotates with `SHL` + `USRA` after a separate `EOR`
//! for θ. Here θ's XOR and ρ's rotation are one `XAR`, so a round is 10 `EOR3` + 5 `RAX1` + 24 `XAR` + 1 `EOR`
//! + 25 `BCAX` + 1 `EOR` (ι): 66 vector ops instead of ~114. Byte-identical to [`primitives::hash::keccak_f`].

use core::arch::aarch64::*;

use primitives::hash::{RC, STATE_LANES};

/// One state lane of two states.
pub type V = uint64x2_t;

/// `rotl(a ^ b, N)` as one `XAR` (`XAR` rotates right by its immediate).
macro_rules! xr {
    ($a:expr, $b:expr, 0) => {
        veorq_u64($a, $b)
    };
    ($a:expr, $b:expr, $n:literal) => {
        vxarq_u64::<{ 64 - $n }>($a, $b)
    };
}

/// One round of θ, ρ, π, χ, ι on two states.
#[inline(always)]
pub fn round(a: &mut [V; STATE_LANES], rc: u64) {
    // SAFETY: the crate is built for a target with sha3 (see the module cfg), and NEON is baseline.
    unsafe {
        let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
        let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
        let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
        let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
        let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);
        // D[x] = C[x-1] ^ rotl(C[x+1], 1).
        let d0 = vrax1q_u64(c4, c1);
        let d1 = vrax1q_u64(c0, c2);
        let d2 = vrax1q_u64(c1, c3);
        let d3 = vrax1q_u64(c2, c4);
        let d4 = vrax1q_u64(c3, c0);
        // B[PI[i]] = rotl(A[i] ^ D[i % 5], RHO[i]); rows of B by output lane.
        let b0 = xr!(a[0], d0, 0);
        let b1 = xr!(a[6], d1, 44);
        let b2 = xr!(a[12], d2, 43);
        let b3 = xr!(a[18], d3, 21);
        let b4 = xr!(a[24], d4, 14);
        let b5 = xr!(a[3], d3, 28);
        let b6 = xr!(a[9], d4, 20);
        let b7 = xr!(a[10], d0, 3);
        let b8 = xr!(a[16], d1, 45);
        let b9 = xr!(a[22], d2, 61);
        let b10 = xr!(a[1], d1, 1);
        let b11 = xr!(a[7], d2, 6);
        let b12 = xr!(a[13], d3, 25);
        let b13 = xr!(a[19], d4, 8);
        let b14 = xr!(a[20], d0, 18);
        let b15 = xr!(a[4], d4, 27);
        let b16 = xr!(a[5], d0, 36);
        let b17 = xr!(a[11], d1, 10);
        let b18 = xr!(a[17], d2, 15);
        let b19 = xr!(a[23], d3, 56);
        let b20 = xr!(a[2], d2, 62);
        let b21 = xr!(a[8], d3, 55);
        let b22 = xr!(a[14], d4, 39);
        let b23 = xr!(a[15], d0, 41);
        let b24 = xr!(a[21], d1, 2);
        // χ: A[x] = B[x] ^ (!B[x+1] & B[x+2]) = BCAX(B[x], B[x+2], B[x+1]).
        a[0] = veorq_u64(vbcaxq_u64(b0, b2, b1), vdupq_n_u64(rc));
        a[1] = vbcaxq_u64(b1, b3, b2);
        a[2] = vbcaxq_u64(b2, b4, b3);
        a[3] = vbcaxq_u64(b3, b0, b4);
        a[4] = vbcaxq_u64(b4, b1, b0);
        a[5] = vbcaxq_u64(b5, b7, b6);
        a[6] = vbcaxq_u64(b6, b8, b7);
        a[7] = vbcaxq_u64(b7, b9, b8);
        a[8] = vbcaxq_u64(b8, b5, b9);
        a[9] = vbcaxq_u64(b9, b6, b5);
        a[10] = vbcaxq_u64(b10, b12, b11);
        a[11] = vbcaxq_u64(b11, b13, b12);
        a[12] = vbcaxq_u64(b12, b14, b13);
        a[13] = vbcaxq_u64(b13, b10, b14);
        a[14] = vbcaxq_u64(b14, b11, b10);
        a[15] = vbcaxq_u64(b15, b17, b16);
        a[16] = vbcaxq_u64(b16, b18, b17);
        a[17] = vbcaxq_u64(b17, b19, b18);
        a[18] = vbcaxq_u64(b18, b15, b19);
        a[19] = vbcaxq_u64(b19, b16, b15);
        a[20] = vbcaxq_u64(b20, b22, b21);
        a[21] = vbcaxq_u64(b21, b23, b22);
        a[22] = vbcaxq_u64(b22, b24, b23);
        a[23] = vbcaxq_u64(b23, b20, b24);
        a[24] = vbcaxq_u64(b24, b21, b20);
    }
}

/// Keccak-f\[1600\] on two states.
#[inline(always)]
pub fn permute(a: &mut [V; STATE_LANES]) {
    for &rc in &RC {
        round(a, rc);
    }
}

/// Two states from two scalar states.
#[inline(always)]
pub fn load2(x: &[u64; STATE_LANES], y: &[u64; STATE_LANES]) -> [V; STATE_LANES] {
    // SAFETY: NEON is baseline.
    core::array::from_fn(|i| unsafe { vcombine_u64(vcreate_u64(x[i]), vcreate_u64(y[i])) })
}

/// The inverse of [`load2`].
#[inline(always)]
pub fn store2(a: &[V; STATE_LANES], x: &mut [u64; STATE_LANES], y: &mut [u64; STATE_LANES]) {
    for i in 0..STATE_LANES {
        // SAFETY: NEON is baseline.
        unsafe {
            x[i] = vgetq_lane_u64::<0>(a[i]);
            y[i] = vgetq_lane_u64::<1>(a[i]);
        }
    }
}

/// Permute `states` two at a time, the odd one out with the scalar permutation.
pub fn keccak_f_many(states: &mut [[u64; STATE_LANES]]) {
    let mut pairs = states.chunks_exact_mut(2);
    for p in &mut pairs {
        let (x, y) = p.split_at_mut(1);
        let mut st = load2(&x[0], &y[0]);
        permute(&mut st);
        store2(&st, &mut x[0], &mut y[0]);
    }
    for s in pairs.into_remainder() {
        primitives::hash::keccak_f(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_scalar_keccak_f() {
        let mut states: Vec<[u64; STATE_LANES]> = (0..7u64)
            .map(|s| core::array::from_fn(|i| (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (s << 40)))
            .collect();
        let mut want = states.clone();
        for s in &mut want {
            primitives::hash::keccak_f(s);
        }
        keccak_f_many(&mut states);
        assert_eq!(states, want);
    }
}
