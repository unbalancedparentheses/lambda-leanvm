//! Keccak-f[1600], Keccak-384 (48-byte digest, 104-byte rate, 128-bit BHT QROM collision),
//! and a domain-separated Duplex Sponge Transcript for E256 challenges + PoW grinding.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::field::E256;

/// Keccak-384 sponge rate in bytes (13 lanes = 104 bytes; capacity = 96 bytes = 768 bits).
pub const KECCAK384_RATE: usize = 104;
/// Keccak-384 digest length in bytes (6 lanes = 48 bytes = 384 bits -> 128-bit BHT QROM).
pub const DIGEST_BYTES: usize = 48;

pub type Digest384 = [u8; DIGEST_BYTES];

/// Global permutation counter (for exact benchmark instrumentation).
static PERM_COUNTER: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn reset_keccak_count() {
    PERM_COUNTER.store(0, Ordering::Relaxed);
}

#[inline]
pub fn keccak_count() -> u64 {
    PERM_COUNTER.load(Ordering::Relaxed)
}

const RC: [u64; 24] = [
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
];

#[inline]
pub fn add_keccak_count(n: u64) {
    PERM_COUNTER.fetch_add(n, Ordering::Relaxed);
}

/// Raw uncounted Keccak-f[1600] 24-round permutation (zero atomic contention inside parallel loops).
#[inline]
pub fn keccak_f1600_raw(s: &mut [u64; 25]) {
    for &rc in &RC {
        // Theta
        let c0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20];
        let c1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];
        let c2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22];
        let c3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];
        let c4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];

        let d0 = c4 ^ c1.rotate_left(1);
        let d1 = c0 ^ c2.rotate_left(1);
        let d2 = c1 ^ c3.rotate_left(1);
        let d3 = c2 ^ c4.rotate_left(1);
        let d4 = c3 ^ c0.rotate_left(1);

        s[0] ^= d0; s[5] ^= d0; s[10] ^= d0; s[15] ^= d0; s[20] ^= d0;
        s[1] ^= d1; s[6] ^= d1; s[11] ^= d1; s[16] ^= d1; s[21] ^= d1;
        s[2] ^= d2; s[7] ^= d2; s[12] ^= d2; s[17] ^= d2; s[22] ^= d2;
        s[3] ^= d3; s[8] ^= d3; s[13] ^= d3; s[18] ^= d3; s[23] ^= d3;
        s[4] ^= d4; s[9] ^= d4; s[14] ^= d4; s[19] ^= d4; s[24] ^= d4;

        // Rho + Pi
        let mut b = [0u64; 25];
        b[0] = s[0];
        b[10] = s[1].rotate_left(1);
        b[20] = s[2].rotate_left(62);
        b[5] = s[3].rotate_left(28);
        b[15] = s[4].rotate_left(27);
        b[16] = s[5].rotate_left(36);
        b[1] = s[6].rotate_left(44);
        b[11] = s[7].rotate_left(6);
        b[21] = s[8].rotate_left(55);
        b[6] = s[9].rotate_left(20);
        b[7] = s[10].rotate_left(3);
        b[17] = s[11].rotate_left(10);
        b[2] = s[12].rotate_left(43);
        b[12] = s[13].rotate_left(25);
        b[22] = s[14].rotate_left(39);
        b[23] = s[15].rotate_left(41);
        b[8] = s[16].rotate_left(45);
        b[18] = s[17].rotate_left(15);
        b[3] = s[18].rotate_left(21);
        b[13] = s[19].rotate_left(8);
        b[14] = s[20].rotate_left(18);
        b[24] = s[21].rotate_left(2);
        b[9] = s[22].rotate_left(61);
        b[19] = s[23].rotate_left(56);
        b[4] = s[24].rotate_left(14);

        // Chi
        for row in 0..5 {
            let r = row * 5;
            s[r] = b[r] ^ ((!b[r + 1]) & b[r + 2]);
            s[r + 1] = b[r + 1] ^ ((!b[r + 2]) & b[r + 3]);
            s[r + 2] = b[r + 2] ^ ((!b[r + 3]) & b[r + 4]);
            s[r + 3] = b[r + 3] ^ ((!b[r + 4]) & b[r]);
            s[r + 4] = b[r + 4] ^ ((!b[r]) & b[r + 1]);
        }

        // Iota
        s[0] ^= rc;
    }
}

/// Standard counted Keccak-f[1600] 24-round permutation.
#[inline]
pub fn keccak_f1600(s: &mut [u64; 25]) {
    PERM_COUNTER.fetch_add(1, Ordering::Relaxed);
    keccak_f1600_raw(s);
}

/// Core sponge for Keccak-384 (`domain_byte = 0x01`) or FIPS-202 SHA3-384 (`domain_byte = 0x06`).
fn sponge_384(data: &[u8], domain_byte: u8) -> Digest384 {
    let mut state = [0u64; 25];
    let mut chunks = data.chunks_exact(KECCAK384_RATE);
    for chunk in &mut chunks {
        for i in 0..13 {
            let word = u64::from_le_bytes(chunk[i * 8..(i + 1) * 8].try_into().unwrap());
            state[i] ^= word;
        }
        keccak_f1600(&mut state);
    }
    let rem = chunks.remainder();
    let mut block = [0u8; KECCAK384_RATE];
    block[..rem.len()].copy_from_slice(rem);
    block[rem.len()] ^= domain_byte;
    block[KECCAK384_RATE - 1] ^= 0x80;
    for i in 0..13 {
        let word = u64::from_le_bytes(block[i * 8..(i + 1) * 8].try_into().unwrap());
        state[i] ^= word;
    }
    keccak_f1600(&mut state);
    let mut out = [0u8; DIGEST_BYTES];
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

/// Ethereum-style Keccak-384 (`0x01` pad, 104-byte rate, 48-byte digest).
#[inline]
pub fn keccak384(data: &[u8]) -> Digest384 {
    sponge_384(data, 0x01)
}

/// FIPS-202 SHA3-384 (`0x06` pad) — used for NIST test-vector verification.
#[inline]
pub fn sha3_384(data: &[u8]) -> Digest384 {
    sponge_384(data, 0x06)
}

/// Raw uncounted single-permutation 2-to-1 Merkle internal node compression (for contention-free parallel loops).
#[inline]
pub fn compress_384_raw(left: &Digest384, right: &Digest384) -> Digest384 {
    let mut state = [0u64; 25];
    let mut block = [0u8; KECCAK384_RATE];
    block[0] = 0x01; // internal-node domain separator
    block[1..49].copy_from_slice(left);
    block[49..97].copy_from_slice(right);
    block[97] = 0x01; // Keccak padding start
    block[KECCAK384_RATE - 1] |= 0x80;
    for i in 0..13 {
        state[i] = u64::from_le_bytes(block[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    keccak_f1600_raw(&mut state);
    let mut out = [0u8; DIGEST_BYTES];
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

/// Fast single-permutation 2-to-1 Merkle internal node compression:
/// hashes `0x01 || left (48B) || right (48B)` = 97 bytes <= 104-byte rate -> EXACTLY 1 permutation!
#[inline]
pub fn compress_384(left: &Digest384, right: &Digest384) -> Digest384 {
    add_keccak_count(1);
    compress_384_raw(left, right)
}

/// Raw uncounted domain-separated Merkle leaf hash (`0x00 || payload`), returning `(digest, perms)`.
#[inline]
pub fn hash_leaf_384_raw(payload: &[u8]) -> (Digest384, u64) {
    let mut state = [0u64; 25];
    let mut buf = [0u8; KECCAK384_RATE];
    buf[0] = 0x00; // leaf domain separator
    let mut pos = 1usize;
    let mut offset = 0usize;
    let mut perms = 0u64;
    while offset < payload.len() {
        let take = (KECCAK384_RATE - pos).min(payload.len() - offset);
        buf[pos..pos + take].copy_from_slice(&payload[offset..offset + take]);
        pos += take;
        offset += take;
        if pos == KECCAK384_RATE {
            for i in 0..13 {
                state[i] ^= u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
            }
            keccak_f1600_raw(&mut state);
            perms += 1;
            buf = [0u8; KECCAK384_RATE];
            pos = 0;
        }
    }
    buf[pos] ^= 0x01;
    buf[KECCAK384_RATE - 1] ^= 0x80;
    for i in 0..13 {
        state[i] ^= u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    keccak_f1600_raw(&mut state);
    perms += 1;
    let mut out = [0u8; DIGEST_BYTES];
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    (out, perms)
}

/// Domain-separated Merkle leaf hash (`0x00 || payload`).
#[inline]
pub fn hash_leaf_384(payload: &[u8]) -> Digest384 {
    let (out, perms) = hash_leaf_384_raw(payload);
    add_keccak_count(perms);
    out
}

/// Keccak-384 Duplex Sponge Fiat-Shamir Transcript (768-bit capacity!).
#[derive(Clone)]
pub struct Transcript {
    state: [u64; 25],
    buf: [u8; KECCAK384_RATE],
    pos: usize,
}

impl Transcript {
    pub fn new(domain_sep: &[u8]) -> Self {
        let mut t = Self {
            state: [0u64; 25],
            buf: [0u8; KECCAK384_RATE],
            pos: 0,
        };
        t.absorb_bytes(domain_sep);
        t.permute();
        t
    }

    #[inline]
    fn permute(&mut self) {
        self.buf[self.pos] ^= 0x01;
        self.buf[KECCAK384_RATE - 1] ^= 0x80;
        for i in 0..13 {
            self.state[i] ^= u64::from_le_bytes(self.buf[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        keccak_f1600(&mut self.state);
        self.buf = [0u8; KECCAK384_RATE];
        self.pos = 0;
    }

    pub fn absorb_bytes(&mut self, data: &[u8]) {
        let mut off = 0;
        while off < data.len() {
            let take = (KECCAK384_RATE - self.pos).min(data.len() - off);
            self.buf[self.pos..self.pos + take].copy_from_slice(&data[off..off + take]);
            self.pos += take;
            off += take;
            if self.pos == KECCAK384_RATE {
                for i in 0..13 {
                    self.state[i] ^=
                        u64::from_le_bytes(self.buf[i * 8..(i + 1) * 8].try_into().unwrap());
                }
                keccak_f1600(&mut self.state);
                self.buf = [0u8; KECCAK384_RATE];
                self.pos = 0;
            }
        }
    }

    pub fn absorb_digest(&mut self, d: &Digest384) {
        self.absorb_bytes(d);
    }

    pub fn absorb_e256(&mut self, v: E256) {
        self.absorb_bytes(&v.to_le_bytes());
    }

    pub fn absorb_u64(&mut self, v: u64) {
        self.absorb_bytes(&v.to_le_bytes());
    }

    /// Squeeze one uniform `E256` challenge (32 bytes = 4 lanes from rate).
    pub fn challenge_e256(&mut self) -> E256 {
        self.permute();
        E256::from_limbs([self.state[0], self.state[1], self.state[2], self.state[3]])
    }

    /// Squeeze `count` uniform query indices in `[0, domain_size)` (power of two).
    pub fn challenge_indices(&mut self, domain_size: usize, count: usize) -> Vec<usize> {
        assert!(domain_size.is_power_of_two());
        let mask = (domain_size - 1) as u64;
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            self.permute();
            for lane in 0..13 {
                if out.len() == count {
                    break;
                }
                let w = self.state[lane];
                out.push((w & mask) as usize);
                if out.len() < count {
                    out.push(((w >> 32) & mask) as usize);
                }
            }
        }
        out
    }

    /// Find PoW nonce `n` such that absorbing `n` and permuting leaves low `bits` of lane 0 zero.
    /// Parallelized across available CPU cores for `bits >= 14`.
    pub fn grind(&mut self, bits: u32) -> u64 {
        if bits == 0 {
            return 0;
        }
        assert!(bits <= 32);
        let mask = (1u64 << bits) - 1;
        if self.pos > 0 {
            self.permute();
        }
        let base_state = self.state;

        let n_threads = if bits >= 14 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            1
        };

        if n_threads <= 1 {
            let mut nonce = 0u64;
            loop {
                let mut s = base_state;
                s[0] ^= nonce;
                s[1] ^= 0x01;
                s[12] ^= 0x8000_0000_0000_0000;
                keccak_f1600(&mut s);
                if (s[0] & mask) == 0 {
                    self.state = s;
                    return nonce;
                }
                nonce += 1;
            }
        }

        use std::sync::atomic::AtomicBool;
        let found = AtomicBool::new(false);
        let winning_nonce = AtomicU64::new(u64::MAX);
        let stride = n_threads as u64;
        std::thread::scope(|sc| {
            for tid in 0..n_threads {
                let found_ref = &found;
                let win_ref = &winning_nonce;
                sc.spawn(move || {
                    let mut nonce = tid as u64;
                    let mut local_iters = 0u64;
                    loop {
                        if (local_iters & 0x3ff) == 0 && found_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        let mut s = base_state;
                        s[0] ^= nonce;
                        s[1] ^= 0x01;
                        s[12] ^= 0x8000_0000_0000_0000;
                        keccak_f1600_raw(&mut s);
                        local_iters += 1;
                        if (s[0] & mask) == 0 {
                            win_ref.fetch_min(nonce, Ordering::Relaxed);
                            found_ref.store(true, Ordering::Relaxed);
                            break;
                        }
                        nonce += stride;
                    }
                    add_keccak_count(local_iters);
                });
            }
        });
        let nonce = winning_nonce.load(Ordering::Relaxed);
        let mut s = base_state;
        s[0] ^= nonce;
        s[1] ^= 0x01;
        s[12] ^= 0x8000_0000_0000_0000;
        keccak_f1600(&mut s);
        debug_assert_eq!(s[0] & mask, 0);
        self.state = s;
        nonce
    }

    /// Verify a prover's PoW grinding nonce.
    pub fn verify_grind(&mut self, bits: u32, nonce: u64) -> bool {
        if bits == 0 {
            return nonce == 0;
        }
        assert!(bits <= 32);
        let mask = (1u64 << bits) - 1;
        if self.pos > 0 {
            self.permute();
        }
        self.state[0] ^= nonce;
        self.state[1] ^= 0x01;
        self.state[12] ^= 0x8000_0000_0000_0000;
        keccak_f1600(&mut self.state);
        (self.state[0] & mask) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_decode(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn sha3_384_matches_nist_fips202_vectors() {
        // Official NIST FIPS-202 SHA3-384("") vector
        let empty_expected = hex_decode(
            "0c63a75b845e4f7d01107d852e4c2485c51a50aaaa94fc61995e71bbee983a2ac3713831264adb47fb6bd1e058d5f004",
        );
        assert_eq!(sha3_384(b"").as_slice(), empty_expected.as_slice());

        // Official NIST FIPS-202 SHA3-384("abc") vector
        let abc_expected = hex_decode(
            "ec01498288516fc926459f58e2c6ad8df9b473cb0fc08c2596da7cf0e49be4b298d88cea927ac7f539f1edf228376d25",
        );
        assert_eq!(sha3_384(b"abc").as_slice(), abc_expected.as_slice());
    }

    #[test]
    fn transcript_grind_roundtrip() {
        let mut p = Transcript::new(b"test-warp");
        p.absorb_u64(42);
        let nonce = p.grind(12);
        let c_p = p.challenge_e256();

        let mut v = Transcript::new(b"test-warp");
        v.absorb_u64(42);
        assert!(v.verify_grind(12, nonce));
        let c_v = v.challenge_e256();
        assert_eq!(c_p, c_v);

        let mut v_bad = Transcript::new(b"test-warp");
        v_bad.absorb_u64(42);
        assert!(!v_bad.verify_grind(12, nonce ^ 1));
    }
}
