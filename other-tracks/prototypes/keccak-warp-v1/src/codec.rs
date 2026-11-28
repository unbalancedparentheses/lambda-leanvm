//! Compact, deterministic little-endian binary codec for serialized E2E proofs (`XmssWarpProof`).
//! Zero external dependencies (`serde`-free for `--offline` builds).

use crate::field::{E256, K};
use crate::keccak384::{DIGEST_BYTES, Digest384};
use crate::merkle::PrunedOpening;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    UnexpectedEof,
    TrailingBytes,
    InvalidLength,
    InvalidMagic,
}

pub struct ByteWriter {
    buf: Vec<u8>,
}

impl ByteWriter {
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4096),
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_bytes(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }

    #[inline]
    pub fn write_digest(&mut self, d: &Digest384) {
        self.buf.extend_from_slice(d);
    }

    #[inline]
    pub fn write_k(&mut self, v: K) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_e256(&mut self, v: E256) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_e256_slice(&mut self, vs: &[E256]) {
        self.write_u32(vs.len() as u32);
        for &v in vs {
            self.write_e256(v);
        }
    }

    pub fn write_pruned_opening(&mut self, opening: &PrunedOpening, write_indices: bool) {
        self.write_pruned_opening_ex(opening, write_indices, true);
    }

    pub fn write_pruned_opening_ex(
        &mut self,
        opening: &PrunedOpening,
        write_indices: bool,
        include_siblings: bool,
    ) {
        self.write_u32(opening.leaves.len() as u32);
        let stride = opening.leaves.first().map(|(_, p)| p.len()).unwrap_or(0);
        self.write_u32(stride as u32);
        for (idx, payload) in &opening.leaves {
            if write_indices {
                self.write_u32(*idx as u32);
            }
            debug_assert_eq!(payload.len(), stride);
            self.write_bytes(payload);
        }
        if include_siblings {
            self.write_u32(opening.siblings.len() as u32);
            for sib in &opening.siblings {
                self.write_digest(sib);
            }
        }
    }
}

pub struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn finish(&self) -> Result<(), CodecError> {
        if self.pos == self.data.len() {
            Ok(())
        } else {
            Err(CodecError::TrailingBytes)
        }
    }

    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], CodecError> {
        if self.pos.checked_add(len).map_or(true, |end| end > self.data.len()) {
            return Err(CodecError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, CodecError> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32, CodecError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    #[inline]
    pub fn read_u64(&mut self) -> Result<u64, CodecError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    #[inline]
    pub fn read_digest(&mut self) -> Result<Digest384, CodecError> {
        let b = self.read_bytes(DIGEST_BYTES)?;
        Ok(b.try_into().unwrap())
    }

    #[inline]
    pub fn read_k(&mut self) -> Result<K, CodecError> {
        Ok(K(self.read_u64()?))
    }

    #[inline]
    pub fn read_e256(&mut self) -> Result<E256, CodecError> {
        let b = self.read_bytes(32)?;
        Ok(E256::from_le_bytes(b.try_into().unwrap()))
    }

    pub fn read_e256_vec(&mut self, max_len: usize) -> Result<Vec<E256>, CodecError> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(CodecError::InvalidLength);
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_e256()?);
        }
        Ok(out)
    }

    pub fn read_pruned_opening(
        &mut self,
        expected_indices: Option<&[usize]>,
        max_leaves: usize,
        max_stride: usize,
        max_siblings: usize,
    ) -> Result<PrunedOpening, CodecError> {
        self.read_pruned_opening_ex(expected_indices, max_leaves, max_stride, max_siblings, true)
    }

    pub fn read_pruned_opening_ex(
        &mut self,
        expected_indices: Option<&[usize]>,
        max_leaves: usize,
        max_stride: usize,
        max_siblings: usize,
        include_siblings: bool,
    ) -> Result<PrunedOpening, CodecError> {
        let num_leaves = self.read_u32()? as usize;
        let stride = self.read_u32()? as usize;
        if num_leaves > max_leaves || stride > max_stride {
            return Err(CodecError::InvalidLength);
        }
        if let Some(exp) = expected_indices {
            if exp.len() != num_leaves {
                return Err(CodecError::InvalidLength);
            }
        }
        let mut leaves = Vec::with_capacity(num_leaves);
        for i in 0..num_leaves {
            let idx = match expected_indices {
                Some(exp) => exp[i],
                None => self.read_u32()? as usize,
            };
            let payload = self.read_bytes(stride)?.to_vec();
            leaves.push((idx, payload));
        }
        let siblings = if include_siblings {
            let num_sibs = self.read_u32()? as usize;
            if num_sibs > max_siblings {
                return Err(CodecError::InvalidLength);
            }
            let mut s = Vec::with_capacity(num_sibs);
            for _ in 0..num_sibs {
                s.push(self.read_digest()?);
            }
            s
        } else {
            Vec::new()
        };
        Ok(PrunedOpening { leaves, siblings })
    }
}
