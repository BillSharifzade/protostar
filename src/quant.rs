//! Element formats: half-precision conversion, the Q8_0 and Q4_0 block layouts, and the
//! reference quantisers and dequantisers.
//!
//! Layouts are those of `ggml-common.h`:
//!
//! * `block_q8_0`: `f16 d; i8 qs[32]` (34 bytes), value `qs[j] * d`.
//! * `block_q4_1`: `f16 d; f16 m; u8 qs[16]` (20 bytes), nibbles as in Q4_0, value `nibble * d + m`.
//! * `block_q4_0`: `f16 d; u8 qs[16]` (18 bytes). Element `j` is the low nibble of `qs[j]` and
//!   element `j + 16` its high nibble, value `(nibble - 8) * d`.
//!
//! The weight quantisers reproduce `quantize_row_q8_0_ref`, `quantize_row_q4_0_ref` and
//! `quantize_row_q4_1_ref`. Activations are quantised the way `ggml`'s AVX2 code does it.

use crate::gguf::DType;

/// Elements per Q8_0 / Q4_0 block.
pub const QK: usize = 32;

/// Converts IEEE binary16 bits to `f32`.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    let bits = match (exp, frac) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: renormalise.
            let shift = frac.leading_zeros() - 21;
            let frac = (frac << shift) & 0x3ff;
            sign | ((113 - shift) << 23) | (frac << 13)
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, _) => sign | 0x7fc0_0000 | (frac << 13),
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

/// Converts `f32` to binary16 bits, rounding to nearest even.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        // Infinity or NaN; keep NaN a NaN.
        return sign | 0x7c00 | if frac != 0 { 0x0200 | (frac >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let round = u32::from(rem > mid || (rem == mid && half & 1 == 1));
        return sign | (half + round) as u16;
    }
    let half = ((e as u32) << 10) | (frac >> 13);
    let rem = frac & 0x1fff;
    let round = u32::from(rem > 0x1000 || (rem == 0x1000 && half & 1 == 1));
    // A carry out of the mantissa correctly bumps the exponent, up to infinity.
    sign | (half + round) as u16
}

/// Reads a little-endian `u16` at the start of `b`, or zero if it is too short.
#[inline]
pub fn le_u16(b: &[u8]) -> u16 {
    match b {
        [lo, hi, ..] => u16::from_le_bytes([*lo, *hi]),
        _ => 0,
    }
}

/// An activation vector (or a batch of them) in Q8_0 form.
#[derive(Debug, Clone, Default)]
pub struct Q8Batch {
    /// Elements per row; a multiple of [`QK`].
    pub cols: usize,
    /// Number of rows.
    pub rows: usize,
    /// One scale per block, already rounded through f16 as in `ggml`.
    pub scales: Vec<f32>,
    /// `rows * cols` quantised values.
    pub qs: Vec<i8>,
}

/// Quantises `x` (a whole number of blocks) into one scale and 32 values per block.
///
/// This is the specification of the activation quantiser; the vector version in `kernels::avx2`
/// must give the same scales and values for every input. As in the AVX2 path of ggml, a block is
/// scaled by `127 / amax` and rounded half to even, and its scale is rounded through f16. The
/// reference `quantize_row_q8_0_ref` multiplies by `1 / d` and rounds half away from zero; the two
/// differ only on exact ties, but a few flipped ties are enough to move a sensitive model's logits
/// by a few hundredths. Values are cut to -127..=127, which the scale already guarantees except when
/// `127 / amax` overflows (a block of subnormal numbers); the dot-product kernels rely on -128 never
/// occurring. NaN inputs give 0.
pub fn quantize_blocks(x: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    let blocks = x.as_chunks::<QK>().0.iter().zip(scales.iter_mut()).zip(qs.as_chunks_mut::<QK>().0.iter_mut());
    for ((block, scale), q) in blocks {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        *scale = f16_to_f32(f32_to_f16(amax / 127.0));
        for (o, v) in q.iter_mut().zip(block) {
            *o = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
}

impl Q8Batch {
    /// Quantises `x`, interpreted as rows of `cols` elements.
    pub fn quantize(&mut self, x: &[f32], cols: usize) {
        if self.prepare(x.len(), cols) {
            quantize_blocks(x, &mut self.scales, &mut self.qs);
        }
    }

    /// Sizes the batch for `len` values in rows of `cols`, ready for [`quantize_blocks`] to fill
    /// `scales` and `qs`. Returns false, leaving the batch empty, if the shape is not valid.
    pub fn prepare(&mut self, len: usize, cols: usize) -> bool {
        if cols == 0 || !cols.is_multiple_of(QK) || !len.is_multiple_of(cols) {
            self.cols = 0;
            self.rows = 0;
            self.scales.clear();
            self.qs.clear();
            return false;
        }
        self.cols = cols;
        self.rows = len / cols;
        self.scales.resize(len / QK, 0.0);
        self.qs.resize(len, 0);
        true
    }

    /// Scales and values of row `i`.
    pub fn row(&self, i: usize) -> (&[f32], &[i8]) {
        let nb = self.cols / QK;
        (
            self.scales.get(i * nb..(i + 1) * nb).unwrap_or(&[]),
            self.qs.get(i * self.cols..(i + 1) * self.cols).unwrap_or(&[]),
        )
    }
}

/// Encodes `x` (a multiple of 32 long) into Q8_0 blocks.
pub fn encode_q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / QK * 34);
    for block in x.as_chunks::<QK>().0 {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend(block.iter().map(|v| ((v * id).round() as i8) as u8));
    }
    out
}

/// Encodes `x` (a multiple of 32 long) into Q4_0 blocks.
pub fn encode_q4_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / QK * 18);
    for block in x.as_chunks::<QK>().0 {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in block {
            if amax < v.abs() {
                amax = v.abs();
                max = v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let (lo, hi) = block.split_at(QK / 2);
        for (a, b) in lo.iter().zip(hi) {
            let qa = ((a * id + 8.5) as i32).clamp(0, 15) as u8;
            let qb = ((b * id + 8.5) as i32).clamp(0, 15) as u8;
            out.push(qa | (qb << 4));
        }
    }
    out
}

/// Encodes `x` (a multiple of 32 long) into Q4_1 blocks.
pub fn encode_q4_1(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / QK * 20);
    for block in x.as_chunks::<QK>().0 {
        let min = block.iter().copied().fold(f32::MAX, f32::min);
        let max = block.iter().copied().fold(f32::MIN, f32::max);
        let d = (max - min) / 15.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(min).to_le_bytes());
        let (lo, hi) = block.split_at(QK / 2);
        for (a, b) in lo.iter().zip(hi) {
            let qa = (((a - min) * id + 0.5) as i32).clamp(0, 15) as u8;
            let qb = (((b - min) * id + 0.5) as i32).clamp(0, 15) as u8;
            out.push(qa | (qb << 4));
        }
    }
    out
}

/// Encodes `x` as `dtype`. Fails if `x.len()` is not a whole number of blocks.
pub fn encode(dtype: DType, x: &[f32]) -> Option<Vec<u8>> {
    if !x.len().is_multiple_of(dtype.block_len()) {
        return None;
    }
    Some(match dtype {
        DType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::F16 => x.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
        DType::Q8_0 => encode_q8_0(x),
        DType::Q4_0 => encode_q4_0(x),
        DType::Q4_1 => encode_q4_1(x),
    })
}

/// Decodes a row of `dtype` into `out`. `row` must hold exactly `out.len()` elements.
pub fn decode_row(dtype: DType, row: &[u8], out: &mut [f32]) {
    match dtype {
        DType::F32 => {
            for (o, c) in out.iter_mut().zip(row.as_chunks::<4>().0.iter()) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        DType::F16 => {
            for (o, c) in out.iter_mut().zip(row.as_chunks::<2>().0.iter()) {
                *o = f16_to_f32(le_u16(c));
            }
        }
        DType::Q8_0 => {
            for (o, b) in out.as_chunks_mut::<QK>().0.iter_mut().zip(row.as_chunks::<34>().0) {
                let d = f16_to_f32(le_u16(b));
                for (o, &q) in o.iter_mut().zip(b.iter().skip(2)) {
                    *o = f32::from(q as i8) * d;
                }
            }
        }
        DType::Q4_1 => {
            for (o, b) in out.as_chunks_mut::<QK>().0.iter_mut().zip(row.as_chunks::<20>().0) {
                let d = f16_to_f32(le_u16(b));
                let m = f16_to_f32(le_u16(b.get(2..).unwrap_or(&[])));
                let (lo, hi) = o.split_at_mut(QK / 2);
                for ((l, h), &q) in lo.iter_mut().zip(hi.iter_mut()).zip(b.iter().skip(4)) {
                    *l = f32::from(q & 0x0f) * d + m;
                    *h = f32::from(q >> 4) * d + m;
                }
            }
        }
        DType::Q4_0 => {
            for (o, b) in out.as_chunks_mut::<QK>().0.iter_mut().zip(row.as_chunks::<18>().0) {
                let d = f16_to_f32(le_u16(b));
                let (lo, hi) = o.split_at_mut(QK / 2);
                for ((l, h), &q) in lo.iter_mut().zip(hi.iter_mut()).zip(b.iter().skip(2)) {
                    *l = f32::from(i32::from(q & 0x0f) as i8 - 8) * d;
                    *h = f32::from(i32::from(q >> 4) as i8 - 8) * d;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn f16_to_f32_matches_half(bits in any::<u16>()) {
            let ours = f16_to_f32(bits);
            let theirs = half::f16::from_bits(bits).to_f32();
            prop_assert!(ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan()));
        }

        #[test]
        fn f32_to_f16_matches_half(x in any::<f32>()) {
            let ours = f32_to_f16(x);
            let theirs = half::f16::from_f32(x).to_bits();
            if x.is_nan() {
                prop_assert!(f16_to_f32(ours).is_nan());
            } else {
                prop_assert_eq!(ours, theirs);
            }
        }

        #[test]
        fn q8_round_trip_error_is_bounded(v in proptest::collection::vec(-10.0f32..10.0, 32..=256)) {
            let n = v.len() / QK * QK;
            let v = &v[..n];
            let enc = encode_q8_0(v);
            let mut dec = vec![0.0; n];
            decode_row(DType::Q8_0, &enc, &mut dec);
            for (b, (x, y)) in v.chunks(QK).zip(dec.chunks(QK)).enumerate() {
                let amax = x.iter().fold(0.0f32, |m, a| m.max(a.abs()));
                let step = amax / 127.0;
                for (a, c) in x.iter().zip(y) {
                    prop_assert!((a - c).abs() <= step * 0.51 + amax * 1e-3, "block {b}: {a} vs {c}");
                }
            }
        }

        #[test]
        fn q4_1_round_trip_error_is_bounded(v in proptest::collection::vec(-10.0f32..10.0, 32..=256)) {
            let n = v.len() / QK * QK;
            let v = &v[..n];
            let enc = encode_q4_1(v);
            let mut dec = vec![0.0; n];
            decode_row(DType::Q4_1, &enc, &mut dec);
            for (x, y) in v.chunks(QK).zip(dec.chunks(QK)) {
                let range = x.iter().fold(f32::MIN, |m, a| m.max(*a)) - x.iter().fold(f32::MAX, |m, a| m.min(*a));
                for (a, c) in x.iter().zip(y) {
                    prop_assert!((a - c).abs() <= range / 15.0 * 0.51 + range * 2e-3 + 1e-3, "{a} vs {c}");
                }
            }
        }

        #[test]
        fn q4_round_trip_error_is_bounded(v in proptest::collection::vec(-10.0f32..10.0, 32..=256)) {
            let n = v.len() / QK * QK;
            let v = &v[..n];
            let enc = encode_q4_0(v);
            let mut dec = vec![0.0; n];
            decode_row(DType::Q4_0, &enc, &mut dec);
            for (x, y) in v.chunks(QK).zip(dec.chunks(QK)) {
                let amax = x.iter().fold(0.0f32, |m, a| m.max(a.abs()));
                for (a, c) in x.iter().zip(y) {
                    // One quantisation step is amax / 8; the clamp to 15 can cost one more.
                    prop_assert!((a - c).abs() <= amax / 8.0 * 1.01 + 1e-6, "{a} vs {c}");
                }
            }
        }
    }

    #[test]
    fn q4_layout_puts_low_nibble_first() {
        // Element j is the low nibble of byte j, element j+16 the high nibble.
        let mut block = vec![0u8; 18];
        block[..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        block[2] = 0x2f; // low 15 -> 7, high 2 -> -6
        let mut out = [0.0f32; 32];
        decode_row(DType::Q4_0, &block, &mut out);
        assert_eq!(out[0], 7.0);
        assert_eq!(out[16], -6.0);
        assert_eq!(out[1], -8.0);
    }
}
