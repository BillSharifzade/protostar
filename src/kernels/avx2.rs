//! AVX2 + FMA + F16C kernels.
//!
//! This is one of the three modules in the crate that contain `unsafe`. All of it is either a
//! call to a `#[target_feature]` function, which is sound because [`table`] only returns the
//! table after `is_x86_feature_detected!` succeeded, or an unaligned load from a slice whose
//! length has just been checked.
#![allow(unsafe_code)]

use super::Kernels;
use crate::quant::QK;
use std::arch::x86_64::*;

/// Returns the AVX2 kernel table if the CPU supports everything it needs.
pub(super) fn table() -> Option<Kernels> {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
        Some(Kernels {
            name: "avx2",
            dot_f32: dot_f32_entry,
            dot_f32w: dot_f32w_entry,
            dot_f16: dot_f16_entry,
            dot_q8_0: dot_q8_0_entry,
            dot_q4_0: dot_q4_0_entry,
            dot_q4_1: dot_q4_1_entry,
            axpy: axpy_entry,
            dot4_f32w: dot4_f32w_entry,
            dot4_f16: dot4_f16_entry,
            dot4_q8_0: dot4_q8_0_entry,
            dot4_q4_0: dot4_q4_0_entry,
            dot4_q4_1: dot4_q4_1_entry,
            quantize: quantize_entry,
        })
    } else {
        None
    }
}

// The `*_entry` functions are only reachable through `table`, so the features are present.

fn dot_f32_entry(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: AVX2 and FMA were detected before this pointer was handed out (see `table`).
    unsafe { dot_f32(a, b) }
}
fn dot_f32w_entry(w: &[u8], x: &[f32]) -> f32 {
    // SAFETY: as above.
    unsafe { dot_f32w(w, x) }
}
fn dot_f16_entry(w: &[u8], x: &[f32]) -> f32 {
    // SAFETY: as above, plus F16C.
    unsafe { dot_f16(w, x) }
}
fn dot_q8_0_entry(w: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    // SAFETY: as above.
    unsafe { dot_q8_0(w, xs, xq) }
}
fn dot_q4_0_entry(w: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    // SAFETY: as above.
    unsafe { dot_q4_0(w, xs, xq) }
}
fn dot_q4_1_entry(w: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    // SAFETY: as above.
    unsafe { dot_q4_1(w, xs, xq) }
}
fn dot4_f32w_entry(w: &[u8], x: &[&[f32]; 4]) -> [f32; 4] {
    // SAFETY: as above.
    unsafe { dot4_f32w(w, x) }
}
fn dot4_f16_entry(w: &[u8], x: &[&[f32]; 4]) -> [f32; 4] {
    // SAFETY: as above, plus F16C.
    unsafe { dot4_f16(w, x) }
}
fn dot4_q8_0_entry(w: &[u8], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
    // SAFETY: as above.
    unsafe { dot4_q8_0(w, xs, xq) }
}
fn dot4_q4_0_entry(w: &[u8], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
    // SAFETY: as above.
    unsafe { dot4_q4_0(w, xs, xq) }
}
fn dot4_q4_1_entry(w: &[u8], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
    // SAFETY: as above.
    unsafe { dot4_q4_1(w, xs, xq) }
}
fn quantize_entry(x: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    // SAFETY: as above.
    unsafe { quantize(x, scales, qs) }
}
fn axpy_entry(a: f32, x: &[f32], y: &mut [f32]) {
    // SAFETY: as above.
    unsafe { axpy(a, x, y) }
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn hsum4(acc: [__m256; 4]) -> [f32; 4] {
    [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
}

/// One half-precision value as `f32` (exact), with the F16C instruction instead of bit twiddling.
#[target_feature(enable = "f16c")]
pub(super) fn half(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(h))))
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<0b01>(s, s));
    _mm_cvtss_f32(s)
}

#[target_feature(enable = "avx2,fma")]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (a.get(..n).unwrap_or(&[]), b.get(..n).unwrap_or(&[]));
    let mut acc = [_mm256_setzero_ps(); 4];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<32>(), b.as_chunks::<32>());
    for (x, y) in ca.iter().zip(cb) {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `x` and `y` hold 32 floats, so the 8 floats at offset `8 * k` exist.
            let (p, q) = unsafe { (_mm256_loadu_ps(x.as_ptr().add(8 * k)), _mm256_loadu_ps(y.as_ptr().add(8 * k))) };
            *acc = _mm256_fmadd_ps(p, q, *acc);
        }
    }
    let ((ca, ta), (cb, tb)) = (ra.as_chunks::<8>(), rb.as_chunks::<8>());
    for (x, y) in ca.iter().zip(cb) {
        // SAFETY: the chunks hold exactly 8 floats.
        let (p, q) = unsafe { (_mm256_loadu_ps(x.as_ptr()), _mm256_loadu_ps(y.as_ptr())) };
        acc[0] = _mm256_fmadd_ps(p, q, acc[0]);
    }
    let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    hsum(sum) + ta.iter().zip(tb).map(|(x, y)| x * y).sum::<f32>()
}

#[target_feature(enable = "avx2,fma")]
fn dot_f32w(w: &[u8], x: &[f32]) -> f32 {
    let n = (w.len() / 4).min(x.len());
    let (w, x) = (w.get(..n * 4).unwrap_or(&[]), x.get(..n).unwrap_or(&[]));
    let mut acc = [_mm256_setzero_ps(); 4];
    let ((cw, rw), (cx, rx)) = (w.as_chunks::<128>(), x.as_chunks::<32>());
    for (wb, xb) in cw.iter().zip(cx) {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `wb` holds 32 floats (128 bytes) and `xb` 32 floats; offset `k` selects
            // 8 of each.
            let (p, q) =
                unsafe { (_mm256_loadu_ps(wb.as_ptr().add(32 * k).cast()), _mm256_loadu_ps(xb.as_ptr().add(8 * k))) };
            *acc = _mm256_fmadd_ps(p, q, *acc);
        }
    }
    let mut tail = 0.0f32;
    for (c, v) in rw.as_chunks::<4>().0.iter().zip(rx) {
        tail += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * v;
    }
    hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]))) + tail
}

#[target_feature(enable = "avx2,fma,f16c")]
fn dot_f16(w: &[u8], x: &[f32]) -> f32 {
    let n = (w.len() / 2).min(x.len());
    let (w, x) = (w.get(..n * 2).unwrap_or(&[]), x.get(..n).unwrap_or(&[]));
    let mut acc = [_mm256_setzero_ps(); 2];
    let ((cw, rw), (cx, rx)) = (w.as_chunks::<32>(), x.as_chunks::<16>());
    for (wb, xb) in cw.iter().zip(cx) {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `wb` holds 16 halves (32 bytes) and `xb` 16 floats; offset `k` selects
            // 8 halves (16 bytes) and 8 floats inside them.
            let (h, f) =
                unsafe { (_mm_loadu_si128(wb.as_ptr().add(16 * k).cast()), _mm256_loadu_ps(xb.as_ptr().add(8 * k))) };
            *acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h), f, *acc);
        }
    }
    let mut tail = 0.0f32;
    for (h, v) in rw.as_chunks::<2>().0.iter().zip(rx) {
        tail += crate::quant::f16_to_f32(crate::quant::le_u16(h)) * v;
    }
    hsum(_mm256_add_ps(acc[0], acc[1])) + tail
}

/// Integer dot of 32 signed weights with 32 signed activations, as 8 i32 lanes.
#[target_feature(enable = "avx2")]
fn dot_i8x32(w: __m256i, x: __m256i) -> __m256i {
    // maddubs wants an unsigned first operand: use |w| and move w's sign onto x. Pair sums are
    // at most 2 * 128 * 127 = 32512, inside i16, so the saturation never triggers.
    let aw = _mm256_sign_epi8(w, w);
    let sx = _mm256_sign_epi8(x, w);
    let p16 = _mm256_maddubs_epi16(aw, sx);
    _mm256_madd_epi16(p16, _mm256_set1_epi16(1))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn dot_q8_0(w: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for ((wb, &dx), xb) in w.as_chunks::<34>().0.iter().zip(xs).zip(xq.as_chunks::<QK>().0) {
        let dw = half(crate::quant::le_u16(wb));
        // SAFETY: `wb` has 34 bytes: the 32 quants start at offset 2. `xb` has 32 values.
        let (wq, xv) =
            unsafe { (_mm256_loadu_si256(wb.as_ptr().add(2).cast()), _mm256_loadu_si256(xb.as_ptr().cast())) };
        let p = _mm256_cvtepi32_ps(dot_i8x32(wq, xv));
        acc = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * dx), acc);
    }
    hsum(acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn dot_q4_0(w: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask = _mm_set1_epi8(0x0f);
    let eight = _mm256_set1_epi8(8);
    for ((wb, &dx), xb) in w.as_chunks::<18>().0.iter().zip(xs).zip(xq.as_chunks::<QK>().0) {
        let dw = half(crate::quant::le_u16(wb));
        // SAFETY: `wb` has 18 bytes: 16 nibble bytes start at offset 2. `xb` has 32 values.
        let (raw, xv) = unsafe { (_mm_loadu_si128(wb.as_ptr().add(2).cast()), _mm256_loadu_si256(xb.as_ptr().cast())) };
        // Low nibbles are elements 0..16, high nibbles elements 16..32.
        let lo = _mm_and_si128(raw, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);
        let q = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
        let p = _mm256_cvtepi32_ps(dot_i8x32(q, xv));
        acc = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * dx), acc);
    }
    hsum(acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn dot_q4_1(w: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask = _mm_set1_epi8(0x0f);
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    for ((wb, &dx), xb) in w.as_chunks::<20>().0.iter().zip(xs).zip(xq.as_chunks::<QK>().0) {
        let dw = half(crate::quant::le_u16(wb));
        let mw = half(crate::quant::le_u16(wb.get(2..).unwrap_or(&[])));
        // SAFETY: `wb` has 20 bytes: 16 nibble bytes start at offset 4. `xb` has 32 values.
        let (raw, xv) = unsafe { (_mm_loadu_si128(wb.as_ptr().add(4).cast()), _mm256_loadu_si256(xb.as_ptr().cast())) };
        let lo = _mm_and_si128(raw, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);
        let q = _mm256_set_m128i(hi, lo);
        // Nibbles are unsigned 0..15, so they can be the first operand of maddubs directly.
        let qx = _mm256_madd_epi16(_mm256_maddubs_epi16(q, xv), ones16);
        let xsum = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(qx), _mm256_set1_ps(dw * dx), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(xsum), _mm256_set1_ps(mw * dx), acc);
    }
    hsum(acc)
}

// Four activation rows against one weight row. Each weight block is loaded and decoded once and
// used for all four rows; the four running sums are independent, which also hides the latency of
// the multiply-add. Per row the operations and their order are those of the single-row kernels
// above, so the quantised results are identical to them bit for bit.

#[target_feature(enable = "avx2,fma,f16c")]
fn dot4_q8_0(w: &[u8], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
    let xq = (*xq).map(|v| v.as_chunks::<QK>().0);
    let nb = xs.iter().map(|s| s.len()).chain(xq.iter().map(|q| q.len())).min().unwrap_or(0);
    let mut acc = [_mm256_setzero_ps(); 4];
    for (b, wb) in w.as_chunks::<34>().0.iter().take(nb).enumerate() {
        let dw = half(crate::quant::le_u16(wb));
        // SAFETY: `wb` has 34 bytes: the 32 quants start at offset 2.
        let wq = unsafe { _mm256_loadu_si256(wb.as_ptr().add(2).cast()) };
        let (aw, ones) = (_mm256_sign_epi8(wq, wq), _mm256_set1_epi16(1));
        for c in 0..4 {
            // SAFETY: `b < nb <= xq[c].len()`, and a chunk holds 32 values.
            let xv = unsafe { _mm256_loadu_si256(xq[c][b].as_ptr().cast()) };
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wq)), ones);
            acc[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(dw * xs[c][b]), acc[c]);
        }
    }
    hsum4(acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn dot4_q4_0(w: &[u8], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
    let xq = (*xq).map(|v| v.as_chunks::<QK>().0);
    let nb = xs.iter().map(|s| s.len()).chain(xq.iter().map(|q| q.len())).min().unwrap_or(0);
    let mut acc = [_mm256_setzero_ps(); 4];
    let mask = _mm_set1_epi8(0x0f);
    let eight = _mm256_set1_epi8(8);
    for (b, wb) in w.as_chunks::<18>().0.iter().take(nb).enumerate() {
        let dw = half(crate::quant::le_u16(wb));
        // SAFETY: `wb` has 18 bytes: 16 nibble bytes start at offset 2.
        let raw = unsafe { _mm_loadu_si128(wb.as_ptr().add(2).cast()) };
        let lo = _mm_and_si128(raw, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);
        let q = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
        for c in 0..4 {
            // SAFETY: `b < nb <= xq[c].len()`, and a chunk holds 32 values.
            let xv = unsafe { _mm256_loadu_si256(xq[c][b].as_ptr().cast()) };
            let p = _mm256_cvtepi32_ps(dot_i8x32(q, xv));
            acc[c] = _mm256_fmadd_ps(p, _mm256_set1_ps(dw * xs[c][b]), acc[c]);
        }
    }
    hsum4(acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn dot4_q4_1(w: &[u8], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
    let xq = (*xq).map(|v| v.as_chunks::<QK>().0);
    let nb = xs.iter().map(|s| s.len()).chain(xq.iter().map(|q| q.len())).min().unwrap_or(0);
    let mut acc = [_mm256_setzero_ps(); 4];
    let mask = _mm_set1_epi8(0x0f);
    let (ones8, ones16) = (_mm256_set1_epi8(1), _mm256_set1_epi16(1));
    for (b, wb) in w.as_chunks::<20>().0.iter().take(nb).enumerate() {
        let dw = half(crate::quant::le_u16(wb));
        let mw = half(crate::quant::le_u16(wb.get(2..).unwrap_or(&[])));
        // SAFETY: `wb` has 20 bytes: 16 nibble bytes start at offset 4.
        let raw = unsafe { _mm_loadu_si128(wb.as_ptr().add(4).cast()) };
        let lo = _mm_and_si128(raw, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);
        let q = _mm256_set_m128i(hi, lo);
        for c in 0..4 {
            // SAFETY: `b < nb <= xq[c].len()`, and a chunk holds 32 values.
            let xv = unsafe { _mm256_loadu_si256(xq[c][b].as_ptr().cast()) };
            let qx = _mm256_madd_epi16(_mm256_maddubs_epi16(q, xv), ones16);
            let xsum = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16);
            let dx = xs[c][b];
            acc[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(qx), _mm256_set1_ps(dw * dx), acc[c]);
            acc[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(xsum), _mm256_set1_ps(mw * dx), acc[c]);
        }
    }
    hsum4(acc)
}

/// Four rows of float activations against one row of `f32` weights.
#[target_feature(enable = "avx2,fma")]
fn dot4_f32w(w: &[u8], x: &[&[f32]; 4]) -> [f32; 4] {
    let n = (w.len() / 4).min(x.iter().map(|v| v.len()).min().unwrap_or(0));
    let w = w.get(..n * 4).unwrap_or(&[]);
    let xc = (*x).map(|v| v.get(..n).unwrap_or(&[]).as_chunks::<8>());
    let (cw, rw) = w.as_chunks::<32>();
    let mut acc = [_mm256_setzero_ps(); 4];
    for (b, wb) in cw.iter().enumerate() {
        // SAFETY: `wb` holds 8 floats (32 bytes).
        let wv = unsafe { _mm256_loadu_ps(wb.as_ptr().cast()) };
        for c in 0..4 {
            // SAFETY: every row has `n` floats and `b < n / 8`, so chunk `b` exists and holds 8.
            let xv = unsafe { _mm256_loadu_ps(xc[c].0[b].as_ptr()) };
            acc[c] = _mm256_fmadd_ps(wv, xv, acc[c]);
        }
    }
    let mut out = hsum4(acc);
    for (c, o) in out.iter_mut().enumerate() {
        for (h, v) in rw.as_chunks::<4>().0.iter().zip(xc[c].1) {
            *o += f32::from_le_bytes(*h) * v;
        }
    }
    out
}

/// Four rows of float activations against one row of half-precision weights.
#[target_feature(enable = "avx2,fma,f16c")]
fn dot4_f16(w: &[u8], x: &[&[f32]; 4]) -> [f32; 4] {
    let n = (w.len() / 2).min(x.iter().map(|v| v.len()).min().unwrap_or(0));
    let w = w.get(..n * 2).unwrap_or(&[]);
    let xc = (*x).map(|v| v.get(..n).unwrap_or(&[]).as_chunks::<8>());
    let (cw, rw) = w.as_chunks::<16>();
    let mut acc = [_mm256_setzero_ps(); 4];
    for (b, wb) in cw.iter().enumerate() {
        // SAFETY: `wb` holds 8 halves (16 bytes).
        let wv = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(wb.as_ptr().cast()) });
        for c in 0..4 {
            // SAFETY: every row has `n` floats and `b < n / 8`, so chunk `b` exists and holds 8.
            let xv = unsafe { _mm256_loadu_ps(xc[c].0[b].as_ptr()) };
            acc[c] = _mm256_fmadd_ps(wv, xv, acc[c]);
        }
    }
    let mut out = hsum4(acc);
    for (c, o) in out.iter_mut().enumerate() {
        for (h, v) in rw.as_chunks::<2>().0.iter().zip(xc[c].1) {
            *o += half(crate::quant::le_u16(h)) * v;
        }
    }
    out
}

/// Activation quantiser: the same scales and values as [`crate::quant::quantize_blocks`].
///
/// The maximum ignores NaN as `f32::max` does (`max_ps` returns its second operand if either is
/// NaN, so the running maximum goes second); NaN values become 0 as in the scalar cast;
/// `cvtps_epi32` rounds half to even in the default rounding mode, which Rust programs run in;
/// the values are cut to -127..=127 before the conversion (see `quantize_blocks`).
#[target_feature(enable = "avx2,f16c")]
fn quantize(x: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    let blocks = x.as_chunks::<QK>().0.iter().zip(scales.iter_mut()).zip(qs.as_chunks_mut::<QK>().0.iter_mut());
    let sign = _mm256_set1_ps(-0.0);
    // Packing interleaves the two 128-bit halves; this puts the eight 32-bit groups back in order.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for ((block, scale), q) in blocks {
        let p = block.as_ptr();
        // SAFETY: `block` has 32 floats: four loads of 8.
        let v = unsafe {
            [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)), _mm256_loadu_ps(p.add(16)), _mm256_loadu_ps(p.add(24))]
        };
        let mut m = _mm256_setzero_ps();
        for x in v {
            m = _mm256_max_ps(_mm256_andnot_ps(sign, x), m);
        }
        let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m4 = _mm_max_ss(m4, _mm_shuffle_ps::<0x55>(m4, m4));
        let amax = _mm_cvtss_f32(m4);
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        // The scale, rounded to half precision and back.
        let d = _mm_set_ss(amax / 127.0);
        *scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(d)));
        let idv = _mm256_set1_ps(id);
        let (lowest, highest) = (_mm256_set1_ps(-127.0), _mm256_set1_ps(127.0));
        let (lowest, highest) = (_mm256_set1_ps(-128.0), _mm256_set1_ps(127.0));
        let r = v.map(|x| {
            let s = _mm256_mul_ps(x, idv);
            // NaN becomes 0, and the range is cut to -127..=127 as in the scalar code, so that an
            // infinite product (a subnormal block maximum makes `id` infinite) cannot overflow the
            // 32-bit conversion.
            let s = _mm256_and_ps(s, _mm256_cmp_ps::<_CMP_ORD_Q>(s, s));
            _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(s, lowest), highest))
        });
        let a = _mm256_packs_epi32(r[0], r[1]);
        let b = _mm256_packs_epi32(r[2], r[3]);
        let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
        // SAFETY: `q` has 32 bytes.
        unsafe { _mm256_storeu_si256(q.as_mut_ptr().cast(), bytes) };
    }
}

#[target_feature(enable = "avx2,fma")]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let va = _mm256_set1_ps(a);
    let (cx, rx) = x.get(..n).unwrap_or(&[]).as_chunks::<8>();
    let (cy, ry) = y.get_mut(..n).unwrap_or(&mut []).as_chunks_mut::<8>();
    for (px, py) in cx.iter().zip(cy) {
        // SAFETY: both chunks hold exactly 8 floats.
        unsafe {
            let r = _mm256_fmadd_ps(va, _mm256_loadu_ps(px.as_ptr()), _mm256_loadu_ps(py.as_ptr()));
            _mm256_storeu_ps(py.as_mut_ptr(), r);
        }
    }
    for (py, v) in ry.iter_mut().zip(rx) {
        *py += a * v;
    }
}
