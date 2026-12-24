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
fn axpy_entry(a: f32, x: &[f32], y: &mut [f32]) {
    // SAFETY: as above.
    unsafe { axpy(a, x, y) }
}

#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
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
    let (ca, cb) = (a.chunks_exact(32), b.chunks_exact(32));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `x` and `y` hold 32 floats, so the 8 floats at offset `8 * k` exist.
            let (p, q) = unsafe { (_mm256_loadu_ps(x.as_ptr().add(8 * k)), _mm256_loadu_ps(y.as_ptr().add(8 * k))) };
            *acc = _mm256_fmadd_ps(p, q, *acc);
        }
    }
    let (ca, cb) = (ra.chunks_exact(8), rb.chunks_exact(8));
    let (ta, tb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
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
    let (cw, cx) = (w.chunks_exact(128), x.chunks_exact(32));
    let (rw, rx) = (cw.remainder(), cx.remainder());
    for (wb, xb) in cw.zip(cx) {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `wb` holds 32 floats (128 bytes) and `xb` 32 floats; offset `k` selects
            // 8 of each.
            let (p, q) =
                unsafe { (_mm256_loadu_ps(wb.as_ptr().add(32 * k).cast()), _mm256_loadu_ps(xb.as_ptr().add(8 * k))) };
            *acc = _mm256_fmadd_ps(p, q, *acc);
        }
    }
    let mut tail = 0.0f32;
    for (c, v) in rw.chunks_exact(4).zip(rx) {
        tail += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * v;
    }
    hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]))) + tail
}

#[target_feature(enable = "avx2,fma,f16c")]
fn dot_f16(w: &[u8], x: &[f32]) -> f32 {
    let n = (w.len() / 2).min(x.len());
    let (w, x) = (w.get(..n * 2).unwrap_or(&[]), x.get(..n).unwrap_or(&[]));
    let mut acc = [_mm256_setzero_ps(); 2];
    let (cw, cx) = (w.chunks_exact(32), x.chunks_exact(16));
    let (rw, rx) = (cw.remainder(), cx.remainder());
    for (wb, xb) in cw.zip(cx) {
        for (k, acc) in acc.iter_mut().enumerate() {
            // SAFETY: `wb` holds 16 halves (32 bytes) and `xb` 16 floats; offset `k` selects
            // 8 halves (16 bytes) and 8 floats inside them.
            let (h, f) =
                unsafe { (_mm_loadu_si128(wb.as_ptr().add(16 * k).cast()), _mm256_loadu_ps(xb.as_ptr().add(8 * k))) };
            *acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h), f, *acc);
        }
    }
    let mut tail = 0.0f32;
    for (h, v) in rw.chunks_exact(2).zip(rx) {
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
    for ((wb, &dx), xb) in w.chunks_exact(34).zip(xs).zip(xq.chunks_exact(QK)) {
        let dw = crate::quant::f16_to_f32(crate::quant::le_u16(wb));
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
    for ((wb, &dx), xb) in w.chunks_exact(18).zip(xs).zip(xq.chunks_exact(QK)) {
        let dw = crate::quant::f16_to_f32(crate::quant::le_u16(wb));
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
    for ((wb, &dx), xb) in w.chunks_exact(20).zip(xs).zip(xq.chunks_exact(QK)) {
        let dw = crate::quant::f16_to_f32(crate::quant::le_u16(wb));
        let mw = crate::quant::f16_to_f32(crate::quant::le_u16(wb.get(2..).unwrap_or(&[])));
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

#[target_feature(enable = "avx2,fma")]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let va = _mm256_set1_ps(a);
    let (cx, cy) = (x.get(..n).unwrap_or(&[]).chunks_exact(8), y.get_mut(..n).unwrap_or(&mut []).chunks_exact_mut(8));
    let tail = cx.remainder().len();
    let mut tx: [f32; 8] = [0.0; 8];
    tx.iter_mut().zip(cx.remainder()).for_each(|(t, v)| *t = *v);
    let mut cy = cy;
    for (px, py) in cx.zip(&mut cy) {
        // SAFETY: both chunks hold exactly 8 floats.
        unsafe {
            let r = _mm256_fmadd_ps(va, _mm256_loadu_ps(px.as_ptr()), _mm256_loadu_ps(py.as_ptr()));
            _mm256_storeu_ps(py.as_mut_ptr(), r);
        }
    }
    for (py, v) in cy.into_remainder().iter_mut().zip(tx.iter()).take(tail) {
        *py += a * v;
    }
}
