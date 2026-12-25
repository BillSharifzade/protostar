//! Dot-product kernels, one portable and one AVX2, selected at run time.
//!
//! A [`Kernels`] value is a table of function pointers. [`Kernels::avx2`] returns a table only
//! if the running CPU reports AVX2, FMA and F16C, which is what makes the safe wrappers in
//! `avx2` sound. The scalar table works everywhere and is the specification the AVX2 table
//! is tested against.

use crate::gguf::DType;
use crate::quant::{QK, f16_to_f32, le_u16};

#[cfg(target_arch = "x86_64")]
mod avx2;

/// Which kernels to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Choice {
    /// AVX2 if the CPU has it, otherwise scalar.
    #[default]
    Auto,
    /// Portable code only.
    Scalar,
    /// AVX2 only; selecting it on a CPU without AVX2 is an error.
    Avx2,
}

impl std::str::FromStr for Choice {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "scalar" => Ok(Self::Scalar),
            "avx2" => Ok(Self::Avx2),
            other => Err(format!("unknown kernel set {other:?} (expected auto, scalar or avx2)")),
        }
    }
}

/// Four quantised activation rows (scales and values) against one weight row.
pub(crate) type Dot4Quant = fn(&[u8], &[&[f32]; 4], &[&[i8]; 4]) -> [f32; 4];

/// The kernel table.
#[derive(Clone, Copy)]
pub struct Kernels {
    name: &'static str,
    dot_f32: fn(&[f32], &[f32]) -> f32,
    dot_f32w: fn(&[u8], &[f32]) -> f32,
    dot_f16: fn(&[u8], &[f32]) -> f32,
    dot_q8_0: fn(&[u8], &[f32], &[i8]) -> f32,
    dot_q4_0: fn(&[u8], &[f32], &[i8]) -> f32,
    dot_q4_1: fn(&[u8], &[f32], &[i8]) -> f32,
    axpy: fn(f32, &[f32], &mut [f32]),
    dot4_f32w: fn(&[u8], &[&[f32]; 4]) -> [f32; 4],
    dot4_f16: fn(&[u8], &[&[f32]; 4]) -> [f32; 4],
    dot4_q8_0: Dot4Quant,
    dot4_q4_0: Dot4Quant,
    dot4_q4_1: Dot4Quant,
    quantize: fn(&[f32], &mut [f32], &mut [i8]),
}

impl std::fmt::Debug for Kernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Kernels({})", self.name)
    }
}

impl Kernels {
    /// The portable kernels.
    pub fn scalar() -> Self {
        Self {
            name: "scalar",
            dot_f32,
            dot_f32w,
            dot_f16,
            dot_q8_0,
            dot_q4_0,
            dot_q4_1,
            axpy,
            dot4_f32w,
            dot4_f16,
            dot4_q8_0,
            dot4_q4_0,
            dot4_q4_1,
            quantize: crate::quant::quantize_blocks,
        }
    }

    /// The AVX2 kernels, if this CPU can run them.
    pub fn avx2() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            avx2::table()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            None
        }
    }

    /// Resolves a [`Choice`].
    pub fn select(choice: Choice) -> Result<Self, String> {
        match choice {
            Choice::Scalar => Ok(Self::scalar()),
            Choice::Auto => Ok(Self::avx2().unwrap_or_else(Self::scalar)),
            Choice::Avx2 => Self::avx2().ok_or_else(|| "this CPU does not report AVX2, FMA and F16C".to_owned()),
        }
    }

    /// `"scalar"` or `"avx2"`.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Dot product of two `f32` slices of equal length.
    #[inline]
    pub fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        (self.dot_f32)(a, b)
    }

    /// `y += a * x`.
    #[inline]
    pub fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        (self.axpy)(a, x, y);
    }

    /// Dot product of one weight row (`row`, in `dtype`'s layout) with an activation row.
    ///
    /// `xf` is the activation as `f32`; `xs` and `xq` are the same activation quantised to
    /// Q8_0 (scales and values). Which of them is read depends on `dtype`.
    #[inline]
    pub fn dot_row(&self, dtype: DType, row: &[u8], xf: &[f32], xs: &[f32], xq: &[i8]) -> f32 {
        match dtype {
            DType::F32 => (self.dot_f32w)(row, xf),
            DType::F16 => (self.dot_f16)(row, xf),
            DType::Q8_0 => (self.dot_q8_0)(row, xs, xq),
            DType::Q4_0 => (self.dot_q4_0)(row, xs, xq),
            DType::Q4_1 => (self.dot_q4_1)(row, xs, xq),
        }
    }
}

impl Kernels {
    /// Quantises whole blocks of activations to Q8_0: see [`crate::quant::quantize_blocks`].
    #[inline]
    pub fn quantize(&self, x: &[f32], scales: &mut [f32], qs: &mut [i8]) {
        (self.quantize)(x, scales, qs);
    }

    /// [`Kernels::dot_row`] for four activation rows at once, reading the weight row only once.
    ///
    /// Element `c` of the result is the dot product with activation `c`. For the quantised
    /// types it is bit for bit what `dot_row` gives for that activation; for `F32` and `F16`
    /// it can differ in the last bits, because the sums are accumulated in a different order.
    #[inline]
    pub fn dot_row4(&self, dtype: DType, row: &[u8], xf: &[&[f32]; 4], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
        match dtype {
            DType::F32 => (self.dot4_f32w)(row, xf),
            DType::F16 => (self.dot4_f16)(row, xf),
            DType::Q8_0 => (self.dot4_q8_0)(row, xs, xq),
            DType::Q4_0 => (self.dot4_q4_0)(row, xs, xq),
            DType::Q4_1 => (self.dot4_q4_1)(row, xs, xq),
        }
    }
}

// The portable four-column kernels are four single dot products: that is the specification of
// what the AVX2 versions compute.

pub(crate) fn dot4_f32w(w: &[u8], x: &[&[f32]; 4]) -> [f32; 4] {
    x.map(|x| dot_f32w(w, x))
}

pub(crate) fn dot4_f16(w: &[u8], x: &[&[f32]; 4]) -> [f32; 4] {
    x.map(|x| dot_f16(w, x))
}

pub(crate) fn dot4_q8_0(w: &[u8], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
    std::array::from_fn(|c| dot_q8_0(w, xs[c], xq[c]))
}

pub(crate) fn dot4_q4_0(w: &[u8], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
    std::array::from_fn(|c| dot_q4_0(w, xs[c], xq[c]))
}

pub(crate) fn dot4_q4_1(w: &[u8], xs: &[&[f32]; 4], xq: &[&[i8]; 4]) -> [f32; 4] {
    std::array::from_fn(|c| dot_q4_1(w, xs[c], xq[c]))
}

pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // Eight independent partial sums, combined at the end, so the compiler can vectorise.
    let mut acc = [0.0f32; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

pub(crate) fn dot_f32w(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let ((cw, rw), (cx, rx)) = (w.as_chunks::<32>(), x.as_chunks::<8>());
    let tail: f32 = rw.as_chunks::<4>().0.iter().zip(rx).map(|(c, x)| f32::from_le_bytes(*c) * x).sum();
    for (wc, xc) in cw.iter().zip(cx) {
        for i in 0..8 {
            acc[i] += f32::from_le_bytes([wc[4 * i], wc[4 * i + 1], wc[4 * i + 2], wc[4 * i + 3]]) * xc[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

pub(crate) fn dot_f16(w: &[u8], x: &[f32]) -> f32 {
    w.as_chunks::<2>().0.iter().zip(x).map(|(h, x)| f16_to_f32(le_u16(h)) * x).sum()
}

pub(crate) fn dot_q8_0(w: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut sum = 0.0f32;
    for ((wb, &dx), xb) in w.as_chunks::<34>().0.iter().zip(xs).zip(xq.as_chunks::<QK>().0) {
        let dw = f16_to_f32(le_u16(wb));
        let isum: i32 = wb.iter().skip(2).zip(xb).map(|(&a, &b)| i32::from(a as i8) * i32::from(b)).sum();
        sum += dw * dx * isum as f32;
    }
    sum
}

pub(crate) fn dot_q4_0(w: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut sum = 0.0f32;
    for ((wb, &dx), xb) in w.as_chunks::<18>().0.iter().zip(xs).zip(xq.as_chunks::<QK>().0) {
        let dw = f16_to_f32(le_u16(wb));
        let (lo, hi) = xb.split_at(QK / 2);
        let mut isum = 0i32;
        for ((&q, &xl), &xh) in wb.iter().skip(2).zip(lo).zip(hi) {
            isum += (i32::from(q & 0x0f) - 8) * i32::from(xl) + (i32::from(q >> 4) - 8) * i32::from(xh);
        }
        sum += dw * dx * isum as f32;
    }
    sum
}

pub(crate) fn dot_q4_1(w: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut sum = 0.0f32;
    for ((wb, &dx), xb) in w.as_chunks::<20>().0.iter().zip(xs).zip(xq.as_chunks::<QK>().0) {
        let dw = f16_to_f32(le_u16(wb));
        let mw = f16_to_f32(le_u16(wb.get(2..).unwrap_or(&[])));
        let (lo, hi) = xb.split_at(QK / 2);
        let (mut qx, mut x_sum) = (0i32, 0i32);
        for ((&q, &xl), &xh) in wb.iter().skip(4).zip(lo).zip(hi) {
            qx += i32::from(q & 0x0f) * i32::from(xl) + i32::from(q >> 4) * i32::from(xh);
            x_sum += i32::from(xl) + i32::from(xh);
        }
        sum += dx * (dw * qx as f32 + mw * x_sum as f32);
    }
    sum
}

pub(crate) fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{Q8Batch, decode_row, encode};
    use proptest::prelude::*;

    /// Both kernel sets must agree to within the rounding error of reordered f32 sums.
    ///
    /// Integer parts are exact in both, so the only difference is the order of float additions.
    /// A sum of `n` terms in any order is within `(n - 1) * EPSILON * sum(|term|)` of the exact
    /// value, so two orders differ by at most twice that. The test uses `2 * n * EPSILON`.
    fn tolerance(n: usize, abs_sum: f32) -> f32 {
        2.0 * n as f32 * f32::EPSILON * abs_sum + 1e-30
    }

    fn avx2_or_skip() -> Option<Kernels> {
        let k = Kernels::avx2();
        if k.is_none() {
            eprintln!("AVX2 not available: skipping SIMD comparison");
        }
        k
    }

    proptest! {
        #[test]
        fn dot_f32_agrees(v in proptest::collection::vec((-100.0f32..100.0, -100.0f32..100.0), 0..700)) {
            let Some(simd) = avx2_or_skip() else { return Ok(()) };
            let (a, b): (Vec<f32>, Vec<f32>) = v.into_iter().unzip();
            let s = Kernels::scalar().dot_f32(&a, &b);
            let v = simd.dot_f32(&a, &b);
            let abs: f32 = a.iter().zip(&b).map(|(x, y)| (x * y).abs()).sum();
            prop_assert!((s - v).abs() <= tolerance(a.len(), abs), "{s} vs {v}");
        }

        #[test]
        fn axpy_agrees(a in -10.0f32..10.0, x in proptest::collection::vec(-100.0f32..100.0, 0..300)) {
            let Some(simd) = avx2_or_skip() else { return Ok(()) };
            let mut y1: Vec<f32> = x.iter().map(|v| v * 0.5).collect();
            let mut y2 = y1.clone();
            Kernels::scalar().axpy(a, &x, &mut y1);
            simd.axpy(a, &x, &mut y2);
            for (p, q) in y1.iter().zip(&y2) {
                // fma rounds once, the scalar form twice: one extra rounding of the product.
                prop_assert!((p - q).abs() <= 2.0 * f32::EPSILON * (p.abs() + q.abs()) + 1e-5, "{p} vs {q}");
            }
        }

        #[test]
        fn quantised_dots_agree(
            blocks in 1usize..24,
            seed in any::<u64>(),
            scale in 0.001f32..50.0,
        ) {
            let Some(simd) = avx2_or_skip() else { return Ok(()) };
            let n = blocks * QK;
            let mut state = seed | 1;
            let mut next = move || {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
            };
            let w: Vec<f32> = (0..n).map(|_| next() * scale).collect();
            let x: Vec<f32> = (0..n).map(|_| next() * 3.0).collect();
            let mut q = Q8Batch::default();
            q.quantize(&x, n);
            let (xs, xq) = q.row(0);
            for dtype in [DType::F32, DType::Q8_0, DType::Q4_0, DType::Q4_1, DType::F16] {
                let row = encode(dtype, &w).unwrap();
                let s = Kernels::scalar().dot_row(dtype, &row, &x, xs, xq);
                let v = simd.dot_row(dtype, &row, &x, xs, xq);
                // Magnitude of the terms, from the decoded weights.
                let mut dec = vec![0.0; n];
                decode_row(dtype, &row, &mut dec);
                let abs: f32 = dec.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum::<f32>() * 1.1;
                prop_assert!((s - v).abs() <= tolerance(n, abs), "{dtype:?}: {s} vs {v}");
            }
        }

        /// The vector activation quantiser gives the scalar one's scales and values, bit for bit.
        #[test]
        fn quantiser_agrees_with_scalar(
            blocks in 1usize..12,
            seed in any::<u64>(),
            scale in prop_oneof![Just(0.0f32), Just(1e-30f32), 0.001f32..1000.0, Just(1e30f32)],
            special in 0u8..5,
        ) {
            let Some(simd) = avx2_or_skip() else { return Ok(()) };
            let mut state = seed | 1;
            let mut next = move || {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                state
            };
            let mut x: Vec<f32> = (0..blocks * QK)
                .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale)
                .collect();
            // Values on exact rounding ties, and a few non-finite ones.
            for (i, v) in x.iter_mut().enumerate() {
                match (special, i % 7) {
                    (1, 0) => *v = (i % 255) as f32 - 127.0,
                    (2, 0) => *v = f32::NAN,
                    (2, 3) => *v = f32::INFINITY,
                    (3, 0) => *v = -0.0,
                    (3, 1) => *v = f32::MIN_POSITIVE / 4.0,
                    // Tiny values of both signs: `127 / amax` overflows to infinity, so the scaled values
                    // are infinite and must saturate to -127 and 127 alike.
                    (4, _) => *v = if i % 2 == 0 { f32::MIN_POSITIVE / 4.0 } else { -f32::MIN_POSITIVE / 4.0 },
                    _ => {}
                }
            }
            let mut sa = vec![0.0f32; blocks];
            let mut qa = vec![0i8; x.len()];
            let mut sb = vec![0.0f32; blocks];
            let mut qb = vec![0i8; x.len()];
            Kernels::scalar().quantize(&x, &mut sa, &mut qa);
            simd.quantize(&x, &mut sb, &mut qb);
            prop_assert_eq!(sa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), sb.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            // The dot-product kernels need -128 never to occur.
            prop_assert!(qa.iter().all(|&q| q != i8::MIN));
            prop_assert_eq!(qa, qb);
        }

        /// Four columns at once give what four single dot products give.
        #[test]
        fn four_columns_match_single_columns(
            blocks in 0usize..20,
            extra in 0usize..8,
            seed in any::<u64>(),
            scale in 0.001f32..50.0,
        ) {
            let mut state = seed | 1;
            let mut next = move || {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
            };
            for dtype in [DType::F32, DType::F16, DType::Q8_0, DType::Q4_0, DType::Q4_1] {
                // Quantised rows are whole blocks; float rows may end in a partial group.
                let n = blocks * QK + if matches!(dtype, DType::F32 | DType::F16) { extra } else { 0 };
                let w: Vec<f32> = (0..n).map(|_| next() * scale).collect();
                let xs_f: Vec<Vec<f32>> = (0..4).map(|_| (0..n).map(|_| next() * 3.0).collect()).collect();
                let mut batches = Vec::new();
                for x in &xs_f {
                    let mut q = Q8Batch::default();
                    let m = n - n % QK;
                    q.quantize(&x[..m], m);
                    batches.push(q);
                }
                let row = encode(dtype, &w).unwrap();
                let xf: [&[f32]; 4] = std::array::from_fn(|c| xs_f[c].as_slice());
                let xs: [&[f32]; 4] = std::array::from_fn(|c| batches[c].row(0).0);
                let xq: [&[i8]; 4] = std::array::from_fn(|c| batches[c].row(0).1);
                let mut dec = vec![0.0; n];
                decode_row(dtype, &row, &mut dec);
                let quantised = !matches!(dtype, DType::F32 | DType::F16);
                for k in all_sets() {
                    let four = k.dot_row4(dtype, &row, &xf, &xs, &xq);
                    for c in 0..4 {
                        let one = k.dot_row(dtype, &row, xf[c], xs[c], xq[c]);
                        if quantised || k.name() == "scalar" {
                            // Same operations in the same order: identical bits.
                            prop_assert_eq!(four[c].to_bits(), one.to_bits(), "{:?} {} column {}", dtype, k.name(), c);
                        } else {
                            let abs: f32 = dec.iter().zip(xf[c]).map(|(a, b)| (a * b).abs()).sum::<f32>() * 1.1;
                            prop_assert!((four[c] - one).abs() <= tolerance(n, abs), "{dtype:?}: {} vs {one}", four[c]);
                        }
                    }
                }
            }
        }
    }

    /// Every kernel set this CPU can run, scalar first.
    fn all_sets() -> Vec<Kernels> {
        let mut sets = vec![Kernels::scalar()];
        sets.extend(Kernels::avx2());
        sets
    }

    /// With both scales 1 the dot product of a block is an integer the float sum represents
    /// exactly, so every kernel set must give exactly `32 * w * x` for every weight `w` and every
    /// activation `x` the quantiser can produce (-127 to 127), including w = -128 and x = +-127
    /// and the sign handling that `sign` + `maddubs`/`dpbusd` need.
    #[test]
    fn integer_dots_are_exact_for_every_value_pair() {
        const ONE: [u8; 2] = 0x3c00u16.to_le_bytes();
        for k in all_sets() {
            for w in -128i32..=127 {
                // A Q8_0 block of w, and a Q4_0 block of (w & 15) - 8, which is only defined for w in -8..=7.
                let mut q8 = ONE.to_vec();
                q8.extend(std::iter::repeat_n(w as i8 as u8, 32));
                let mut q4 = ONE.to_vec();
                let nib = ((w + 8) & 15) as u8;
                q4.extend(std::iter::repeat_n(nib | (nib << 4), 16));
                let w4 = (i32::from(nib) - 8) as f32;
                for x in -127i32..=127 {
                    let xq = [x as i8; 32];
                    let got = k.dot_row(DType::Q8_0, &q8, &[], &[1.0], &xq);
                    assert_eq!(got, (32 * w * x) as f32, "{} Q8_0 w={w} x={x}", k.name());
                    let got = k.dot_row(DType::Q4_0, &q4, &[], &[1.0], &xq);
                    assert_eq!(got, 32.0 * w4 * x as f32, "{} Q4_0 w={w4} x={x}", k.name());
                    // Four columns at once, each a different multiple of x so that mixing them up shows.
                    let xs4 = [&[1.0f32][..]; 4];
                    let cols: [[i8; 32]; 4] = [[x as i8; 32], [-x as i8; 32], [0; 32], [x as i8; 32]];
                    let xq4: [&[i8]; 4] = std::array::from_fn(|c| &cols[c][..]);
                    let want = [32.0 * w4 * x as f32, -32.0 * w4 * x as f32, 0.0, 32.0 * w4 * x as f32];
                    let got4 = k.dot_row4(DType::Q4_0, &q4, &[&[]; 4], &xs4, &xq4);
                    assert_eq!(got4.map(|v| v + 0.0), want.map(|v| v + 0.0), "{} Q4_0 four w={w4} x={x}", k.name());
                    let want = [(32 * w * x) as f32, (-32 * w * x) as f32, 0.0, (32 * w * x) as f32];
                    let got4 = k.dot_row4(DType::Q8_0, &q8, &[&[]; 4], &xs4, &xq4);
                    assert_eq!(got4.map(|v| v + 0.0), want.map(|v| v + 0.0), "{} Q8_0 four w={w} x={x}", k.name());
                }
            }
        }
    }

    #[test]
    fn extreme_blocks_do_not_saturate() {
        // All weights -128 and activations 127: the largest products maddubs sees.
        let Some(simd) = avx2_or_skip() else { return };
        let mut row = Vec::new();
        for _ in 0..4 {
            row.extend_from_slice(&0x3c00u16.to_le_bytes()); // 1.0
            row.extend(std::iter::repeat_n(0x80u8, 32));
        }
        let xs = vec![1.0f32; 4];
        let xq = vec![127i8; 128];
        let want = Kernels::scalar().dot_row(DType::Q8_0, &row, &[], &xs, &xq);
        let got = simd.dot_row(DType::Q8_0, &row, &[], &xs, &xq);
        assert_eq!(want, -128.0 * 127.0 * 128.0);
        assert_eq!(got, want);
    }

    #[test]
    fn quantised_dot_approximates_float_dot() {
        let n = 256;
        let w: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let x: Vec<f32> = (0..n).map(|i| ((i * 53 % 97) as f32 - 48.0) / 48.0).collect();
        let exact: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let mut q = Q8Batch::default();
        q.quantize(&x, n);
        let (xs, xq) = q.row(0);
        let k = Kernels::scalar();
        for (dtype, tol) in
            [(DType::F32, 1e-4), (DType::F16, 0.05), (DType::Q8_0, 0.1), (DType::Q4_0, 1.5), (DType::Q4_1, 1.0)]
        {
            let row = encode(dtype, &w).unwrap();
            let got = k.dot_row(dtype, &row, &x, xs, xq);
            assert!((got - exact).abs() < tol, "{dtype:?}: {got} vs {exact}");
        }
    }
}
