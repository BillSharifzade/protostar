//! Choosing the next token.
//!
//! [`Sampler`] is the extension point: it receives the model's logits for the next position
//! and returns a token. Samplers wrap each other. [`Standard`] does temperature, top-k, top-p
//! and a seeded draw; [`Choices`] (see `examples/choices.rs`) forbids every token that would
//! leave a fixed set of answers and then hands over to another sampler.
//!
//! Convention: a sampler that rules tokens out writes `f32::NEG_INFINITY` into their logits
//! before it returns. `protostar look` reads those marks to show what was cut.

use crate::tokenizer::{TokenId, Tokenizer};

/// What a sampler may look at besides the logits.
#[derive(Debug, Clone, Copy)]
pub struct Context<'a> {
    /// Every token so far: the prompt, then what has been generated.
    pub history: &'a [TokenId],
    /// How many of those were generated.
    pub generated: usize,
    /// The vocabulary.
    pub tokenizer: &'a Tokenizer,
}

/// Picks the next token.
pub trait Sampler {
    /// Returns the next token. `logits` has one entry per token and may be modified.
    fn sample(&mut self, cx: &Context<'_>, logits: &mut [f32]) -> TokenId;

    /// Called with the token that was finally chosen, which stateful samplers use to follow
    /// along. The default does nothing.
    fn accept(&mut self, _token: TokenId) {}
}

impl<S: Sampler + ?Sized> Sampler for Box<S> {
    fn sample(&mut self, cx: &Context<'_>, logits: &mut [f32]) -> TokenId {
        (**self).sample(cx, logits)
    }
    fn accept(&mut self, token: TokenId) {
        (**self).accept(token);
    }
}

/// xoshiro256++, seeded through splitmix64. Small, fast, and the same on every platform.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// A generator that produces the same sequence for the same seed.
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        Self { s: [next(), next(), next(), next()] }
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let r = self.s[0].wrapping_add(self.s[3]).rotate_left(23).wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }

    /// A uniform number in `[0, 1)`.
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Settings for [`Standard`].
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// Softmax temperature. Zero or less means always take the most likely token.
    pub temperature: f32,
    /// Keep only this many most likely tokens. Zero keeps all.
    pub top_k: usize,
    /// Keep the smallest set of tokens whose probabilities add up to this. One keeps all.
    pub top_p: f32,
    /// Seed of the random generator.
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Self { temperature: 0.8, top_k: 40, top_p: 0.95, seed: 1 }
    }
}

/// Temperature, top-k, top-p, then a seeded draw. Applied in that order.
#[derive(Debug, Clone)]
pub struct Standard {
    params: Params,
    rng: Rng,
    order: Vec<u32>,
}

impl Standard {
    /// A sampler with the given settings.
    pub fn new(params: Params) -> Self {
        let rng = Rng::new(params.seed);
        Self { params, rng, order: Vec::new() }
    }

    /// Always the most likely token.
    pub fn greedy() -> Self {
        Self::new(Params { temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0 })
    }
}

/// Index of the largest logit; the lowest index wins ties. NaN counts as smallest.
pub fn argmax(logits: &[f32]) -> TokenId {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best = i;
            best_v = v;
        }
    }
    best as TokenId
}

impl Sampler for Standard {
    fn sample(&mut self, _cx: &Context<'_>, logits: &mut [f32]) -> TokenId {
        let p = &self.params;
        if p.temperature <= 0.0 || logits.len() < 2 {
            return argmax(logits);
        }
        for l in logits.iter_mut() {
            *l = if l.is_nan() { f32::NEG_INFINITY } else { *l / p.temperature };
        }
        // Candidates, most likely first; equal logits keep token order, so the result does not
        // depend on the sort algorithm.
        self.order.clear();
        self.order.extend(0..logits.len() as u32);
        let key = |&a: &u32, &b: &u32| {
            let (la, lb) = (
                logits.get(a as usize).copied().unwrap_or(f32::NEG_INFINITY),
                logits.get(b as usize).copied().unwrap_or(f32::NEG_INFINITY),
            );
            lb.total_cmp(&la).then(a.cmp(&b))
        };
        let keep = if p.top_k == 0 { logits.len() } else { p.top_k.min(logits.len()) };
        if keep < logits.len() {
            self.order.select_nth_unstable_by(keep - 1, key);
            self.order.truncate(keep);
        }
        self.order.sort_unstable_by(key);
        let top = logits.get(self.order.first().copied().unwrap_or(0) as usize).copied().unwrap_or(0.0);
        if !top.is_finite() {
            return argmax(logits);
        }
        // Probabilities of the survivors, then the nucleus.
        let mut probs: Vec<f32> = self
            .order
            .iter()
            .map(|&i| (logits.get(i as usize).copied().unwrap_or(f32::NEG_INFINITY) - top).exp())
            .collect();
        let total: f32 = probs.iter().sum();
        let mut cut = probs.len();
        if p.top_p < 1.0 {
            let mut acc = 0.0f32;
            for (i, pr) in probs.iter().enumerate() {
                acc += pr / total;
                if acc >= p.top_p {
                    cut = i + 1;
                    break;
                }
            }
        }
        probs.truncate(cut);
        let kept: f32 = probs.iter().sum();
        // Everything outside the nucleus is marked as excluded.
        let mut mask = vec![false; logits.len()];
        for &i in self.order.iter().take(cut) {
            if let Some(m) = mask.get_mut(i as usize) {
                *m = true;
            }
        }
        for (l, &m) in logits.iter_mut().zip(&mask) {
            if !m {
                *l = f32::NEG_INFINITY;
            }
        }
        let mut r = self.rng.uniform() * kept;
        for (&i, &pr) in self.order.iter().zip(&probs) {
            r -= pr;
            if r < 0.0 {
                return i;
            }
        }
        self.order.first().copied().unwrap_or(0)
    }
}

/// Probabilities from logits at temperature 1. Entries of negative infinity get zero.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().filter(|v| !v.is_nan()).fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return vec![0.0; logits.len()];
    }
    let mut out: Vec<f32> = logits.iter().map(|&v| if v.is_nan() { 0.0 } else { (v - max).exp() }).collect();
    let sum: f32 = out.iter().sum();
    out.iter_mut().for_each(|v| *v /= sum);
    out
}

/// The `n` largest logits as `(token, logit)`, largest first.
pub fn top_n(logits: &[f32], n: usize) -> Vec<(TokenId, f32)> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    let key = |&a: &u32, &b: &u32| {
        let (la, lb) = (
            logits.get(a as usize).copied().unwrap_or(f32::NEG_INFINITY),
            logits.get(b as usize).copied().unwrap_or(f32::NEG_INFINITY),
        );
        lb.total_cmp(&la).then(a.cmp(&b))
    };
    let n = n.min(idx.len());
    if n == 0 {
        return Vec::new();
    }
    if n < idx.len() {
        idx.select_nth_unstable_by(n - 1, key);
        idx.truncate(n);
    }
    idx.sort_unstable_by(key);
    idx.into_iter().map(|i| (i, logits.get(i as usize).copied().unwrap_or(f32::NEG_INFINITY))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn tok() -> Tokenizer {
        crate::tiny::tokenizer(&crate::tiny::Options::default()).unwrap()
    }

    #[test]
    fn rng_is_reproducible_and_spread() {
        let (mut a, mut b) = (super::Rng::new(7), super::Rng::new(7));
        let xs: Vec<u64> = (0..100).map(|_| a.next_u64()).collect();
        assert!(xs.iter().zip((0..100).map(|_| b.next_u64())).all(|(x, y)| *x == y));
        let mut c = super::Rng::new(8);
        assert_ne!(xs[0], c.next_u64());
        let mean: f32 = (0..10_000).map(|_| a.uniform()).sum::<f32>() / 10_000.0;
        assert!((mean - 0.5).abs() < 0.02, "{mean}");
    }

    proptest! {
        #[test]
        fn sampling_respects_top_k_and_top_p(
            logits in proptest::collection::vec(-20.0f32..20.0, 2..60),
            top_k in 0usize..10,
            top_p in 0.05f32..1.0,
            seed in any::<u64>(),
        ) {
            let t = tok();
            let cx = Context { history: &[], generated: 0, tokenizer: &t };
            let mut s = Standard::new(Params { temperature: 0.9, top_k, top_p, seed });
            let mut l = logits.clone();
            let chosen = s.sample(&cx, &mut l) as usize;
            prop_assert!(chosen < logits.len());
            prop_assert!(l[chosen].is_finite(), "the chosen token must survive the filters");
            if top_k > 0 {
                let alive = l.iter().filter(|v| v.is_finite()).count();
                prop_assert!(alive <= top_k);
            }
        }

        #[test]
        fn same_seed_same_tokens(logits in proptest::collection::vec(-5.0f32..5.0, 2..50), seed in any::<u64>()) {
            let t = tok();
            let cx = Context { history: &[], generated: 0, tokenizer: &t };
            let run = || {
                let mut s = Standard::new(Params { seed, ..Params::default() });
                (0..20).map(|_| s.sample(&cx, &mut logits.clone())).collect::<Vec<_>>()
            };
            prop_assert_eq!(run(), run());
        }
    }

    #[test]
    fn greedy_takes_the_lowest_index_on_ties() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NAN, 0.5]), 1);
    }

    #[test]
    fn low_temperature_approaches_greedy_and_high_spreads() {
        let t = tok();
        let cx = Context { history: &[], generated: 0, tokenizer: &t };
        let logits = [2.0, 1.0, 0.5, 0.0];
        let count = |temp: f32| {
            let mut s = Standard::new(Params { temperature: temp, top_k: 0, top_p: 1.0, seed: 3 });
            let mut hits = [0usize; 4];
            for _ in 0..2000 {
                hits[s.sample(&cx, &mut logits.clone()) as usize] += 1;
            }
            hits
        };
        assert!(count(0.05)[0] > 1990);
        assert!(count(5.0)[3] > 200);
    }

    #[test]
    fn top_n_orders_by_logit() {
        let top = top_n(&[0.1, 0.9, 0.5, 0.7], 3);
        assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 3, 2]);
    }
}
