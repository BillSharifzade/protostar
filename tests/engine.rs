//! End-to-end checks of the forward pass on generated tiny models.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use protostar::gguf::{DType, Gguf};
use protostar::kernels::Choice;
use protostar::model::{Model, Runtime, Session};
use protostar::quant::decode_row;
use protostar::tiny::{Options, Vocab, build};

fn load(o: &Options) -> (Gguf, Model) {
    let g = Gguf::from_vec(build(o)).unwrap();
    let m = Model::from_gguf(&g).unwrap();
    (g, m)
}

fn tensor(g: &Gguf, name: &str) -> Vec<f32> {
    let t = g.tensor(name).unwrap();
    let n = t.n_elements() as usize;
    let mut out = vec![0.0; n];
    decode_row(t.dtype.unwrap(), g.tensor_bytes(t).unwrap(), &mut out);
    out
}

/// A direct, unoptimised forward pass in f64 over the dequantised weights.
fn reference_logits(g: &Gguf, m: &Model, tokens: &[u32]) -> Vec<f64> {
    let c = &m.config;
    let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
    let get = |n: &str| tensor(g, n).iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    let norm = |x: &[f64], w: &[f64]| {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        x.iter().zip(w).map(|(v, w)| v / (ms + f64::from(c.rms_eps)).sqrt() * w).collect::<Vec<_>>()
    };
    let mv = |w: &[f64], x: &[f64], rows: usize| {
        (0..rows).map(|r| (0..x.len()).map(|i| w[r * x.len() + i] * x[i]).sum::<f64>()).collect::<Vec<_>>()
    };
    let embd = get("token_embd.weight");
    let mut xs: Vec<Vec<f64>> =
        tokens.iter().map(|&t| embd[t as usize * c.n_embd..(t as usize + 1) * c.n_embd].to_vec()).collect();
    let mut keys: Vec<Vec<Vec<f64>>> = vec![Vec::new(); c.n_layer];
    let mut vals: Vec<Vec<Vec<f64>>> = vec![Vec::new(); c.n_layer];
    let rope = |v: &mut [f64], pos: usize| {
        for h in v.chunks_mut(hd) {
            for i in 0..c.rope_dim / 2 {
                let theta = pos as f64 * f64::from(c.rope_base).powf(-2.0 * i as f64 / c.rope_dim as f64);
                let (s, co) = theta.sin_cos();
                let (a, b) = (h[2 * i], h[2 * i + 1]);
                h[2 * i] = a * co - b * s;
                h[2 * i + 1] = a * s + b * co;
            }
        }
    };
    for l in 0..c.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}.weight");
        let (an, wq, wk, wv, wo) =
            (get(&p("attn_norm")), get(&p("attn_q")), get(&p("attn_k")), get(&p("attn_v")), get(&p("attn_output")));
        let (fnm, wg, wu, wd) = (get(&p("ffn_norm")), get(&p("ffn_gate")), get(&p("ffn_up")), get(&p("ffn_down")));
        for (pos, x) in xs.iter_mut().enumerate() {
            let h = norm(x, &an);
            let mut q = mv(&wq, &h, nh * hd);
            let mut k = mv(&wk, &h, nkv * hd);
            let v = mv(&wv, &h, nkv * hd);
            rope(&mut q, pos);
            rope(&mut k, pos);
            keys[l].push(k);
            vals[l].push(v);
            let mut att = vec![0.0; nh * hd];
            for head in 0..nh {
                let g = head / (nh / nkv);
                let qh = &q[head * hd..(head + 1) * hd];
                let sc: Vec<f64> = keys[l]
                    .iter()
                    .map(|k| {
                        k[g * hd..(g + 1) * hd].iter().zip(qh).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()
                    })
                    .collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for (w, v) in e.iter().zip(&vals[l]) {
                    for d in 0..hd {
                        att[head * hd + d] += w / z * v[g * hd + d];
                    }
                }
            }
            let o = mv(&wo, &att, c.n_embd);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let h = norm(x, &fnm);
            let (gt, up) = (mv(&wg, &h, c.n_ff), mv(&wu, &h, c.n_ff));
            let hid: Vec<f64> = gt.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let d = mv(&wd, &hid, c.n_embd);
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
    }
    let last = norm(xs.last().unwrap(), &get("output_norm.weight"));
    let out = if g.tensor("output.weight").is_some() { get("output.weight") } else { embd };
    mv(&out, &last, c.n_vocab)
}

fn logits_of(m: &Model, threads: usize, kernels: Choice, tokens: &[u32]) -> Vec<f32> {
    let rt = Runtime::new(threads, kernels).unwrap();
    let mut s = Session::new(m, &rt, 128).unwrap();
    s.forward(tokens).unwrap().to_vec()
}

const PROMPT: [u32; 9] = [5, 99, 17, 200, 3, 41, 41, 7, 120];

#[test]
fn forward_matches_an_f64_reference_for_every_dtype() {
    // Tolerance relative to the spread of the logits. Float weights differ only by rounding;
    // quantised weights also quantise the activations to 8 bits.
    for (dtype, tol) in
        [(DType::F32, 2e-4), (DType::F16, 2e-4), (DType::Q8_0, 0.03), (DType::Q4_0, 0.03), (DType::Q4_1, 0.03)]
    {
        let (g, m) = load(&Options { dtype, ..Options::default() });
        let want = reference_logits(&g, &m, &PROMPT);
        let got = logits_of(&m, 2, Choice::Auto, &PROMPT);
        let spread = want.iter().cloned().fold(f64::MIN, f64::max) - want.iter().cloned().fold(f64::MAX, f64::min);
        let worst = want.iter().zip(&got).map(|(w, g)| (w - f64::from(*g)).abs()).fold(0.0, f64::max);
        assert!(worst <= tol * spread, "{dtype:?}: worst error {worst} of spread {spread}");
        let top = |v: &[f64]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        if matches!(dtype, DType::F32 | DType::F16) {
            let gv: Vec<f64> = got.iter().map(|&v| f64::from(v)).collect();
            assert_eq!(top(&want), top(&gv), "{dtype:?}");
        }
    }
}

#[test]
fn tied_embeddings_work() {
    let (g, m) = load(&Options { separate_output: false, dtype: DType::F32, ..Options::default() });
    let want = reference_logits(&g, &m, &PROMPT);
    let got = logits_of(&m, 1, Choice::Scalar, &PROMPT);
    let spread = want.iter().cloned().fold(f64::MIN, f64::max) - want.iter().cloned().fold(f64::MAX, f64::min);
    assert!(want.iter().zip(&got).all(|(w, g)| (w - f64::from(*g)).abs() < 2e-4 * spread));
}

#[test]
fn results_do_not_depend_on_the_number_of_threads() {
    for dtype in [DType::F32, DType::F16, DType::Q8_0, DType::Q4_0, DType::Q4_1] {
        let (_, m) = load(&Options { dtype, ..Options::default() });
        let one = logits_of(&m, 1, Choice::Auto, &PROMPT);
        for threads in [2, 3, 7] {
            assert_eq!(one, logits_of(&m, threads, Choice::Auto, &PROMPT), "{dtype:?} with {threads} threads");
        }
    }
}

#[test]
fn simd_and_scalar_models_agree() {
    if protostar::kernels::Kernels::avx2().is_none() {
        return;
    }
    for dtype in [DType::F32, DType::F16, DType::Q8_0, DType::Q4_0, DType::Q4_1] {
        let (_, m) = load(&Options { dtype, ..Options::default() });
        let a = logits_of(&m, 2, Choice::Scalar, &PROMPT);
        let b = logits_of(&m, 2, Choice::Avx2, &PROMPT);
        let spread = a.iter().cloned().fold(f32::MIN, f32::max) - a.iter().cloned().fold(f32::MAX, f32::min);
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
        assert!(worst <= 1e-3 * spread, "{dtype:?}: {worst} vs spread {spread}");
    }
}

#[test]
fn batched_prompt_equals_token_by_token() {
    // The same tokens fed in one batch (a matrix product) or singly (a matrix-vector product)
    // must give the same logits, which also exercises the cache.
    let (_, m) = load(&Options { dtype: DType::Q8_0, ..Options::default() });
    let rt = Runtime::new(2, Choice::Auto).unwrap();
    let long: Vec<u32> = (0..150).map(|i| (i * 7 + 3) % 250).collect();
    let mut a = Session::new(&m, &rt, 200).unwrap();
    let batched = a.forward(&long).unwrap().to_vec();
    let mut b = Session::new(&m, &rt, 200).unwrap();
    let mut last = Vec::new();
    for t in &long {
        last = b.forward(&[*t]).unwrap().to_vec();
    }
    let spread = batched.iter().cloned().fold(f32::MIN, f32::max) - batched.iter().cloned().fold(f32::MAX, f32::min);
    let worst = batched.iter().zip(&last).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    assert!(worst <= 1e-4 * spread, "{worst} vs {spread}");
}

#[test]
fn requests_that_do_not_fit_are_errors() {
    let (_, m) = load(&Options::default());
    let rt = Runtime::new(1, Choice::Scalar).unwrap();
    let mut s = Session::new(&m, &rt, 4).unwrap();
    assert!(s.forward(&[]).is_err());
    assert!(s.forward(&[u32::MAX]).is_err());
    assert!(s.forward(&[1, 2, 3, 4, 5]).is_err());
    assert!(s.forward(&[1, 2, 3, 4]).is_ok());
    assert!(s.forward(&[1]).is_err());
    assert!(Session::new(&m, &rt, 0).is_err());
    assert!(Session::new(&m, &rt, usize::MAX / 8).is_err());
}

#[test]
fn spm_model_loads_and_runs() {
    let (_, m) = load(&Options { vocab: Vocab::Spm, dtype: DType::Q4_0, ..Options::default() });
    let ids = m.tokenizer.encode("once upon a time", true, true);
    assert_eq!(ids[0], m.tokenizer.bos().unwrap());
    let logits = logits_of(&m, 2, Choice::Auto, &ids);
    assert_eq!(logits.len(), m.config.n_vocab);
    assert!(logits.iter().all(|v| v.is_finite()));
}
