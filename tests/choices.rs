//! The `Choices` sampler from `examples/choices.rs`, run against a tiny random model: whatever
//! the weights say, the output must be exactly one of the choices.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

#[path = "../examples/choices.rs"]
mod example;

use example::Choices;
use protostar::generate::{Stop, generate};
use protostar::gguf::{DType, Gguf};
use protostar::kernels::Choice;
use protostar::model::{Model, Runtime, Session};
use protostar::sampler::{Params, Standard};
use protostar::tiny::{Options, Vocab, build};
use std::ops::ControlFlow;

fn run(vocab: Vocab, choices: &[&str], seed: u64, temperature: f32) -> (String, Stop) {
    let g = Gguf::from_vec(build(&Options { vocab, dtype: DType::Q8_0, ..Options::default() })).unwrap();
    let m = Model::from_gguf(&g).unwrap();
    let rt = Runtime::new(2, Choice::Auto).unwrap();
    let mut s = Session::new(&m, &rt, 128).unwrap();
    let inner = Standard::new(Params { temperature, top_k: 0, top_p: 1.0, seed });
    let mut sampler = Choices::new(&m.tokenizer, choices, inner);
    let prompt = m.tokenizer.encode("once upon a time", true, true);
    let mut out = Vec::new();
    let (stop, _) = generate(&mut s, &prompt, 40, &mut sampler, |step| {
        if !step.is_end {
            out.push(step.token);
        }
        ControlFlow::Continue(())
    })
    .unwrap();
    (m.tokenizer.decode(&out, false), stop)
}

#[test]
fn output_is_always_one_of_the_choices() {
    let choices = ["the", "upon", "time", "the dog", "happy sun"];
    for vocab in [Vocab::Bpe, Vocab::Spm] {
        for seed in 0..40 {
            for temperature in [0.0, 0.7, 3.0] {
                let (text, stop) = run(vocab, &choices, seed, temperature);
                assert!(
                    choices.contains(&text.trim_start()) || choices.contains(&text.as_str()),
                    "{vocab:?} seed {seed}: {text:?}"
                );
                assert_eq!(stop, Stop::EndOfText, "{vocab:?} seed {seed}");
            }
        }
    }
}

#[test]
fn different_seeds_reach_different_choices() {
    let seen: std::collections::HashSet<String> =
        (0..60).map(|seed| run(Vocab::Bpe, &["the", "upon", "time"], seed, 5.0).0).collect();
    assert!(seen.len() >= 2, "{seen:?}");
}
