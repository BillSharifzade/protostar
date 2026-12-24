//! A worked example of the `Sampler` trait: answer with one of a fixed set of choices.
//!
//! `Choices` wraps another sampler. Before each step it works out which tokens can continue at
//! least one of the choices and sets every other logit to negative infinity, so the inner
//! sampler can only pick a token that keeps some choice alive. When a choice is complete, only
//! the end-of-text token is allowed, which ends generation.
//!
//! ```text
//! cargo run --release --example choices -- models/SmolLM2-135M-Instruct-Q8_0.gguf \
//!     "<|im_start|>user\nIs the sun a star? Answer yes or no.<|im_end|>\n<|im_start|>assistant\n" yes no
//! ```
//!
//! Choices are matched as the token sequence the tokenizer produces for them on their own, so
//! `"yes"` and `" yes"` are different choices.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, missing_docs, unreachable_pub)]

use protostar::generate::generate;
use protostar::kernels::Choice;
use protostar::model::{Model, Runtime, Session};
use protostar::sampler::{Context, Sampler, Standard};
use protostar::tokenizer::{TokenId, Tokenizer};
use std::ops::ControlFlow;
use std::path::Path;

/// Restricts output to one of several fixed token sequences.
pub struct Choices<S> {
    inner: S,
    options: Vec<Vec<TokenId>>,
    end: Vec<TokenId>,
    taken: Vec<TokenId>,
}

impl<S: Sampler> Choices<S> {
    /// `choices` are tokenised with `tokenizer`; `inner` decides among what remains allowed.
    pub fn new(tokenizer: &Tokenizer, choices: &[&str], inner: S) -> Self {
        let options = choices.iter().map(|c| tokenizer.encode(c, false, false)).filter(|ids| !ids.is_empty()).collect();
        let end = [tokenizer.eos(), tokenizer.lookup("<|im_end|>")].into_iter().flatten().collect();
        Self { inner, options, end, taken: Vec::new() }
    }

    /// Tokens that keep at least one choice alive after what has been generated so far.
    fn allowed(&self) -> Vec<TokenId> {
        let mut out = Vec::new();
        for option in self.options.iter().filter(|o| o.starts_with(&self.taken)) {
            match option.get(self.taken.len()) {
                Some(&next) => out.push(next),
                None => out.extend(&self.end),
            }
        }
        out
    }
}

impl<S: Sampler> Sampler for Choices<S> {
    fn sample(&mut self, cx: &Context<'_>, logits: &mut [f32]) -> TokenId {
        let allowed = self.allowed();
        for (i, l) in logits.iter_mut().enumerate() {
            if !allowed.contains(&(i as TokenId)) {
                *l = f32::NEG_INFINITY;
            }
        }
        self.inner.sample(cx, logits)
    }

    fn accept(&mut self, token: TokenId) {
        self.taken.push(token);
        self.inner.accept(token);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, prompt, choices @ ..] = args.as_slice() else {
        eprintln!("usage: choices MODEL PROMPT CHOICE...");
        std::process::exit(2);
    };
    let prompt = prompt.replace("\\n", "\n");
    let model = Model::open(Path::new(path)).expect("cannot load the model");
    let rt = Runtime::new(2, Choice::Auto).expect("kernels");
    let mut session = Session::new(&model, &rt, 512).expect("session");
    let options: Vec<&str> = choices.iter().map(String::as_str).collect();
    let mut sampler = Choices::new(&model.tokenizer, &options, Standard::greedy());
    let ids = model.tokenizer.encode(&prompt, true, true);
    let mut answer = Vec::new();
    generate(&mut session, &ids, 64, &mut sampler, |step| {
        if !step.is_end {
            answer.push(step.token);
        }
        ControlFlow::Continue(())
    })
    .expect("generation");
    println!("{}", model.tokenizer.decode(&answer, false));
}
