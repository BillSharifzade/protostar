//! The generation loop: read a prompt, then sample tokens one at a time.

use crate::model::{ModelError, Session};
use crate::sampler::{Context, Sampler};
use crate::tokenizer::TokenId;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

/// One generated token, as seen by the callback.
#[derive(Debug)]
pub struct Step<'a> {
    /// 0 for the first generated token.
    pub index: usize,
    /// The chosen token.
    pub token: TokenId,
    /// The model's logits for this position, untouched.
    pub raw: &'a [f32],
    /// The logits after the sampler ran; excluded tokens are negative infinity.
    pub filtered: &'a [f32],
    /// True if the model ended the text with this token.
    pub is_end: bool,
}

/// Why generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// The model produced an end-of-generation token.
    EndOfText,
    /// The requested number of tokens was produced.
    Length,
    /// The context window is full.
    ContextFull,
    /// The callback asked to stop.
    Callback,
}

/// Timing of a run.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    /// Tokens in the prompt.
    pub prompt_tokens: usize,
    /// Time to read the prompt.
    pub prompt_time: Duration,
    /// Tokens generated, including a final end-of-text token if there was one.
    pub generated: usize,
    /// Time from the end of the prompt to the end of generation.
    pub generate_time: Duration,
    /// Time from the start to the first sampled token.
    pub first_token: Duration,
}

/// Reads `prompt` and generates up to `max_new` tokens, calling `on_step` for each.
///
/// The callback may return `ControlFlow::Break` to stop early.
pub fn generate(
    session: &mut Session<'_>,
    prompt: &[TokenId],
    max_new: usize,
    sampler: &mut dyn Sampler,
    mut on_step: impl FnMut(&Step<'_>) -> ControlFlow<()>,
) -> Result<(Stop, Stats), ModelError> {
    let start = Instant::now();
    let tokenizer = &session.tokenizer();
    let mut history = prompt.to_vec();
    let mut stats = Stats { prompt_tokens: prompt.len(), ..Stats::default() };
    let mut logits = session.forward(prompt)?.to_vec();
    stats.prompt_time = start.elapsed();
    let gen_start = Instant::now();
    let mut stop = Stop::Length;
    for index in 0..max_new {
        let mut filtered = logits.clone();
        let cx = Context { history: &history, generated: index, tokenizer };
        let token = sampler.sample(&cx, &mut filtered);
        sampler.accept(token);
        if index == 0 {
            stats.first_token = start.elapsed();
        }
        stats.generated += 1;
        let is_end = tokenizer.is_end_of_generation(token);
        let step = Step { index, token, raw: &logits, filtered: &filtered, is_end };
        if on_step(&step).is_break() {
            stop = Stop::Callback;
            break;
        }
        if is_end {
            stop = Stop::EndOfText;
            break;
        }
        history.push(token);
        if index + 1 == max_new {
            break;
        }
        if session.position() >= session.capacity() {
            stop = Stop::ContextFull;
            break;
        }
        logits.clear();
        logits.extend_from_slice(session.forward(&[token])?);
    }
    stats.generate_time = gen_start.elapsed();
    Ok((stop, stats))
}
