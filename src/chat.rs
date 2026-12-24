//! Prompt templates.

use crate::tokenizer::Tokenizer;

/// Wraps `user` (and an optional `system` message) in the ChatML template, if the vocabulary
/// has the `<|im_start|>` and `<|im_end|>` tokens that template needs.
pub fn chatml(tokenizer: &Tokenizer, system: Option<&str>, user: &str) -> Option<String> {
    tokenizer.lookup("<|im_start|>")?;
    tokenizer.lookup("<|im_end|>")?;
    let mut s = String::new();
    if let Some(sys) = system {
        s.push_str(&format!("<|im_start|>system\n{sys}<|im_end|>\n"));
    }
    s.push_str(&format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"));
    Some(s)
}
