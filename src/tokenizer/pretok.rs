//! Pre-tokenisers: the regular expressions that split text into words before byte-pair
//! merging. They are written as scanners because the patterns use look-ahead
//! (`\s+(?!\S)`) that the `regex` crate does not support.
//!
//! Each splitter reproduces the alternation of the original pattern, trying the alternatives
//! in order at every position. A character that no alternative matches becomes a piece of its
//! own, which is how the reference implementation treats the one case the patterns leave open.

use unicode_general_category::{GeneralCategory as G, get_general_category};

/// Which pattern to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pre {
    /// GPT-2:
    /// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`
    Gpt2,
    /// SmolLM: every digit on its own, then GPT-2 on the rest.
    SmolLm,
    /// Llama 3:
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    Llama3,
}

impl Pre {
    /// Maps the `tokenizer.ggml.pre` value to a splitter.
    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "gpt-2" | "gpt2" | "default" => Some(Self::Gpt2),
            "smollm" => Some(Self::SmolLm),
            "llama3" | "llama-v3" | "llama-bpe" => Some(Self::Llama3),
            _ => None,
        }
    }

    /// Whether a word that is already a vocabulary entry skips merging.
    pub(super) fn ignore_merges(self) -> bool {
        matches!(self, Self::Llama3)
    }

    /// Splits `text` into words. The pieces are consecutive and cover the whole text.
    pub(super) fn split(self, text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        match self {
            Self::Gpt2 => gpt2(text, &mut out),
            Self::SmolLm => {
                let mut start = 0;
                for (i, c) in text.char_indices() {
                    if is_number(c) {
                        gpt2(text.get(start..i).unwrap_or(""), &mut out);
                        out.push(text.get(i..i + c.len_utf8()).unwrap_or(""));
                        start = i + c.len_utf8();
                    }
                }
                gpt2(text.get(start..).unwrap_or(""), &mut out);
            }
            Self::Llama3 => llama3(text, &mut out),
        }
        out
    }
}

fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    matches!(
        get_general_category(c),
        G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter
    )
}

fn is_number(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    matches!(get_general_category(c), G::DecimalNumber | G::LetterNumber | G::OtherNumber)
}

fn is_other(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

/// A cursor over `text` that hands out slices.
struct Scan<'a> {
    text: &'a str,
    pos: usize,
}

impl<'a> Scan<'a> {
    fn rest(&self) -> &'a str {
        self.text.get(self.pos..).unwrap_or("")
    }

    /// Length in bytes of the run of characters from `from` (relative to `pos`) matching `f`,
    /// limited to `max` characters.
    fn run(&self, from: usize, max: usize, f: impl Fn(char) -> bool) -> usize {
        let mut len = 0;
        for c in self.rest().get(from..).unwrap_or("").chars().take(max) {
            if !f(c) {
                break;
            }
            len += c.len_utf8();
        }
        len
    }

    fn take(&mut self, n: usize) -> &'a str {
        let s = self.text.get(self.pos..self.pos + n).unwrap_or("");
        self.pos += n;
        s
    }
}

/// Length of a contraction at the start of `s`, matched case-insensitively if `fold`.
fn contraction(s: &str, fold: bool) -> usize {
    let b = s.as_bytes();
    if b.first() != Some(&b'\'') {
        return 0;
    }
    let lower = |i: usize| b.get(i).map(|c| if fold { c.to_ascii_lowercase() } else { *c });
    match lower(1) {
        Some(b's' | b't' | b'm' | b'd') => 2,
        Some(b'r') if lower(2) == Some(b'e') => 3,
        Some(b'v') if lower(2) == Some(b'e') => 3,
        Some(b'l') if lower(2) == Some(b'l') => 3,
        _ => 0,
    }
}

fn gpt2<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let mut s = Scan { text, pos: 0 };
    'words: while let Some(c) = s.rest().chars().next() {
        let n = contraction(s.rest(), false);
        if n > 0 {
            out.push(s.take(n));
            continue;
        }
        // ` ?` followed by a run of letters, of numbers, or of other characters.
        let sp = usize::from(c == ' ');
        for class in [is_letter as fn(char) -> bool, is_number, is_other] {
            let n = s.run(sp, usize::MAX, class);
            if n > 0 {
                out.push(s.take(sp + n));
                continue 'words;
            }
        }
        out.push(s.take(whitespace_piece(&s, c)));
    }
}

/// `\s+(?!\S)`, with a lone leftover whitespace character standing as a piece by itself.
fn whitespace_piece(s: &Scan<'_>, c: char) -> usize {
    let run_len = s.run(0, usize::MAX, char::is_whitespace);
    let last_len = s.rest().get(..run_len).and_then(|w| w.chars().next_back()).map_or(0, char::len_utf8);
    let n = if run_len == s.rest().len() || run_len == last_len { run_len } else { run_len - last_len };
    if n == 0 { c.len_utf8() } else { n }
}

fn llama3<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let mut s = Scan { text, pos: 0 };
    while let Some(c) = s.rest().chars().next() {
        let n = contraction(s.rest(), true);
        if n > 0 {
            out.push(s.take(n));
            continue;
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+
        let prefix = if c != '\r' && c != '\n' && !is_letter(c) && !is_number(c) { c.len_utf8() } else { 0 };
        let letters = s.run(prefix, usize::MAX, is_letter);
        if letters > 0 {
            out.push(s.take(prefix + letters));
            continue;
        }
        if prefix == 0 {
            let letters = s.run(0, usize::MAX, is_letter);
            if letters > 0 {
                out.push(s.take(letters));
                continue;
            }
        }
        // \p{N}{1,3}
        let digits = s.run(0, 3, is_number);
        if digits > 0 {
            out.push(s.take(digits));
            continue;
        }
        // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let sp = usize::from(c == ' ');
        let others = s.run(sp, usize::MAX, is_other);
        if others > 0 {
            let nl = s.run(sp + others, usize::MAX, |c| c == '\r' || c == '\n');
            out.push(s.take(sp + others + nl));
            continue;
        }
        // Whitespace: `\s*[\r\n]+`, then `\s+(?!\S)`, then `\s+`.
        let run_len = s.run(0, usize::MAX, char::is_whitespace);
        let run = s.rest().get(..run_len).unwrap_or("");
        if let Some((i, nl)) = run.char_indices().rev().find(|&(_, c)| c == '\r' || c == '\n') {
            out.push(s.take(i + nl.len_utf8()));
            continue;
        }
        out.push(s.take(whitespace_piece(&s, c)));
    }
}
