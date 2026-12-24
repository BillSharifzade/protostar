//! The model's own tokenizer, rebuilt from the GGUF metadata.
//!
//! Two families are implemented, matching what `tokenizer.ggml.model` can say:
//!
//! * `llama`: SentencePiece-style. Spaces become `▁`, the pair of symbols whose merged text has
//!   the best score is merged first, and unknown text falls back to `<0xXX>` byte tokens.
//! * `gpt2`: byte-level BPE. Text is split by a pre-tokeniser, each word is mapped to printable
//!   characters byte by byte, and the lowest-ranked merge is applied first.
//!
//! The algorithms follow `llama.cpp`'s `llama-vocab.cpp` so that token ids agree with it.

mod pretok;

use crate::gguf::{Array, Gguf};
use pretok::Pre;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;

/// Most tokens accepted.
pub const MAX_VOCAB: usize = 1 << 22;
const SPACE: char = '\u{2581}';

/// A token id.
pub type TokenId = u32;

/// Why a tokenizer could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerError(pub String);

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tokenizer: {}", self.0)
    }
}

impl std::error::Error for TokenizerError {}

fn err<T>(msg: impl Into<String>) -> Result<T, TokenizerError> {
    Err(TokenizerError(msg.into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Spm,
    Bpe(Pre),
}

/// The role of a token, from `tokenizer.ggml.token_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    /// An ordinary piece of text.
    Normal,
    /// The unknown token.
    Unknown,
    /// A control token such as `<s>`.
    Control,
    /// A token added by the model author, such as `<|im_start|>`.
    UserDefined,
    /// Unused.
    Unused,
    /// A `<0xXX>` byte.
    Byte,
}

impl TokenType {
    fn from_i32(v: i32) -> Self {
        match v {
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Normal,
        }
    }

    fn is_special(self) -> bool {
        matches!(self, Self::Control | Self::UserDefined | Self::Unknown)
    }
}

/// A tokenizer.
#[derive(Debug)]
pub struct Tokenizer {
    kind: Kind,
    tokens: Vec<String>,
    types: Vec<TokenType>,
    scores: Vec<f32>,
    index: HashMap<String, TokenId>,
    /// `"left right"` to rank, for BPE.
    ranks: HashMap<String, u32>,
    byte_tokens: Vec<Option<TokenId>>,
    /// Special tokens, longest text first.
    specials: Vec<TokenId>,
    bos: Option<TokenId>,
    eos: Option<TokenId>,
    eot: Option<TokenId>,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,
    /// GPT-2 byte to printable character, and back.
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

/// GPT-2's mapping from bytes to printable characters, and its inverse.
fn byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut fwd = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..=255u8 {
        let keep = matches!(b, 33..=126 | 161..=172 | 174..=255);
        fwd[usize::from(b)] = if keep {
            char::from(b)
        } else {
            let c = char::from_u32(next).unwrap_or('\u{fffd}');
            next += 1;
            c
        };
    }
    let inv = fwd.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
    (fwd, inv)
}

fn str_array<'a>(g: &'a Gguf, key: &str) -> Result<Option<&'a [String]>, TokenizerError> {
    match g.get(key) {
        None => Ok(None),
        Some(v) => match v.as_array() {
            Some(Array::Str(s)) => Ok(Some(s)),
            _ => err(format!("{key} must be an array of strings")),
        },
    }
}

impl Tokenizer {
    /// Builds the tokenizer described by `g`'s metadata.
    pub fn from_gguf(g: &Gguf) -> Result<Self, TokenizerError> {
        let model = g.get("tokenizer.ggml.model").and_then(|v| v.as_str()).unwrap_or("llama");
        let tokens = str_array(g, "tokenizer.ggml.tokens")?
            .ok_or_else(|| TokenizerError("the file has no tokenizer.ggml.tokens".into()))?;
        if tokens.is_empty() || tokens.len() > MAX_VOCAB {
            return err(format!("vocabulary of {} tokens is outside 1..={MAX_VOCAB}", tokens.len()));
        }
        let n = tokens.len();
        let kind = match model {
            "llama" => Kind::Spm,
            "gpt2" => {
                let name = g.get("tokenizer.ggml.pre").and_then(|v| v.as_str()).unwrap_or("default");
                match Pre::from_name(name) {
                    Some(p) => Kind::Bpe(p),
                    None => {
                        return err(format!("pre-tokenizer {name:?} is not implemented (have gpt-2, smollm, llama3)"));
                    }
                }
            }
            other => return err(format!("tokenizer model {other:?} is not implemented (have llama, gpt2)")),
        };
        let types: Vec<TokenType> = match g.get("tokenizer.ggml.token_type").and_then(|v| v.as_array()) {
            Some(Array::I32(t)) if t.len() == n => t.iter().map(|&v| TokenType::from_i32(v)).collect(),
            None => vec![TokenType::Normal; n],
            _ => return err("tokenizer.ggml.token_type does not match the token list"),
        };
        let scores: Vec<f32> = match g.get("tokenizer.ggml.scores").and_then(|v| v.as_array()) {
            Some(Array::F32(s)) if s.len() == n => s.clone(),
            None => vec![0.0; n],
            _ => return err("tokenizer.ggml.scores does not match the token list"),
        };
        let mut index = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            // The first token with a given text wins.
            index.entry(t.clone()).or_insert(i as TokenId);
        }
        let mut ranks = HashMap::new();
        if let Some(merges) = str_array(g, "tokenizer.ggml.merges")? {
            if merges.len() > MAX_VOCAB * 4 {
                return err("too many merges");
            }
            ranks.reserve(merges.len());
            for (rank, m) in merges.iter().enumerate() {
                ranks.entry(m.clone()).or_insert(rank as u32);
            }
        } else if matches!(kind, Kind::Bpe(_)) {
            return err("a gpt2 tokenizer needs tokenizer.ggml.merges");
        }
        let id = |key: &str| -> Result<Option<TokenId>, TokenizerError> {
            match g.get(key).map(|v| v.as_u64()) {
                None => Ok(None),
                Some(Some(v)) if (v as usize) < n => Ok(Some(v as TokenId)),
                _ => err(format!("{key} is not a valid token id")),
            }
        };
        let flag = |key: &str| g.get(key).and_then(|v| v.as_bool());
        let add_bos = flag("tokenizer.ggml.add_bos_token").unwrap_or(match kind {
            Kind::Spm => true,
            Kind::Bpe(p) => p == Pre::Llama3,
        });
        let add_eos = flag("tokenizer.ggml.add_eos_token").unwrap_or(false);
        let add_space_prefix = flag("tokenizer.ggml.add_space_prefix").unwrap_or(kind == Kind::Spm);
        let mut byte_tokens = vec![None; 256];
        if kind == Kind::Spm {
            for (b, slot) in byte_tokens.iter_mut().enumerate() {
                *slot = index.get(&format!("<0x{b:02X}>")).copied();
            }
        }
        let mut specials: Vec<TokenId> = (0..n as TokenId)
            .filter(|&i| {
                types.get(i as usize).is_some_and(|t| t.is_special())
                    && tokens.get(i as usize).is_some_and(|t| !t.is_empty())
            })
            .collect();
        specials.sort_by_key(|&i| Reverse(tokens.get(i as usize).map_or(0, |t| t.len())));
        let (byte_to_char, char_to_byte) = byte_maps();
        Ok(Self {
            kind,
            tokens: tokens.to_vec(),
            types,
            scores,
            index,
            ranks,
            byte_tokens,
            specials,
            bos: id("tokenizer.ggml.bos_token_id")?,
            eos: id("tokenizer.ggml.eos_token_id")?,
            eot: id("tokenizer.ggml.eot_token_id")?,
            add_bos,
            add_eos,
            add_space_prefix,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// True if the vocabulary is empty (never the case for a loaded model).
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The beginning-of-sequence token.
    pub fn bos(&self) -> Option<TokenId> {
        self.bos
    }

    /// The end-of-sequence token.
    pub fn eos(&self) -> Option<TokenId> {
        self.eos
    }

    /// The raw text of a token as stored in the file.
    pub fn text(&self, id: TokenId) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// The role of a token.
    pub fn token_type(&self, id: TokenId) -> Option<TokenType> {
        self.types.get(id as usize).copied()
    }

    /// Looks up a token by its stored text.
    pub fn lookup(&self, text: &str) -> Option<TokenId> {
        self.index.get(text).copied()
    }

    /// True if generation should stop on this token.
    pub fn is_end_of_generation(&self, id: TokenId) -> bool {
        Some(id) == self.eos
            || Some(id) == self.eot
            || self.text(id).is_some_and(|t| {
                matches!(
                    t,
                    "<|eot_id|>"
                        | "<|im_end|>"
                        | "<|end|>"
                        | "<end_of_turn>"
                        | "<|endoftext|>"
                        | "<EOT>"
                        | "<|eom_id|>"
                )
            })
    }

    /// The bytes a token stands for. Control tokens produce nothing unless `special` is set.
    pub fn piece(&self, id: TokenId, special: bool) -> Vec<u8> {
        let (Some(text), Some(ty)) = (self.text(id), self.token_type(id)) else { return Vec::new() };
        match ty {
            TokenType::Byte => parse_byte_token(text).map(|b| vec![b]).unwrap_or_default(),
            TokenType::Control | TokenType::Unknown | TokenType::Unused => {
                if special {
                    text.as_bytes().to_vec()
                } else {
                    Vec::new()
                }
            }
            TokenType::UserDefined => text.as_bytes().to_vec(),
            TokenType::Normal => match self.kind {
                Kind::Spm => text.replace(SPACE, " ").into_bytes(),
                Kind::Bpe(_) => {
                    let mut out = Vec::with_capacity(text.len());
                    for c in text.chars() {
                        match self.char_to_byte.get(&c) {
                            Some(&b) => out.push(b),
                            None => {
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    }
                    out
                }
            },
        }
    }

    /// Decodes a whole sequence. Invalid UTF-8 becomes U+FFFD. For SentencePiece vocabularies
    /// the space that encoding adds in front of the text is removed again.
    pub fn decode(&self, ids: &[TokenId], special: bool) -> String {
        let mut bytes = Vec::new();
        let mut strip = self.kind == Kind::Spm && self.add_space_prefix;
        for &id in ids {
            let mut piece = self.piece(id, special);
            if strip && !piece.is_empty() && self.token_type(id) == Some(TokenType::Normal) {
                strip = false;
                if piece.first() == Some(&b' ') {
                    piece.remove(0);
                }
            }
            bytes.extend(piece);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Converts text to token ids.
    ///
    /// `add_special` adds the beginning (and end) marker the model asks for. `parse_special`
    /// recognises the text of control tokens such as `<|im_start|>` and emits them as tokens;
    /// without it they are tokenised as ordinary text.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<TokenId> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            out.extend(self.bos);
        }
        for frag in self.partition(text, parse_special) {
            match frag {
                Fragment::Token(t) => out.push(t),
                Fragment::Text(t) => match self.kind {
                    Kind::Spm => self.encode_spm(t, &mut out),
                    Kind::Bpe(pre) => self.encode_bpe(t, pre, &mut out),
                },
            }
        }
        if add_special && self.add_eos {
            out.extend(self.eos);
        }
        out
    }

    /// Splits `text` around special tokens, longest first. Without `parse_special`, control and
    /// unknown tokens are left alone but user-defined ones are still recognised.
    fn partition<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Fragment<'a>> {
        let mut frags = if text.is_empty() { Vec::new() } else { vec![Fragment::Text(text)] };
        for &id in &self.specials {
            let (Some(needle), Some(ty)) = (self.text(id), self.token_type(id)) else { continue };
            if !parse_special && ty != TokenType::UserDefined {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len());
            for f in frags {
                match f {
                    Fragment::Token(_) => next.push(f),
                    Fragment::Text(mut t) => {
                        while let Some(at) = t.find(needle) {
                            if at > 0 {
                                next.push(Fragment::Text(t.get(..at).unwrap_or("")));
                            }
                            next.push(Fragment::Token(id));
                            t = t.get(at + needle.len()..).unwrap_or("");
                        }
                        if !t.is_empty() {
                            next.push(Fragment::Text(t));
                        }
                    }
                }
            }
            frags = next;
        }
        frags
    }

    fn encode_spm(&self, text: &str, out: &mut Vec<TokenId>) {
        let mut s = String::with_capacity(text.len() + 4);
        if self.add_space_prefix {
            s.push(SPACE);
        }
        s.extend(text.chars().map(|c| if c == ' ' { SPACE } else { c }));
        let mut syms = chain(&s);
        let mut queue = BinaryHeap::new();
        let push = |syms: &[Sym], queue: &mut BinaryHeap<SpmBigram>, l: Option<usize>, r: Option<usize>| {
            let (Some(l), Some(r)) = (l, r) else { return };
            let (Some(a), Some(b)) = (syms.get(l), syms.get(r)) else { return };
            let Some(joined) = s.get(a.start..a.start + a.len + b.len) else { return };
            let Some(&id) = self.index.get(joined) else { return };
            let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
            queue.push(SpmBigram { score, left: l, right: r, size: joined.len() });
        };
        for i in 1..syms.len() {
            push(&syms, &mut queue, Some(i - 1), Some(i));
        }
        while let Some(b) = queue.pop() {
            let Some(left) = merge(&mut syms, b.left, b.right, b.size) else { continue };
            push(&syms, &mut queue, left.prev, Some(b.left));
            push(&syms, &mut queue, Some(b.left), left.next);
        }
        for sym in syms.iter().filter(|s| s.len > 0) {
            let Some(text) = s.get(sym.start..sym.start + sym.len) else { continue };
            match self.index.get(text) {
                Some(&id) => out.push(id),
                // Text that is no token is emitted byte by byte.
                None => {
                    out.extend(text.bytes().filter_map(|b| self.byte_tokens.get(usize::from(b)).copied().flatten()))
                }
            }
        }
    }

    fn encode_bpe(&self, text: &str, pre: Pre, out: &mut Vec<TokenId>) {
        let mut key = String::new();
        for word in pre.split(text) {
            let mapped: String = word.bytes().map(|b| self.byte_to_char[usize::from(b)]).collect();
            if pre.ignore_merges() {
                if let Some(&id) = self.index.get(&mapped) {
                    out.push(id);
                    continue;
                }
            }
            let mut syms = chain(&mapped);
            // Lowest rank first, leftmost among equals.
            let mut queue: BinaryHeap<Reverse<(u32, usize, usize, usize)>> = BinaryHeap::new();
            let mut rank_of = |syms: &[Sym], l: usize, r: usize| -> Option<Reverse<(u32, usize, usize, usize)>> {
                let (a, b) = (syms.get(l)?, syms.get(r)?);
                key.clear();
                key.push_str(mapped.get(a.start..a.start + a.len)?);
                key.push(' ');
                key.push_str(mapped.get(b.start..b.start + b.len)?);
                self.ranks.get(key.as_str()).map(|&rk| Reverse((rk, l, r, a.len + b.len)))
            };
            for i in 1..syms.len() {
                queue.extend(rank_of(&syms, i - 1, i));
            }
            while let Some(Reverse((_, l, r, size))) = queue.pop() {
                let Some(left) = merge(&mut syms, l, r, size) else { continue };
                if let Some(p) = left.prev {
                    queue.extend(rank_of(&syms, p, l));
                }
                if let Some(n) = left.next {
                    queue.extend(rank_of(&syms, l, n));
                }
            }
            for sym in syms.iter().filter(|s| s.len > 0) {
                let Some(piece) = mapped.get(sym.start..sym.start + sym.len) else { continue };
                match self.index.get(piece) {
                    Some(&id) => out.push(id),
                    // Not a token: look up each ASCII byte of the piece as a token of its own.
                    None => out.extend(piece.bytes().filter(u8::is_ascii).filter_map(|b| {
                        let mut buf = [0u8; 4];
                        self.index.get(&*char::from(b).encode_utf8(&mut buf)).copied()
                    })),
                }
            }
        }
    }
}

/// A run of text during merging: a byte range of the word, linked to its neighbours.
#[derive(Clone, Copy)]
struct Sym {
    start: usize,
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// One symbol per character of `s`.
fn chain(s: &str) -> Vec<Sym> {
    let mut syms: Vec<Sym> = Vec::with_capacity(s.len());
    for (i, c) in s.char_indices() {
        let k = syms.len();
        syms.push(Sym { start: i, len: c.len_utf8(), prev: k.checked_sub(1), next: Some(k + 1) });
    }
    if let Some(last) = syms.last_mut() {
        last.next = None;
    }
    syms
}

/// Merges `right` into `left` if both are still alive and together are `size` bytes (otherwise
/// the queue entry is stale). Returns the merged symbol.
fn merge(syms: &mut [Sym], left: usize, right: usize, size: usize) -> Option<Sym> {
    let (&a, &b) = (syms.get(left)?, syms.get(right)?);
    if a.len == 0 || b.len == 0 || a.len + b.len != size {
        return None;
    }
    let l = syms.get_mut(left)?;
    l.len += b.len;
    l.next = b.next;
    let merged = *l;
    syms.get_mut(right)?.len = 0;
    if let Some(n) = b.next.and_then(|n| syms.get_mut(n)) {
        n.prev = Some(left);
    }
    Some(merged)
}

struct SpmBigram {
    score: f32,
    left: usize,
    right: usize,
    size: usize,
}

impl PartialEq for SpmBigram {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for SpmBigram {}
impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for SpmBigram {
    /// Highest score first; among equals, the leftmost.
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.score.total_cmp(&o.score).then(o.left.cmp(&self.left))
    }
}

enum Fragment<'a> {
    Text(&'a str),
    Token(TokenId),
}

fn parse_byte_token(text: &str) -> Option<u8> {
    let hex = text.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Turns a stream of byte chunks into text without ever splitting a character.
///
/// Tokens can end in the middle of a UTF-8 sequence (a byte-fallback token, or a BPE piece of
/// an emoji), so printing each token's bytes on its own would produce garbage. This holds the
/// incomplete tail back until the next chunk completes it.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// An empty stream.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds bytes and returns the text that is now complete.
    ///
    /// Invalid sequences become U+FFFD, exactly as `String::from_utf8_lossy` would.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut rest = self.pending.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    out.push_str(s);
                    rest = &[];
                    break;
                }
                Err(e) => {
                    let (good, bad) = rest.split_at(e.valid_up_to());
                    out.push_str(std::str::from_utf8(good).unwrap_or(""));
                    match e.error_len() {
                        // The sequence is merely unfinished: keep it for the next chunk.
                        None => {
                            rest = bad;
                            break;
                        }
                        Some(n) => {
                            out.push('\u{fffd}');
                            rest = bad.get(n..).unwrap_or(&[]);
                        }
                    }
                }
            }
        }
        let start = self.pending.len() - rest.len();
        self.pending.drain(..start);
        out
    }

    /// Ends the stream; an unfinished sequence becomes U+FFFD.
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn utf8_stream_matches_lossy_decoding(
            bytes in proptest::collection::vec(any::<u8>(), 0..200),
            cuts in proptest::collection::vec(any::<usize>(), 0..8),
        ) {
            let mut points: Vec<usize> = cuts.iter().map(|c| c % (bytes.len() + 1)).collect();
            points.push(0);
            points.push(bytes.len());
            points.sort_unstable();
            let mut s = Utf8Stream::new();
            let mut got = String::new();
            for w in points.windows(2) {
                got.push_str(&s.push(&bytes[w[0]..w[1]]));
            }
            got.push_str(&s.finish());
            prop_assert_eq!(got, String::from_utf8_lossy(&bytes).into_owned());
        }

        #[test]
        fn splitters_cover_the_text_exactly(text in "\\PC{0,80}|[ \\t\\n\\r'a-z0-9.,!]{0,80}") {
            for pre in [Pre::Gpt2, Pre::SmolLm, Pre::Llama3] {
                let pieces = pre.split(&text);
                prop_assert_eq!(pieces.concat(), text.clone());
                prop_assert!(pieces.iter().all(|p| !p.is_empty()));
            }
        }
    }

    #[test]
    fn gpt2_pieces() {
        fn p(t: &str) -> Vec<&str> {
            Pre::Gpt2.split(t)
        }
        assert_eq!(p("Hello, world!"), ["Hello", ",", " world", "!"]);
        assert_eq!(p("it's  a   test"), ["it", "'s", " ", " a", "  ", " test"]);
        assert_eq!(p("a\n\nb"), ["a", "\n", "\n", "b"]);
        assert_eq!(p("x  "), ["x", "  "]);
        assert_eq!(p("2024 год"), ["2024", " год"]);
    }

    #[test]
    fn smollm_splits_digits_singly() {
        assert_eq!(Pre::SmolLm.split("a 123b"), ["a", " ", "1", "2", "3", "b"]);
    }

    #[test]
    fn llama3_pieces() {
        fn p(t: &str) -> Vec<&str> {
            Pre::Llama3.split(t)
        }
        assert_eq!(p("Hello, world!"), ["Hello", ",", " world", "!"]);
        assert_eq!(p("12345"), ["123", "45"]);
        assert_eq!(p("I'LL go"), ["I", "'LL", " go"]);
        assert_eq!(p("a \n\n b"), ["a", " \n\n", " b"]);
        assert_eq!(p("end!\n"), ["end", "!\n"]);
    }
}
