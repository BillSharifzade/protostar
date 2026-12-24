//! `protostar look`: showing the model choose.
//!
//! For every generated token this records the probability the model gave it and the
//! alternatives it weighed, then draws them as a ledger in the terminal or as an SVG. The
//! probabilities are the model's own (softmax of the raw logits at temperature 1); the sampler
//! only decides which of them is taken, and which were cut before the draw.

use crate::generate::Step;
use crate::sampler::{softmax, top_n};
use crate::tokenizer::{TokenId, Tokenizer};
use std::fmt::Write as _;

/// The accent colour of the house style.
pub const ACCENT: (u8, u8, u8) = (0xff, 0xb3, 0x47);

/// One candidate the model considered.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Token id.
    pub token: TokenId,
    /// How the token is shown.
    pub text: String,
    /// The model's probability for it.
    pub p: f32,
    /// True if the sampler ruled it out.
    pub cut: bool,
}

/// One generated token and what it was chosen from.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// Position among the generated tokens, from 0.
    pub index: usize,
    /// The chosen token.
    pub chosen: Candidate,
    /// The most likely tokens, most likely first. The chosen one is among them if it ranks.
    pub top: Vec<Candidate>,
    /// Entropy of the model's distribution, in bits.
    pub entropy: f32,
    /// True if this token ended the text.
    pub is_end: bool,
}

/// How a token is written in the ledger: spaces and line breaks made visible.
pub fn show(tokenizer: &Tokenizer, id: TokenId) -> String {
    let bytes = tokenizer.piece(id, true);
    match String::from_utf8(bytes) {
        Ok(s) if !s.is_empty() => s
            .chars()
            .map(|c| match c {
                ' ' => '\u{b7}',
                '\n' => '\u{21b5}',
                '\t' => '\u{21e5}',
                c if c.is_control() => '\u{fffd}',
                c => c,
            })
            .collect(),
        // A piece that is not text on its own, such as half of an emoji.
        _ => tokenizer.text(id).map(|t| format!("<{t}>")).unwrap_or_default(),
    }
}

/// Builds the row for a step, keeping the `n` most likely alternatives.
pub fn record(step: &Step<'_>, tokenizer: &Tokenizer, n: usize) -> Row {
    let probs = softmax(step.raw);
    let entropy = -probs.iter().filter(|&&p| p > 0.0).map(|&p| p * p.log2()).sum::<f32>();
    let cut = |t: TokenId| step.filtered.get(t as usize).is_some_and(|l| *l == f32::NEG_INFINITY) && t != step.token;
    let cand = |t: TokenId| Candidate {
        token: t,
        text: show(tokenizer, t),
        p: probs.get(t as usize).copied().unwrap_or(0.0),
        cut: cut(t),
    };
    let top = top_n(step.raw, n).into_iter().map(|(t, _)| cand(t)).collect();
    Row { index: step.index, chosen: cand(step.token), top, entropy, is_end: step.is_end }
}

/// A bar `cells` wide, filled to `frac`, in eighths of a cell.
pub fn bar(frac: f32, cells: usize) -> String {
    const PARTS: [char; 8] =
        ['\u{258f}', '\u{258e}', '\u{258d}', '\u{258c}', '\u{258b}', '\u{258a}', '\u{2589}', '\u{2588}'];
    let eighths = (frac.clamp(0.0, 1.0) * cells as f32 * 8.0).round() as usize;
    let (full, rest) = (eighths / 8, eighths % 8);
    let mut s = "\u{2588}".repeat(full);
    if rest > 0 {
        s.push(PARTS[rest - 1]);
    }
    s
}

fn pct(p: f32) -> String {
    if p >= 0.995 {
        "100%".into()
    } else if p >= 0.0095 {
        format!("{:.0}%", p * 100.0)
    } else if p >= 0.00095 {
        format!("{:.1}%", p * 100.0)
    } else {
        "<0.1%".into()
    }
}

/// Pads or cuts `s` to `width` characters.
fn fit(s: &str, width: usize) -> String {
    let n = s.chars().count();
    if n > width {
        let mut t: String = s.chars().take(width.saturating_sub(1)).collect();
        t.push('\u{2026}');
        t
    } else {
        format!("{s}{}", " ".repeat(width - n))
    }
}

/// Terminal styling; empty strings when colour is off.
#[derive(Debug, Clone, Copy)]
pub struct Style {
    on: bool,
}

impl Style {
    /// Colour on or off.
    pub fn new(on: bool) -> Self {
        Self { on }
    }
    fn accent(&self) -> String {
        if self.on { format!("\x1b[38;2;{};{};{}m", ACCENT.0, ACCENT.1, ACCENT.2) } else { String::new() }
    }
    fn dim(&self) -> &'static str {
        if self.on { "\x1b[38;5;242m" } else { "" }
    }
    fn faint(&self) -> &'static str {
        if self.on { "\x1b[38;5;238m" } else { "" }
    }
    fn bold(&self) -> &'static str {
        if self.on { "\x1b[1m" } else { "" }
    }
    fn reset(&self) -> &'static str {
        if self.on { "\x1b[0m" } else { "" }
    }
}

/// One line of the terminal ledger.
pub fn terminal_row(r: &Row, style: Style) -> String {
    let mut s = String::new();
    let (acc, dim, faint, bold, rst) = (style.accent(), style.dim(), style.faint(), style.bold(), style.reset());
    let _ = write!(
        s,
        "{dim}{:>4}{rst}  {acc}{bold}{}{rst} {dim}{:>5}{rst} {acc}{}{rst}",
        r.index + 1,
        fit(&r.chosen.text, 14),
        pct(r.chosen.p),
        fit(&bar(r.chosen.p, 16), 16),
    );
    s.push_str("  ");
    for c in r.top.iter().filter(|c| c.token != r.chosen.token).take(4) {
        if c.cut {
            let _ = write!(s, "{faint}\u{d7}{} {}{rst}  ", c.text, pct(c.p));
        } else {
            let _ = write!(s, "{dim}{} {}{rst}  ", c.text, pct(c.p));
        }
    }
    if r.is_end {
        let _ = write!(s, "{dim}[end]{rst}");
    }
    s.trim_end().to_owned()
}

/// Column header for the terminal ledger.
pub fn terminal_header(style: Style) -> String {
    let (dim, rst) = (style.dim(), style.reset());
    format!(
        "{dim}{:>4}  {} {:>5} {}  {}{rst}",
        "step",
        fit("chosen", 14),
        "p",
        fit("", 16),
        "also considered (\u{d7} = cut by the sampler, \u{b7} = leading space)"
    )
}

/// Weight of a token's probability in the colouring of the final text: 0 is certain, 1 is a long shot.
fn doubt(p: f32) -> f32 {
    (1.0 - p).clamp(0.0, 1.0).powf(0.7)
}

/// The generated text with each token tinted by how unsure the model was of it.
pub fn terminal_text(pieces: &[(String, f32)], style: Style) -> String {
    let mut s = String::new();
    for (text, p) in pieces {
        if style.on {
            let d = doubt(*p);
            let mix = |a: u8, b: u8| (f32::from(a) + (f32::from(b) - f32::from(a)) * d) as u8;
            let _ =
                write!(s, "\x1b[38;2;{};{};{}m{text}", mix(0xcf, ACCENT.0), mix(0xcf, ACCENT.1), mix(0xcf, ACCENT.2));
        } else {
            s.push_str(text);
        }
    }
    s.push_str(style.reset());
    s
}

/// What the SVG says about the run.
#[derive(Debug, Clone)]
pub struct Meta {
    /// Model file name or name from the metadata.
    pub model: String,
    /// Weight format, such as `Q4_0`.
    pub dtype: String,
    /// The prompt.
    pub prompt: String,
    /// Sampler settings, already formatted.
    pub sampler: String,
    /// Kernels and thread count.
    pub engine: String,
}

fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => o.push('\u{fffd}'),
            c => o.push(c),
        }
    }
    o
}

/// Draws the run as an SVG document.
///
/// `pieces` is the generated text token by token with the probability of each, used for the
/// tinted text at the bottom.
pub fn svg(rows: &[Row], pieces: &[(String, f32)], meta: &Meta) -> String {
    const CW: f32 = 8.4; // advance of one monospace cell at 14px
    const LH: f32 = 26.0;
    const W: f32 = 1040.0;
    let (bg, ink, dim, rule) = ("#0e0e0e", "#e6e4df", "#7a7872", "#2a2a28");
    let acc = format!("#{:02x}{:02x}{:02x}", ACCENT.0, ACCENT.1, ACCENT.2);
    let head_h = 196.0;
    let body_h = rows.len() as f32 * LH;
    let text_lines = wrap(pieces, 112);
    let foot_h = 80.0 + text_lines.len() as f32 * 22.0;
    let h = head_h + body_h + foot_h;
    let mut o = String::new();
    let _ = writeln!(
        o,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {W} {h}\" width=\"{W}\" height=\"{h}\" role=\"img\" aria-label=\"Token-by-token choices of a language model\">"
    );
    let _ = writeln!(o, "<title>protostar look: {} tokens generated by {}</title>", rows.len(), esc(&meta.model));
    let _ = writeln!(
        o,
        "<style>text{{font-family:'JetBrains Mono','SF Mono',ui-monospace,Menlo,Consolas,'DejaVu Sans Mono',monospace;font-size:14px;fill:{ink}}}\
         .d{{fill:{dim}}}.a{{fill:{acc}}}.t{{font-size:12px;letter-spacing:.14em}}.s{{text-decoration:line-through}}</style>"
    );
    let _ = writeln!(o, "<rect width=\"{W}\" height=\"{h}\" fill=\"{bg}\"/>");
    let _ = writeln!(o, "<text x=\"40\" y=\"54\" class=\"a\" style=\"font-size:22px\">protostar look</text>");
    let _ = writeln!(
        o,
        "<text x=\"40\" y=\"82\" class=\"d\">{} \u{b7} {} \u{b7} {}</text>",
        esc(&meta.model),
        esc(&meta.dtype),
        esc(&meta.engine)
    );
    let _ = writeln!(o, "<text x=\"40\" y=\"104\" class=\"d\">{}</text>", esc(&meta.sampler));
    let _ = writeln!(
        o,
        "<text x=\"{}\" y=\"104\" class=\"d\" text-anchor=\"end\">\u{b7} marks a leading space</text>",
        W - 40.0
    );
    let prompt: String = meta.prompt.chars().take(100).collect();
    let _ = writeln!(
        o,
        "<text x=\"40\" y=\"128\">prompt <tspan class=\"a\">{}</tspan></text>",
        esc(&prompt.replace('\n', " "))
    );
    let y0 = head_h;
    let _ = writeln!(
        o,
        "<line x1=\"40\" x2=\"{}\" y1=\"{}\" y2=\"{}\" stroke=\"{rule}\"/>",
        W - 40.0,
        y0 - 14.0,
        y0 - 14.0
    );
    let _ = writeln!(
        o,
        "<text class=\"d t\" x=\"40\" y=\"{y}\">STEP</text><text class=\"d t\" x=\"96\" y=\"{y}\">CHOSEN</text><text class=\"d t\" x=\"232\" y=\"{y}\">P</text>\
         <text class=\"d t\" x=\"520\" y=\"{y}\">ALSO CONSIDERED  (struck through = cut by the sampler)</text>",
        y = y0 - 24.0
    );
    for (i, r) in rows.iter().enumerate() {
        let y = y0 + 6.0 + i as f32 * LH;
        if i % 2 == 1 {
            let _ = writeln!(
                o,
                "<rect x=\"28\" y=\"{}\" width=\"{}\" height=\"{LH}\" fill=\"#131312\"/>",
                y - 17.0,
                W - 56.0
            );
        }
        let _ = writeln!(o, "<text class=\"d\" x=\"40\" y=\"{y}\">{:>3}</text>", r.index + 1);
        let _ = writeln!(
            o,
            "<text class=\"a\" x=\"96\" y=\"{y}\" xml:space=\"preserve\">{}</text>",
            esc(&cut_chars(&r.chosen.text, 14))
        );
        let _ = writeln!(o, "<text x=\"262\" y=\"{y}\" text-anchor=\"end\">{}</text>", pct(r.chosen.p));
        let bw = 150.0 * r.chosen.p.clamp(0.0, 1.0);
        let _ = writeln!(o, "<rect x=\"282\" y=\"{}\" width=\"{bw:.1}\" height=\"10\" fill=\"{acc}\"/>", y - 10.0);
        let _ = writeln!(o, "<rect x=\"282\" y=\"{}\" width=\"150\" height=\"1\" fill=\"{rule}\"/>", y + 1.0);
        let mut x = 520.0;
        for c in r.top.iter().filter(|c| c.token != r.chosen.token).take(4) {
            let label = format!("{} {}", cut_chars(&c.text, 9), pct(c.p));
            let class = if c.cut { "d s" } else { "d" };
            let _ = writeln!(
                o,
                "<text class=\"{class}\" x=\"{x}\" y=\"{y}\" xml:space=\"preserve\">{}</text>",
                esc(&label)
            );
            x += (label.chars().count() as f32 + 2.0) * CW;
        }
        if r.is_end {
            let _ = writeln!(o, "<text class=\"d\" x=\"{}\" y=\"{y}\" text-anchor=\"end\">[end]</text>", W - 40.0);
        }
    }
    let fy = y0 + body_h + 28.0;
    let _ = writeln!(
        o,
        "<line x1=\"40\" x2=\"{}\" y1=\"{}\" y2=\"{}\" stroke=\"{rule}\"/>",
        W - 40.0,
        fy - 18.0,
        fy - 18.0
    );
    let _ = writeln!(
        o,
        "<text class=\"d t\" x=\"40\" y=\"{}\">GENERATED TEXT, TINTED BY HOW UNSURE THE MODEL WAS</text>",
        fy + 6.0
    );
    for (i, line) in text_lines.iter().enumerate() {
        let y = fy + 36.0 + i as f32 * 22.0;
        let _ = write!(o, "<text x=\"40\" y=\"{y}\" xml:space=\"preserve\">");
        for (t, p) in line {
            let d = doubt(*p);
            let mix = |a: u8, b: u8| (f32::from(a) + (f32::from(b) - f32::from(a)) * d) as u8;
            let _ = write!(
                o,
                "<tspan fill=\"#{:02x}{:02x}{:02x}\">{}</tspan>",
                mix(0xc8, ACCENT.0),
                mix(0xc6, ACCENT.1),
                mix(0xc0, ACCENT.2),
                esc(t)
            );
        }
        let _ = writeln!(o, "</text>");
    }
    o.push_str("</svg>\n");
    o
}

fn cut_chars(s: &str, n: usize) -> String {
    if s.chars().count() > n { s.chars().take(n - 1).chain(['\u{2026}']).collect() } else { s.to_owned() }
}

/// Breaks the pieces into lines of at most `width` characters, at newlines or when full.
fn wrap(pieces: &[(String, f32)], width: usize) -> Vec<Vec<(String, f32)>> {
    let mut lines: Vec<Vec<(String, f32)>> = vec![Vec::new()];
    let mut len = 0;
    for (t, p) in pieces {
        for (k, part) in t.split('\n').enumerate() {
            if k > 0 {
                lines.push(Vec::new());
                len = 0;
            }
            let n = part.chars().count();
            if len + n > width && len > 0 {
                lines.push(Vec::new());
                len = 0;
            }
            if let Some(l) = lines.last_mut() {
                // A line does not start with the space that separated it from the last one.
                let part = if l.is_empty() { part.trim_start_matches(' ') } else { part };
                l.push((part.to_owned(), *p));
            }
            len += n;
        }
    }
    lines.truncate(12);
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(i: usize, p: f32) -> Row {
        let c = |t: u32, text: &str, p: f32, cut: bool| Candidate { token: t, text: text.into(), p, cut };
        Row {
            index: i,
            chosen: c(1, "\u{b7}Once", p, false),
            top: vec![c(1, "\u{b7}Once", p, false), c(2, "\u{b7}The", 0.2, false), c(3, "<b>&", 0.01, true)],
            entropy: 1.0,
            is_end: false,
        }
    }

    #[test]
    fn bars_grow_in_eighths() {
        assert_eq!(bar(0.0, 4), "");
        assert_eq!(bar(1.0, 4), "\u{2588}\u{2588}\u{2588}\u{2588}");
        assert_eq!(bar(0.5, 4), "\u{2588}\u{2588}");
        assert_eq!(bar(0.5 + 1.0 / 32.0, 4), "\u{2588}\u{2588}\u{258f}");
        assert_eq!(bar(7.0, 2), "\u{2588}\u{2588}");
    }

    #[test]
    fn percentages_are_short() {
        assert_eq!(pct(1.0), "100%");
        assert_eq!(pct(0.623), "62%");
        assert_eq!(pct(0.0123), "1%");
        assert_eq!(pct(0.004), "0.4%");
        assert_eq!(pct(0.00001), "<0.1%");
    }

    #[test]
    fn plain_rows_have_no_escape_codes() {
        let line = terminal_row(&row(0, 0.62), Style::new(false));
        assert!(!line.contains('\x1b'));
        assert!(line.contains("62%") && line.contains("The") && line.contains('\u{d7}'));
        assert!(terminal_row(&row(0, 0.62), Style::new(true)).contains("\x1b[38;2;255;179;71m"));
    }

    #[test]
    fn svg_is_escaped_and_balanced() {
        let meta = Meta {
            model: "a<b>.gguf".into(),
            dtype: "Q4_0".into(),
            prompt: "x & \"y\"".into(),
            sampler: "t=0.8".into(),
            engine: "avx2".into(),
        };
        let pieces = vec![("Once".to_owned(), 0.9), (" upon\nnext".to_owned(), 0.1)];
        let s = svg(&[row(0, 0.6), row(1, 0.3)], &pieces, &meta);
        assert!(s.starts_with("<svg") && s.trim_end().ends_with("</svg>"));
        assert!(
            !s.contains("a<b>") && s.contains("a&lt;b&gt;.gguf") && s.contains("&amp;") && s.contains("&quot;y&quot;")
        );
        // Every opening text/tspan tag is closed.
        assert_eq!(s.matches("<text").count(), s.matches("</text>").count());
        assert_eq!(s.matches("<tspan").count(), s.matches("</tspan>").count());
    }

    #[test]
    fn wrapping_keeps_every_piece() {
        let pieces: Vec<(String, f32)> = (0..40).map(|i| (format!("word{i} "), 0.5)).collect();
        let lines = wrap(&pieces, 50);
        assert!(lines.len() > 3);
        let joined: String = lines.iter().flatten().map(|(t, _)| t.as_str()).collect();
        assert_eq!(joined, pieces.iter().map(|p| p.0.as_str()).collect::<String>());
    }
}
