//! The `protostar` command line.

use protostar::chat::chatml;
use protostar::generate::{Stats, Stop, generate};
use protostar::gguf::DType;
use protostar::kernels::{Choice, Kernels};
use protostar::look::{self, Meta, Style};
use protostar::model::{Model, Runtime, Session};
use protostar::sampler::{Params, Standard};
use protostar::tiny;
use protostar::tokenizer::Utf8Stream;
use std::collections::HashMap;
use std::io::{IsTerminal, Write};
use std::ops::ControlFlow;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "\
protostar: run GGUF language models on the CPU, and watch them choose

usage:
  protostar run   MODEL PROMPT   generate text, streaming
  protostar look  MODEL PROMPT   show each token's probability and the alternatives
  protostar info  MODEL          describe a model file
  protostar tokenize MODEL TEXT  print the token ids of TEXT
  protostar bench MODEL          measure speed and memory
  protostar tiny-model FILE      write a small random model (for tests and demos)

options (where they apply):
  -n, --n N          tokens to generate (default 128; 24 for look)
  --temp T           temperature; 0 is greedy (default 0.8)
  --top-k K          keep the K likeliest tokens; 0 keeps all (default 40)
  --top-p P          keep the smallest set with probability P (default 0.95)
  --seed S           random seed (default 1)
  --threads N        worker threads (default: all available, at most 8)
  --kernels K        auto, scalar or avx2 (default auto)
  --ctx N            context length (default: the model's, at most 2048)
  --chat             wrap the prompt in the ChatML template
  --system TEXT      system message for --chat
  --echo             print the prompt before the generated text (run)
  --stats            print timing to stderr (run)
  --top N            alternatives to show per token (look, default 5)
  --svg FILE         also write the look as an SVG (look)
  --color WHEN       auto, always or never (look)
  --no-special       do not add the beginning-of-text token (tokenize)
  --dtype T / --vocab V / --seed S   f32|f16|q8_0|q4_0|q4_1, bpe|spm (tiny-model)
  --prompt N / --gen N / --reps N    prompt length, tokens generated, repeats (bench; 128, 64, 3).
                                     The best repeat is reported.
  --tsv                              no header line (bench)
  -h, --help, -V, --version
";

const VALUE_FLAGS: &[&str] = &[
    "n", "temp", "top-k", "top-p", "seed", "threads", "kernels", "ctx", "system", "top", "svg", "color", "dtype",
    "vocab", "prompt", "gen", "reps",
];
const SWITCHES: &[&str] = &["chat", "echo", "stats", "no-special", "help", "version", "tsv"];

struct Args {
    pos: Vec<String>,
    flags: HashMap<String, String>,
}

type CliResult<T> = Result<T, String>;

fn parse_args(raw: &[String]) -> CliResult<Args> {
    let mut pos = Vec::new();
    let mut flags = HashMap::new();
    let mut it = raw.iter();
    while let Some(a) = it.next() {
        let (name, inline) = match a.strip_prefix("--") {
            Some(rest) => match rest.split_once('=') {
                Some((k, v)) => (k.to_owned(), Some(v.to_owned())),
                None => (rest.to_owned(), None),
            },
            None => match a.as_str() {
                "-n" => ("n".to_owned(), None),
                "-h" => ("help".to_owned(), None),
                "-V" => ("version".to_owned(), None),
                s if s.starts_with('-') && s.len() > 1 && s.parse::<f64>().is_err() => {
                    return Err(format!("unknown option {s}"));
                }
                _ => {
                    pos.push(a.clone());
                    continue;
                }
            },
        };
        if SWITCHES.contains(&name.as_str()) {
            flags.insert(name, String::new());
        } else if VALUE_FLAGS.contains(&name.as_str()) {
            let v = match inline {
                Some(v) => v,
                None => it.next().cloned().ok_or_else(|| format!("--{name} needs a value"))?,
            };
            flags.insert(name, v);
        } else {
            return Err(format!("unknown option --{name}"));
        }
    }
    Ok(Args { pos, flags })
}

impl Args {
    fn has(&self, k: &str) -> bool {
        self.flags.contains_key(k)
    }

    fn num<T: std::str::FromStr>(&self, k: &str) -> CliResult<Option<T>> {
        match self.flags.get(k) {
            None => Ok(None),
            Some(v) => v.parse().map(Some).map_err(|_| format!("--{k}: {v:?} is not a valid number")),
        }
    }

    fn positional(&self, i: usize, what: &str) -> CliResult<&str> {
        self.pos.get(i).map(String::as_str).ok_or_else(|| format!("missing {what}\n\n{USAGE}"))
    }

    fn params(&self) -> CliResult<Params> {
        let d = Params::default();
        let p = Params {
            temperature: self.num("temp")?.unwrap_or(d.temperature),
            top_k: self.num("top-k")?.unwrap_or(d.top_k),
            top_p: self.num("top-p")?.unwrap_or(d.top_p),
            seed: self.num("seed")?.unwrap_or(d.seed),
        };
        if !p.temperature.is_finite() || !(p.top_p > 0.0 && p.top_p <= 1.0) {
            return Err("--temp must be a number and --top-p must be in (0, 1]".into());
        }
        Ok(p)
    }

    fn runtime(&self) -> CliResult<Runtime> {
        let threads = match self.num::<usize>("threads")? {
            Some(0) => return Err("--threads must be at least 1".into()),
            Some(n) => n.min(256),
            None => std::thread::available_parallelism().map_or(1, |n| n.get().min(8)),
        };
        let choice: Choice = self.flags.get("kernels").map_or(Ok(Choice::Auto), |s| s.parse())?;
        Runtime::new(threads, choice)
    }
}

fn open(path: &str) -> CliResult<Model> {
    Model::open(Path::new(path)).map_err(|e| format!("{path}: {e}"))
}

fn context_len(a: &Args, m: &Model) -> CliResult<usize> {
    Ok(a.num("ctx")?.unwrap_or(m.config.n_ctx_train.min(2048)))
}

fn prompt_tokens(a: &Args, m: &Model, text: &str) -> CliResult<Vec<u32>> {
    let text = if a.has("chat") {
        chatml(&m.tokenizer, a.flags.get("system").map(String::as_str), text)
            .ok_or("this model has no ChatML tokens, so --chat cannot be used")?
    } else {
        text.to_owned()
    };
    Ok(m.tokenizer.encode(&text, true, true))
}

fn cmd_run(a: &Args) -> CliResult<()> {
    let model = open(a.positional(0, "MODEL")?)?;
    let prompt = a.positional(1, "PROMPT")?;
    let rt = a.runtime()?;
    let n: usize = a.num("n")?.unwrap_or(128);
    let ids = prompt_tokens(a, &model, prompt)?;
    let mut session = Session::new(&model, &rt, context_len(a, &model)?).map_err(|e| e.to_string())?;
    let mut sampler = Standard::new(a.params()?);
    let tk = &model.tokenizer;
    let mut utf8 = Utf8Stream::new();
    let mut out = std::io::stdout().lock();
    if a.has("echo") {
        let _ = write!(out, "{prompt}");
    }
    let result = generate(&mut session, &ids, n, &mut sampler, |step| {
        if !step.is_end {
            let text = utf8.push(&tk.piece(step.token, false));
            if write!(out, "{text}").and_then(|()| out.flush()).is_err() {
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    });
    let (stop, stats) = result.map_err(|e| e.to_string())?;
    let _ = writeln!(out, "{}", utf8.finish());
    drop(out);
    if a.has("stats") {
        print_stats(&stats, stop, &rt);
    }
    Ok(())
}

fn print_stats(s: &Stats, stop: Stop, rt: &Runtime) {
    let rate = |n: usize, t: std::time::Duration| if t.as_secs_f64() > 0.0 { n as f64 / t.as_secs_f64() } else { 0.0 };
    eprintln!(
        "prompt {} tokens in {:.0} ms ({:.1} tok/s) | generated {} in {:.0} ms ({:.1} tok/s) | first token after {:.0} ms | {} kernels, {} threads | stopped: {stop:?}",
        s.prompt_tokens,
        s.prompt_time.as_secs_f64() * 1e3,
        rate(s.prompt_tokens, s.prompt_time),
        s.generated,
        s.generate_time.as_secs_f64() * 1e3,
        rate(s.generated.saturating_sub(1), s.generate_time),
        s.first_token.as_secs_f64() * 1e3,
        rt.kernels.name(),
        rt.pool.threads()
    );
}

fn cmd_look(a: &Args) -> CliResult<()> {
    let path = a.positional(0, "MODEL")?;
    let model = open(path)?;
    let prompt = a.positional(1, "PROMPT")?;
    let rt = a.runtime()?;
    let n: usize = a.num("n")?.unwrap_or(24);
    let top: usize = a.num("top")?.unwrap_or(5).clamp(1, 12);
    let params = a.params()?;
    let ids = prompt_tokens(a, &model, prompt)?;
    let color = match a.flags.get("color").map(String::as_str) {
        Some("always") => true,
        Some("never") => false,
        Some("auto") | None => std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
        Some(other) => return Err(format!("--color: {other:?} is not auto, always or never")),
    };
    let style = Style::new(color);
    let mut session = Session::new(&model, &rt, context_len(a, &model)?).map_err(|e| e.to_string())?;
    let mut sampler = Standard::new(params.clone());
    let tk = &model.tokenizer;
    let file = Path::new(path).file_name().map_or(path.to_owned(), |f| f.to_string_lossy().into_owned());
    let sampler_desc = if params.temperature <= 0.0 {
        "greedy".to_owned()
    } else {
        format!(
            "temperature {} \u{b7} top-k {} \u{b7} top-p {} \u{b7} seed {}",
            params.temperature, params.top_k, params.top_p, params.seed
        )
    };
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{}", look::terminal_header(style));
    let (mut rows, mut pieces) = (Vec::new(), Vec::new());
    let mut utf8 = Utf8Stream::new();
    let result = generate(&mut session, &ids, n, &mut sampler, |step| {
        let row = look::record(step, tk, top);
        let _ = writeln!(out, "{}", look::terminal_row(&row, style));
        let _ = out.flush();
        if !step.is_end {
            pieces.push((utf8.push(&tk.piece(step.token, false)), row.chosen.p));
        }
        rows.push(row);
        ControlFlow::Continue(())
    });
    let (stop, _) = result.map_err(|e| e.to_string())?;
    if let Some(last) = pieces.last_mut() {
        last.0.push_str(&utf8.finish());
    }
    let more = if matches!(stop, Stop::Length) { "\u{2026}" } else { "" };
    let _ = writeln!(out, "\n{}{more}", look::terminal_text(&pieces, style));
    drop(out);
    if let Some(svg_path) = a.flags.get("svg") {
        let meta = Meta {
            model: file.strip_suffix(".gguf").unwrap_or(&file).to_owned(),
            dtype: model.dtype().name().to_owned(),
            prompt: prompt.to_owned(),
            sampler: sampler_desc,
            engine: format!("{} kernels, {} threads", rt.kernels.name(), rt.pool.threads()),
        };
        std::fs::write(svg_path, look::svg(&rows, &pieces, &meta)).map_err(|e| format!("{svg_path}: {e}"))?;
        eprintln!("wrote {svg_path}");
    }
    Ok(())
}

fn cmd_info(a: &Args) -> CliResult<()> {
    let path = a.positional(0, "MODEL")?;
    let g = protostar::gguf::Gguf::open(Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
    let model = Model::from_gguf(&g).map_err(|e| format!("{path}: {e}"))?;
    let c = &model.config;
    let mut kinds: Vec<(String, usize)> = Vec::new();
    for t in g.tensors() {
        let name = t.dtype.map_or(format!("type {}", t.ggml_type), |d| d.name().to_owned());
        match kinds.iter_mut().find(|k| k.0 == name) {
            Some(k) => k.1 += 1,
            None => kinds.push((name, 1)),
        }
    }
    let kinds: Vec<String> = kinds.iter().map(|(k, n)| format!("{n} \u{d7} {k}")).collect();
    println!("file          {path} ({:.1} MB, GGUF v{})", g.file_len() as f64 / 1e6, g.version);
    println!("name          {}", if c.name.is_empty() { "(none)" } else { &c.name });
    println!("parameters    about {:.1} M", model.n_params() as f64 / 1e6);
    println!("weights       {} ({})", model.dtype().name(), kinds.join(", "));
    println!("layers        {}", c.n_layer);
    println!("width         {} (feed-forward {})", c.n_embd, c.n_ff);
    println!("heads         {} query, {} key/value, {} wide", c.n_head, c.n_head_kv, c.head_dim);
    println!("rope          base {}, {} dims, scale {}", c.rope_base, c.rope_dim, c.rope_scale);
    println!("context       {} (trained)", c.n_ctx_train);
    println!("vocabulary    {} tokens", c.n_vocab);
    println!("cache         {:.1} KiB per token", (2 * 4 * c.n_layer * c.n_head_kv * c.head_dim) as f64 / 1024.0);
    let mut sets = vec!["scalar"];
    sets.extend(Kernels::avx2().map(|k| k.name()));
    println!(
        "kernels       {} available, {} in use",
        sets.join(", "),
        Kernels::select(Choice::Auto).map_or("none", |k| k.name())
    );
    Ok(())
}

fn cmd_tokenize(a: &Args) -> CliResult<()> {
    let model = open(a.positional(0, "MODEL")?)?;
    let ids = model.tokenizer.encode(a.positional(1, "TEXT")?, !a.has("no-special"), true);
    println!("{}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    Ok(())
}

fn cmd_tiny(a: &Args) -> CliResult<()> {
    let path = a.positional(0, "FILE")?;
    let dtype = match a.flags.get("dtype").map_or("f32", String::as_str) {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "q8_0" => DType::Q8_0,
        "q4_0" => DType::Q4_0,
        "q4_1" => DType::Q4_1,
        other => return Err(format!("--dtype: unknown type {other:?}")),
    };
    let vocab = match a.flags.get("vocab").map_or("bpe", String::as_str) {
        "bpe" => tiny::Vocab::Bpe,
        "spm" => tiny::Vocab::Spm,
        other => return Err(format!("--vocab: unknown tokenizer {other:?}")),
    };
    let bytes = tiny::build(&tiny::Options { dtype, vocab, seed: a.num("seed")?.unwrap_or(1), separate_output: true });
    std::fs::write(path, &bytes).map_err(|e| format!("{path}: {e}"))?;
    eprintln!("wrote {path} ({} bytes)", bytes.len());
    Ok(())
}

/// Peak resident set size of this process in MiB, where the OS reports it.
fn peak_rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: f64 =
        status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kb / 1024.0)
}

/// CPU time used so far by the calling thread, in nanoseconds, where the OS reports it.
fn thread_cpu_ns() -> Option<u64> {
    std::fs::read_to_string("/proc/thread-self/schedstat").ok()?.split_whitespace().next()?.parse().ok()
}

/// The best value: other work on the machine only ever slows a run down, so the best of several
/// runs is the closest to what the program can do.
fn best(v: &[f64], larger_is_better: bool) -> f64 {
    let pick = if larger_is_better { f64::max } else { f64::min };
    v.iter().copied().reduce(pick).unwrap_or(0.0)
}

fn cmd_bench(a: &Args) -> CliResult<()> {
    let path = a.positional(0, "MODEL")?;
    let t0 = Instant::now();
    let model = open(path)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let rt = a.runtime()?;
    let (n_prompt, n_gen): (usize, usize) = (a.num("prompt")?.unwrap_or(128), a.num("gen")?.unwrap_or(64));
    let ctx = n_prompt + n_gen + 16;
    let vocab = model.config.n_vocab as u32;
    // A fixed pseudo-text: the same token ids on every machine and every run.
    let synthetic: Vec<u32> =
        (0..n_prompt as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 7) % vocab.max(1)).collect();
    let (mut pp, mut tg, mut ttft, mut cpu) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let reps: usize = a.num("reps")?.unwrap_or(3);
    for _ in 0..reps.max(1) {
        let mut s = Session::new(&model, &rt, ctx).map_err(|e| e.to_string())?;
        let (t, c) = (Instant::now(), thread_cpu_ns());
        s.forward(&synthetic).map_err(|e| e.to_string())?;
        pp.push(n_prompt as f64 / t.elapsed().as_secs_f64());
        if let (Some(c0), Some(c1)) = (c, thread_cpu_ns()) {
            cpu.push((c1 - c0) as f64 / 1e3 / n_prompt.max(1) as f64);
        }
        let t = Instant::now();
        let mut tok = 1 % vocab.max(1);
        for _ in 0..n_gen {
            let logits = s.forward(&[tok]).map_err(|e| e.to_string())?;
            tok = protostar::sampler::argmax(logits);
        }
        tg.push(n_gen as f64 / t.elapsed().as_secs_f64());
        // Time to first token for a short prompt in a fresh session.
        let short = model.tokenizer.encode("Once upon a time", true, true);
        let mut s = Session::new(&model, &rt, ctx).map_err(|e| e.to_string())?;
        let t = Instant::now();
        let logits = s.forward(&short).map_err(|e| e.to_string())?;
        let _ = protostar::sampler::argmax(logits);
        ttft.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let rss = peak_rss_mib().unwrap_or(f64::NAN);
    let name = Path::new(path).file_name().map_or(path.to_owned(), |f| f.to_string_lossy().into_owned());
    let row = format!(
        "{name}\t{}\t{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.0}\t{:.0}\t{:.1}",
        model.dtype().name(),
        rt.kernels.name(),
        rt.pool.threads(),
        best(&pp, true),
        best(&tg, true),
        best(&ttft, false),
        rss,
        load_ms,
        best(&cpu, false)
    );
    if !a.has("tsv") {
        println!(
            "model\tweights\tkernels\tthreads\tprompt_tok_s\tgen_tok_s\tttft_ms\tpeak_rss_mib\tload_ms\tprompt_cpu_us_per_tok"
        );
    }
    println!("{row}");
    Ok(())
}

fn real_main() -> CliResult<()> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = raw.split_first() else {
        print!("{USAGE}");
        return Ok(());
    };
    if matches!(cmd.as_str(), "-h" | "--help" | "help") {
        print!("{USAGE}");
        return Ok(());
    }
    if matches!(cmd.as_str(), "-V" | "--version") {
        println!("protostar {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let a = parse_args(rest)?;
    if a.has("help") {
        print!("{USAGE}");
        return Ok(());
    }
    match cmd.as_str() {
        "run" => cmd_run(&a),
        "look" => cmd_look(&a),
        "info" => cmd_info(&a),
        "tokenize" => cmd_tokenize(&a),
        "bench" => cmd_bench(&a),
        "tiny-model" => cmd_tiny(&a),
        other => Err(format!("unknown command {other:?}\n\n{USAGE}")),
    }
}

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
