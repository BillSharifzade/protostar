//! Compares protostar with a running `llama.cpp` server on the same model file.
//!
//! ```text
//! refcheck tokens MODEL [--server URL] [--write-golden FILE]
//! refcheck kernels MODEL PROMPT [--steps N]
//! refcheck logits MODEL PROMPT [--server URL] [--steps N] [--threads N] [--verbose]
//! ```
//!
//! `tokens` tokenises every text in `tests/golden/texts.json` with both and reports differences;
//! with `--write-golden` it saves the reference's ids so that the test-suite can check them
//! without a server. `logits` runs a greedy generation with protostar and, at each step, asks
//! the server for the log-probabilities of its ten likeliest tokens after the same tokens, then
//! compares them. `kernels` needs no server: it compares protostar's own scalar and AVX2
//! kernels on the same model and text.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, missing_docs)]

use protostar::kernels::Choice;
use protostar::model::{Model, Runtime, Session};
use protostar::sampler::{argmax, softmax};
use serde_json::{Value, json};
use std::path::Path;

fn post(server: &str, path: &str, body: Value) -> Value {
    let mut r = ureq::post(format!("{server}{path}"))
        .content_type("application/json")
        .send(body.to_string())
        .expect("request failed");
    serde_json::from_str(&r.body_mut().read_to_string().expect("body")).expect("json")
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().expect("array").iter().map(|x| x.as_u64().expect("id") as u32).collect()
}

fn tokens(model: &Model, model_path: &str, server: &str, golden: Option<String>) {
    let texts: Vec<String> =
        serde_json::from_str(&std::fs::read_to_string("tests/golden/texts.json").expect("texts.json")).expect("json");
    let mut cases = Vec::new();
    let mut bad = 0;
    for text in &texts {
        let theirs = ids(&post(
            server,
            "/tokenize",
            json!({"content": text, "add_special": true, "parse_special": true}),
        )["tokens"]);
        let ours = model.tokenizer.encode(text, true, true);
        let round = model.tokenizer.decode(&ours, true);
        let ok = ours == theirs;
        bad += usize::from(!ok);
        println!("{} {:?}", if ok { "same  " } else { "DIFFER" }, text.chars().take(50).collect::<String>());
        if !ok {
            println!("   ours   {ours:?}\n   theirs {theirs:?}");
        }
        let _ = round;
        cases.push(json!({"text": text, "ids": theirs}));
    }
    println!("{} of {} texts tokenise identically", texts.len() - bad, texts.len());
    if let Some(path) = golden {
        let name = Path::new(model_path).file_name().unwrap().to_string_lossy().into_owned();
        let doc = json!({"model": name, "reference": "llama.cpp /tokenize with add_special and parse_special", "cases": cases});
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
        println!("wrote {path}");
    }
    if bad > 0 {
        std::process::exit(1);
    }
}

fn logits(model: &Model, server: &str, prompt: &str, steps: usize, threads: usize, verbose: bool) {
    let rt = Runtime::new(threads, Choice::Auto).unwrap();
    let mut session = Session::new(model, &rt, 1024).unwrap();
    let mut seq = model.tokenizer.encode(prompt, true, true);
    println!("prompt ids {seq:?}");
    let (mut same_top, mut worst, mut sum, mut count) = (0, 0.0f64, 0.0f64, 0usize);
    let mut feed = seq.clone();
    let mut steps_done = steps;
    for step in 0..steps {
        let raw = session.forward(&feed).unwrap().to_vec();
        let probs = softmax(&raw);
        let ours_top = argmax(&raw);
        let r = post(
            server,
            "/completion",
            json!({"prompt": seq, "n_predict": 1, "temperature": 0, "n_probs": 10, "cache_prompt": false, "return_tokens": true}),
        );
        let entry = &r["completion_probabilities"][0];
        let Some(their_top) = entry["id"].as_u64().map(|v| v as u32) else {
            // The reference produced an end-of-generation token and reports no candidates for it.
            println!("step {step:3}  reference stopped (end of generation); ours {ours_top}");
            steps_done = step;
            break;
        };
        let mut step_worst = 0.0f64;
        for t in entry["top_logprobs"].as_array().into_iter().flatten() {
            let (id, lp) = (t["id"].as_u64().unwrap() as usize, t["logprob"].as_f64().unwrap());
            let d = (f64::from(probs[id]).ln() - lp).abs();
            if verbose {
                println!("    token {id:6}  ours {:9.4}  reference {lp:9.4}", f64::from(probs[id]).ln());
            }
            step_worst = step_worst.max(d);
            sum += d;
            count += 1;
        }
        worst = worst.max(step_worst);
        same_top += usize::from(ours_top == their_top);
        println!(
            "step {step:3}  ours {ours_top:6}  reference {their_top:6}  worst |dlogprob| over top 10: {step_worst:.5}"
        );
        // Follow our own greedy choice, so both sides see identical text.
        seq.push(ours_top);
        feed = vec![ours_top];
    }
    println!(
        "top-1 agreement {same_top}/{steps_done}; |dlogprob| over the reference's top 10: max {worst:.5}, mean {:.5}",
        sum / count.max(1) as f64
    );
    // Float models should agree closely. Quantised ones are allowed to drift (see the README), but
    // a gross difference still fails the run.
    if worst > 1.0 || same_top * 10 < steps_done * 9 {
        std::process::exit(1);
    }
}

/// Runs a greedy generation with the AVX2 kernels, then scores the same tokens with the scalar
/// kernels and compares the log-probabilities of the ten likeliest tokens at every step.
fn kernels(model: &Model, prompt: &str, steps: usize) {
    let (fast, slow) = (Runtime::new(2, Choice::Avx2).unwrap(), Runtime::new(2, Choice::Scalar).unwrap());
    let (mut a, mut b) = (Session::new(model, &fast, 1024).unwrap(), Session::new(model, &slow, 1024).unwrap());
    let mut feed = model.tokenizer.encode(prompt, true, true);
    let (mut same, mut worst, mut sum, mut count) = (0, 0.0f64, 0.0f64, 0usize);
    for _ in 0..steps {
        let (la, lb) = (a.forward(&feed).unwrap().to_vec(), b.forward(&feed).unwrap().to_vec());
        let (pa, pb) = (softmax(&la), softmax(&lb));
        let top = argmax(&la);
        same += usize::from(top == argmax(&lb));
        let mut order: Vec<usize> = (0..pa.len()).collect();
        order.sort_by(|&x, &y| pa[y].total_cmp(&pa[x]));
        for &i in order.iter().take(10) {
            let d = (f64::from(pa[i]).ln() - f64::from(pb[i]).ln()).abs();
            worst = worst.max(d);
            sum += d;
            count += 1;
        }
        feed = vec![top];
    }
    println!(
        "avx2 vs scalar: same top-1 {same}/{steps}; |dlogprob| over the ten likeliest: max {worst:.5}, mean {:.5}",
        sum / count as f64
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let server = flag(&args, "--server").unwrap_or_else(|| "http://127.0.0.1:41200".into());
    let (Some(mode), Some(path)) = (args.first(), args.get(1)) else {
        eprintln!("usage: refcheck tokens|logits MODEL [PROMPT] [--server URL]");
        std::process::exit(2);
    };
    let model = Model::open(Path::new(path)).expect("model");
    match mode.as_str() {
        "tokens" => tokens(&model, path, &server, flag(&args, "--write-golden")),
        "kernels" => {
            kernels(&model, args.get(2).expect("prompt"), flag(&args, "--steps").map_or(32, |s| s.parse().unwrap()))
        }
        "logits" => {
            let prompt = args.get(2).expect("prompt");
            let steps = flag(&args, "--steps").map_or(32, |s| s.parse().unwrap());
            let threads = flag(&args, "--threads").map_or(2, |s| s.parse().unwrap());
            logits(&model, &server, prompt, steps, threads, args.iter().any(|a| a == "--verbose"));
        }
        _ => std::process::exit(2),
    }
}
