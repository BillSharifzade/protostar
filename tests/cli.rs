//! Drives the real binary: every subcommand on a generated model, and the failure paths.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_protostar"))
}

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tiny(dir: &Path, dtype: &str, vocab: &str) -> PathBuf {
    let path = dir.join(format!("tiny-{dtype}-{vocab}.gguf"));
    let out = bin().args(["tiny-model", path.to_str().unwrap(), "--dtype", dtype, "--vocab", vocab]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    path
}

fn text(o: &[u8]) -> String {
    String::from_utf8_lossy(o).into_owned()
}

fn run_ok(args: &[&str]) -> Output {
    let out = bin().args(args).output().unwrap();
    assert!(out.status.success(), "{args:?}: {}", text(&out.stderr));
    out
}

#[test]
fn run_is_reproducible_for_a_seed_and_differs_between_seeds() {
    let d = dir("cli-run");
    let m = tiny(&d, "q8_0", "bpe");
    let m = m.to_str().unwrap();
    let a = run_ok(&["run", m, "once upon", "-n", "24", "--seed", "5", "--temp", "1.5", "--top-k", "0"]);
    let b = run_ok(&["run", m, "once upon", "-n", "24", "--seed", "5", "--temp", "1.5", "--top-k", "0"]);
    assert_eq!(a.stdout, b.stdout);
    assert!(!a.stdout.is_empty());
    let outputs: std::collections::HashSet<Vec<u8>> = (1..8)
        .map(|s| {
            run_ok(&["run", m, "once upon", "-n", "24", "--seed", &s.to_string(), "--temp", "1.5", "--top-k", "0"])
                .stdout
        })
        .collect();
    assert!(outputs.len() > 1);
}

#[test]
fn output_does_not_depend_on_threads_or_kernels() {
    let d = dir("cli-threads");
    let m = tiny(&d, "f16", "spm");
    let m = m.to_str().unwrap();
    let base = run_ok(&["run", m, "hello", "-n", "20", "--temp", "0", "--threads", "1", "--kernels", "scalar"]).stdout;
    for extra in [["--threads", "3", "--kernels", "scalar"], ["--threads", "2", "--kernels", "auto"]] {
        let mut args = vec!["run", m, "hello", "-n", "20", "--temp", "0"];
        args.extend(extra);
        let out = run_ok(&args).stdout;
        // Greedy decoding must pick the same tokens: the kernels differ only in rounding.
        assert_eq!(text(&base), text(&out), "{extra:?}");
    }
}

#[test]
fn look_prints_a_ledger_and_writes_a_valid_svg() {
    let d = dir("cli-look");
    let m = tiny(&d, "q4_0", "bpe");
    let svg = d.join("look.svg");
    let out = run_ok(&[
        "look",
        m.to_str().unwrap(),
        "once upon",
        "-n",
        "6",
        "--color",
        "never",
        "--svg",
        svg.to_str().unwrap(),
    ]);
    let s = text(&out.stdout);
    assert!(s.contains("step") && s.contains("chosen"), "{s}");
    assert!(!s.contains('\x1b'), "colour was disabled");
    let doc = std::fs::read_to_string(&svg).unwrap();
    assert!(doc.starts_with("<svg") || doc.starts_with("<?xml"), "{}", &doc[..40.min(doc.len())]);
    assert!(doc.trim_end().ends_with("</svg>"));
    assert!(!doc.contains("<script"), "no scripts in the SVG");
    assert!(doc.len() < 200_000);
}

#[test]
fn info_and_tokenize_describe_the_model() {
    let d = dir("cli-info");
    let m = tiny(&d, "f32", "bpe");
    let m = m.to_str().unwrap();
    let info = text(&run_ok(&["info", m]).stdout);
    assert!(info.contains("layers") && info.contains("vocabulary"), "{info}");
    let ids = text(&run_ok(&["tokenize", m, "hello world"]).stdout);
    assert!(ids.chars().any(|c| c.is_ascii_digit()), "{ids}");
}

#[test]
fn bench_prints_one_row_of_numbers() {
    let d = dir("cli-bench");
    let m = tiny(&d, "q8_0", "bpe");
    let out = run_ok(&["bench", m.to_str().unwrap(), "--prompt", "16", "--gen", "8", "--threads", "2", "--tsv"]);
    let row = text(&out.stdout);
    let cols: Vec<&str> = row.trim().split('\t').collect();
    assert_eq!(cols.len(), 10, "{row}");
    assert!(cols[4].parse::<f64>().unwrap() > 0.0 && cols[5].parse::<f64>().unwrap() > 0.0);
}

#[test]
fn bad_input_is_an_error_message_and_never_a_panic() {
    let d = dir("cli-bad");
    let good = tiny(&d, "q8_0", "bpe");
    let bytes = std::fs::read(&good).unwrap();
    let mut cases: Vec<(String, Vec<String>)> = Vec::new();
    let write = |name: &str, data: &[u8]| {
        let p = d.join(name);
        std::fs::write(&p, data).unwrap();
        p.to_str().unwrap().to_owned()
    };
    for (name, cut) in
        [("empty.gguf", 0), ("magic.gguf", 4), ("half.gguf", bytes.len() / 2), ("short.gguf", bytes.len() - 7)]
    {
        let p = write(name, &bytes[..cut]);
        cases.push((name.into(), vec!["run".into(), p, "hi".into()]));
    }
    let mut flipped = bytes.clone();
    flipped[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    cases.push(("huge-count".into(), vec!["info".into(), write("count.gguf", &flipped)]));
    cases.push(("missing".into(), vec!["run".into(), d.join("nope.gguf").to_str().unwrap().into(), "hi".into()]));
    cases.push(("directory".into(), vec!["info".into(), d.to_str().unwrap().into()]));
    cases.push(("no-args".into(), vec!["run".into()]));
    cases.push(("unknown-command".into(), vec!["frobnicate".into()]));
    cases.push((
        "bad-number".into(),
        vec!["run".into(), good.to_str().unwrap().into(), "hi".into(), "-n".into(), "lots".into()],
    ));
    cases.push((
        "bad-threads".into(),
        vec!["run".into(), good.to_str().unwrap().into(), "hi".into(), "--threads".into(), "0".into()],
    ));
    for (name, args) in cases {
        let out = bin().args(&args).output().unwrap();
        let err = text(&out.stderr);
        assert!(!out.status.success(), "{name} should fail");
        assert!(!err.contains("panicked"), "{name}: {err}");
        assert!(out.status.code().is_some_and(|c| c > 0 && c < 128), "{name}: killed by a signal? {:?}", out.status);
        assert!(!err.trim().is_empty(), "{name}: no message");
    }
}
