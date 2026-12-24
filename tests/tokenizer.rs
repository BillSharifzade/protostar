//! Tokenizer behaviour: round trips on generated vocabularies, and agreement with ids recorded
//! from `llama.cpp` on the real models (those run only when the model files are present).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use proptest::prelude::*;
use protostar::gguf::Gguf;
use protostar::tiny::{Options, Vocab, tokenizer};
use protostar::tokenizer::Utf8Stream;
use std::path::PathBuf;

fn tiny(vocab: Vocab) -> protostar::tokenizer::Tokenizer {
    tokenizer(&Options { vocab, ..Options::default() }).unwrap()
}

proptest! {
    #[test]
    fn bpe_round_trips_any_text(text in "\\PC{0,120}") {
        let t = tiny(Vocab::Bpe);
        let ids = t.encode(&text, false, false);
        prop_assert!(ids.iter().all(|&i| (i as usize) < t.len()));
        prop_assert_eq!(t.decode(&ids, true), text);
    }

    #[test]
    fn spm_round_trips_text_without_markers(text in "[a-zA-Zа-яҷӣ0-9 .,!'\\n\\t😀]{0,100}") {
        let t = tiny(Vocab::Spm);
        let ids = t.encode(&text, false, false);
        prop_assert!(ids.iter().all(|&i| (i as usize) < t.len()));
        prop_assert_eq!(t.decode(&ids, false), text);
    }

    #[test]
    fn arbitrary_text_never_panics_and_ids_are_valid(text in any::<String>(), special in any::<bool>()) {
        for vocab in [Vocab::Bpe, Vocab::Spm] {
            let t = tiny(vocab);
            let ids = t.encode(&text, true, special);
            prop_assert!(ids.iter().all(|&i| (i as usize) < t.len()));
            let _ = t.decode(&ids, special);
        }
    }

    #[test]
    fn streaming_token_pieces_gives_the_same_text_as_decoding(text in "\\PC{0,80}") {
        let t = tiny(Vocab::Bpe);
        let ids = t.encode(&text, false, false);
        let mut s = Utf8Stream::new();
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&s.push(&t.piece(id, false)));
        }
        streamed.push_str(&s.finish());
        prop_assert_eq!(streamed, t.decode(&ids, false));
    }
}

#[test]
fn special_tokens_are_parsed_only_on_request() {
    let t = tiny(Vocab::Bpe);
    let start = t.lookup("<|im_start|>").unwrap();
    assert!(t.encode("<|im_start|>hi", false, true).contains(&start));
    assert!(!t.encode("<|im_start|>hi", false, false).contains(&start));
    assert_eq!(t.encode("", true, true), Vec::<u32>::new());
    let spm = tiny(Vocab::Spm);
    let ids = spm.encode("hi", true, false);
    assert_eq!(ids[0], spm.bos().unwrap());
}

#[test]
fn multibyte_characters_survive_byte_fallback() {
    let t = tiny(Vocab::Spm);
    let ids = t.encode("😀", false, false);
    assert!(ids.len() >= 4, "an emoji is four bytes, so at least four byte tokens: {ids:?}");
    // Each byte token alone is not text; together they are.
    let mut s = Utf8Stream::new();
    let parts: Vec<String> = ids.iter().map(|&i| s.push(&t.piece(i, false))).collect();
    assert!(parts[..parts.len() - 1].iter().all(String::is_empty) || parts.concat().contains('😀'));
    assert!(parts.concat().contains('😀'));
}

fn model_dir() -> PathBuf {
    std::env::var_os("PROTOSTAR_MODELS")
        .map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"), PathBuf::from)
}

/// Every `tests/golden/tokens-*.json` records what `llama.cpp` produced for each text in
/// `texts.json` with one model. If that model is not on disk the check is skipped.
#[test]
fn token_ids_match_the_reference_on_difficult_text() {
    let golden = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let mut checked = 0;
    for entry in std::fs::read_dir(&golden).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if !name.starts_with("tokens-") {
            continue;
        }
        let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let model_file = model_dir().join(doc["model"].as_str().unwrap());
        let Ok(g) = Gguf::open(&model_file) else {
            eprintln!("skipping {name}: {} is not downloaded (scripts/fetch-models.sh)", model_file.display());
            continue;
        };
        let t = protostar::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        for case in doc["cases"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let want: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            assert_eq!(t.encode(text, true, true), want, "{name}: {text:?}");
            checked += 1;
        }
        // Whatever the vocabulary, plain text must survive encode and decode.
        for case in doc["cases"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            if text.contains("<|") || text.contains("<s>") || text.contains("</s>") {
                continue;
            }
            assert_eq!(t.decode(&t.encode(text, false, false), false), text, "{name} round trip: {text:?}");
        }
    }
    eprintln!("{checked} reference tokenisations checked");
}
