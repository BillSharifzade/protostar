//! Corrupted and truncated model files must produce errors, never crashes or huge allocations.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use proptest::prelude::*;
use protostar::gguf::{Array, DType, Gguf, GgufError, Value, writer};
use protostar::kernels::Choice;
use protostar::model::{Model, Runtime, Session};
use protostar::tiny::{Options, Vocab, build};

fn tiny(dtype: DType, vocab: Vocab) -> Vec<u8> {
    build(&Options { dtype, vocab, ..Options::default() })
}

/// Loads and, if that works, runs a few tokens. Whatever the bytes are, this must return.
fn load_and_run(bytes: Vec<u8>) {
    let Ok(g) = Gguf::from_vec(bytes) else { return };
    let Ok(m) = Model::from_gguf(&g) else { return };
    let Ok(rt) = Runtime::new(2, Choice::Auto) else { return };
    let Ok(mut s) = Session::new(&m, &rt, 16) else { return };
    let ids = m.tokenizer.encode("once upon a time", true, true);
    let ids: Vec<u32> = ids.into_iter().take(8).collect();
    if !ids.is_empty() {
        let _ = s.forward(&ids);
    }
}

#[test]
fn every_truncation_of_a_valid_file_is_an_error() {
    for (dtype, vocab) in [(DType::F32, Vocab::Bpe), (DType::Q4_0, Vocab::Spm)] {
        let full = tiny(dtype, vocab);
        assert!(Gguf::from_vec(full.clone()).is_ok());
        // Every cut inside the header and tensor table, then a sample through the data.
        let header_end = Gguf::from_vec(full.clone()).unwrap().data_start;
        let cuts: Vec<usize> = (0..header_end).chain((header_end..full.len()).step_by(997)).collect();
        for cut in cuts {
            let r = Gguf::from_vec(full[..cut].to_vec());
            assert!(r.is_err(), "{cut} of {} bytes parsed", full.len());
        }
    }
}

#[test]
fn an_empty_file_and_garbage_are_errors() {
    assert_eq!(Gguf::from_vec(vec![]).unwrap_err(), GgufError::Truncated { at: 0, what: "magic" });
    assert_eq!(Gguf::from_vec(b"hello world, this is not a model".to_vec()).unwrap_err(), GgufError::BadMagic);
    assert_eq!(Gguf::from_vec(b"FUGG\x00\x00\x00\x03".to_vec()).unwrap_err(), GgufError::BigEndian);
    let mut v3 = b"GGUF".to_vec();
    v3.extend_from_slice(&9u32.to_le_bytes());
    v3.extend_from_slice(&[0; 16]);
    assert_eq!(Gguf::from_vec(v3).unwrap_err(), GgufError::UnsupportedVersion(9));
}

fn header(version: u32, n_tensors: u64, n_kv: u64) -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    v.extend_from_slice(&version.to_le_bytes());
    v.extend_from_slice(&n_tensors.to_le_bytes());
    v.extend_from_slice(&n_kv.to_le_bytes());
    v
}

#[test]
fn absurd_counts_are_rejected_before_allocating() {
    for (t, k) in [(u64::MAX, 0), (0, u64::MAX), (1 << 40, 1 << 40), (0, 1 << 33)] {
        assert!(
            matches!(Gguf::from_vec(header(3, t, k)), Err(GgufError::OutOfBounds(_) | GgufError::Truncated { .. })),
            "{t} {k}"
        );
    }
    // An array claiming 2^60 elements.
    let mut f = header(3, 0, 1);
    f.extend_from_slice(&1u64.to_le_bytes());
    f.push(b'k');
    f.extend_from_slice(&9u32.to_le_bytes());
    f.extend_from_slice(&6u32.to_le_bytes());
    f.extend_from_slice(&(1u64 << 60).to_le_bytes());
    assert!(matches!(Gguf::from_vec(f), Err(GgufError::OutOfBounds(_))));
    // A string claiming to be 2^62 bytes long.
    let mut f = header(3, 0, 1);
    f.extend_from_slice(&(1u64 << 62).to_le_bytes());
    assert!(Gguf::from_vec(f).is_err());
}

#[test]
fn tensors_pointing_outside_the_file_are_rejected() {
    let good = writer::Tensor { name: "w".into(), dims: vec![32, 2], dtype: DType::F32, data: vec![0; 256] };
    let ok = writer::build(&[], std::slice::from_ref(&good));
    assert!(Gguf::from_vec(ok.clone()).is_ok());
    // Drop one byte of data.
    assert!(matches!(Gguf::from_vec(ok[..ok.len() - 1].to_vec()), Err(GgufError::OutOfBounds(_))));
    // Dimensions that multiply to more than fits in 64 bits.
    let huge = writer::Tensor {
        dims: vec![1 << 40, 1 << 40],
        ..writer::Tensor { name: "w".into(), dims: vec![], dtype: DType::F32, data: vec![] }
    };
    assert!(matches!(Gguf::from_vec(writer::build(&[], &[huge])), Err(GgufError::OutOfBounds(_))));
    // A quantised row that is not a whole number of blocks.
    let bad = writer::Tensor { name: "w".into(), dims: vec![33, 1], dtype: DType::Q4_0, data: vec![0; 36] };
    assert!(matches!(Gguf::from_vec(writer::build(&[], &[bad])), Err(GgufError::Invalid(_))));
    // Duplicate names.
    assert!(Gguf::from_vec(writer::build(&[], &[good.clone(), good])).is_err());
}

#[test]
fn deeply_nested_arrays_are_rejected() {
    let mut a = Array::U8(vec![1]);
    for _ in 0..10 {
        a = Array::Nested(vec![a]);
    }
    let f = writer::build(&[("k".into(), Value::Array(a))], &[]);
    assert!(matches!(Gguf::from_vec(f), Err(GgufError::Invalid(_))));
}

type Metadata = Vec<(String, Value)>;

#[test]
fn models_with_wrong_shapes_or_missing_pieces_are_errors() {
    let base = |mutate: &dyn Fn(&mut Metadata)| {
        let g = Gguf::from_vec(tiny(DType::F32, Vocab::Bpe)).unwrap();
        let mut meta: Metadata = g.metadata().to_vec();
        mutate(&mut meta);
        let tensors: Vec<writer::Tensor> = g
            .tensors()
            .iter()
            .map(|t| writer::Tensor {
                name: t.name.clone(),
                dims: t.dims.clone(),
                dtype: t.dtype.unwrap(),
                data: g.tensor_bytes(t).unwrap().to_vec(),
            })
            .collect();
        writer::build(&meta, &tensors)
    };
    let set = |key: &'static str, v: Value| {
        move |m: &mut Vec<(String, Value)>| {
            for e in m.iter_mut() {
                if e.0 == key {
                    e.1 = v.clone();
                }
            }
        }
    };
    let load = |bytes: Vec<u8>| Model::from_gguf(&Gguf::from_vec(bytes).unwrap());
    assert!(load(base(&|_| {})).is_ok());
    for (key, v) in [
        ("llama.embedding_length", Value::U32(48)),
        ("llama.embedding_length", Value::U32(0)),
        ("llama.embedding_length", Value::U32(u32::MAX)),
        ("llama.block_count", Value::U32(3)),
        ("llama.attention.head_count", Value::U32(5)),
        ("llama.attention.head_count_kv", Value::U32(3)),
        ("llama.rope.dimension_count", Value::U32(7)),
        ("llama.rope.freq_base", Value::F32(f32::NAN)),
        ("llama.attention.layer_norm_rms_epsilon", Value::F32(-1.0)),
        ("general.architecture", Value::Str("mamba".into())),
        ("tokenizer.ggml.eos_token_id", Value::U32(999_999)),
        ("tokenizer.ggml.model", Value::Str("unigram".into())),
        ("tokenizer.ggml.pre", Value::Str("never-heard-of-it".into())),
    ] {
        assert!(load(base(&set(key, v.clone()))).is_err(), "{key} = {v:?} was accepted");
    }
    assert!(load(base(&|m| m.retain(|e| e.0 != "tokenizer.ggml.tokens"))).is_err());
    assert!(load(base(&|m| m.retain(|e| e.0 != "llama.block_count"))).is_err());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    #[test]
    fn flipped_bytes_never_crash(
        flips in proptest::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..12),
        spm in any::<bool>(),
    ) {
        let mut bytes = tiny(DType::Q8_0, if spm { Vocab::Spm } else { Vocab::Bpe });
        // Aim half of the damage at the header, where the structure lives.
        let header_len = Gguf::from_vec(bytes.clone()).unwrap().data_start;
        for (i, (at, v)) in flips.iter().enumerate() {
            let pos = if i % 2 == 0 { at.index(header_len) } else { at.index(bytes.len()) };
            bytes[pos] = *v;
        }
        load_and_run(bytes);
    }

    #[test]
    fn random_bytes_after_a_valid_magic_never_crash(tail in proptest::collection::vec(any::<u8>(), 0..300)) {
        let mut bytes = b"GGUF\x03\x00\x00\x00".to_vec();
        bytes.extend(tail);
        load_and_run(bytes);
    }

    #[test]
    fn corrupted_counts_never_crash(field in 0usize..4, value in any::<u64>()) {
        let mut bytes = tiny(DType::F32, Vocab::Bpe);
        let at = [8usize, 16][field % 2];
        let v = if field < 2 { value } else { value % 5000 };
        bytes[at..at + 8].copy_from_slice(&v.to_le_bytes());
        load_and_run(bytes);
    }
}

/// A K-quant tensor (ggml type 12, Q4_K) is refused with a message that names the type.
#[test]
fn unsupported_tensor_types_are_refused_with_a_message() {
    let mut file = tiny(DType::F32, Vocab::Bpe);
    let name = b"output_norm.weight";
    let at = file.windows(name.len()).position(|w| w == name).expect("tensor name in the file");
    // After the name: n_dims (u32), the dimensions (u64 each), then the type (u32).
    let dims_at = at + name.len();
    let n_dims = u32::from_le_bytes(file[dims_at..dims_at + 4].try_into().unwrap()) as usize;
    let type_at = dims_at + 4 + 8 * n_dims;
    file[type_at..type_at + 4].copy_from_slice(&12u32.to_le_bytes());
    let err = match Gguf::from_vec(file) {
        Err(e) => e.to_string(),
        Ok(g) => Model::from_gguf(&g).err().expect("an unsupported type is an error").to_string(),
    };
    assert!(err.contains("ggml type 12"), "{err}");
}
