//! GGUF parser.
//!
//! The file is treated as hostile. Every count is checked against the bytes that remain before
//! anything is allocated, every offset and size is computed with checked arithmetic, and every
//! tensor is proven to lie inside the file before a reference to it can be obtained.
//!
//! Layout follows the specification in `ggml/docs/gguf.md`, versions 2 and 3, little-endian.
#![deny(clippy::indexing_slicing)]

use crate::mmap::Bytes;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

/// Longest metadata key accepted (the specification allows 65535 bytes).
pub const MAX_KEY_LEN: usize = 65_535;
/// Longest tensor name accepted (the specification allows 64 bytes).
pub const MAX_TENSOR_NAME_LEN: usize = 64;
/// Longest string value accepted.
pub const MAX_STRING_LEN: usize = 1 << 24;
/// Most dimensions a tensor may have.
pub const MAX_DIMS: usize = 4;
/// Deepest nesting of arrays accepted.
pub const MAX_ARRAY_DEPTH: usize = 3;
/// Largest header (everything before tensor data) accepted.
pub const MAX_HEADER_BYTES: usize = 256 << 20;
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_ALIGNMENT: u64 = 1 << 20;

/// Why a file was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufError {
    /// The operating system could not open or map the file.
    Io(String),
    /// The file does not start with the GGUF magic.
    BadMagic,
    /// The file is big-endian, which is not supported.
    BigEndian,
    /// The format version is not 2 or 3.
    UnsupportedVersion(u32),
    /// The file ends before a field is complete.
    Truncated {
        /// Byte offset where the read began.
        at: usize,
        /// What was being read.
        what: &'static str,
    },
    /// A field has a value the format does not allow.
    Invalid(String),
    /// A tensor or array is larger than the file can hold, or a size overflows.
    OutOfBounds(String),
    /// The file is valid but uses something this program does not implement.
    Unsupported(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "cannot read model file: {e}"),
            Self::BadMagic => f.write_str("not a GGUF file (bad magic)"),
            Self::BigEndian => f.write_str("big-endian GGUF files are not supported"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v} (need 2 or 3)"),
            Self::Truncated { at, what } => write!(f, "file truncated at byte {at} while reading {what}"),
            Self::Invalid(m) => write!(f, "invalid GGUF: {m}"),
            Self::OutOfBounds(m) => write!(f, "invalid GGUF: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl std::error::Error for GgufError {}

type Result<T> = std::result::Result<T, GgufError>;

/// Tensor element types this program can compute with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit float.
    F32,
    /// 16-bit float.
    F16,
    /// 4-bit blocks of 32 with an f16 scale.
    Q4_0,
    /// 4-bit blocks of 32 with an f16 scale and an f16 minimum.
    Q4_1,
    /// 8-bit blocks of 32 with an f16 scale.
    Q8_0,
}

impl DType {
    fn from_ggml(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            8 => Some(Self::Q8_0),
            _ => None,
        }
    }

    /// The `ggml_type` number used in files.
    pub fn ggml_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q8_0 => 8,
        }
    }

    /// Elements per block.
    pub fn block_len(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 => 32,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q8_0 => 34,
        }
    }

    /// Bytes in a row of `n` elements, or `None` if `n` is not a whole number of blocks.
    pub fn row_bytes(self, n: usize) -> Option<usize> {
        if !n.is_multiple_of(self.block_len()) {
            return None;
        }
        (n / self.block_len()).checked_mul(self.block_bytes())
    }

    /// Short name, as used by `llama.cpp`.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q8_0 => "Q8_0",
        }
    }
}

/// A metadata array. Scalar arrays are stored unboxed.
#[derive(Debug, Clone, PartialEq)]
pub enum Array {
    /// `uint8`
    U8(Vec<u8>),
    /// `int8`
    I8(Vec<i8>),
    /// `uint16`
    U16(Vec<u16>),
    /// `int16`
    I16(Vec<i16>),
    /// `uint32`
    U32(Vec<u32>),
    /// `int32`
    I32(Vec<i32>),
    /// `float32`
    F32(Vec<f32>),
    /// `bool`
    Bool(Vec<bool>),
    /// `string`
    Str(Vec<String>),
    /// `uint64`
    U64(Vec<u64>),
    /// `int64`
    I64(Vec<i64>),
    /// `float64`
    F64(Vec<f64>),
    /// Arrays of arrays.
    Nested(Vec<Array>),
}

impl Array {
    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Str(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::Nested(v) => v.len(),
        }
    }

    /// True if there are no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `uint8`
    U8(u8),
    /// `int8`
    I8(i8),
    /// `uint16`
    U16(u16),
    /// `int16`
    I16(i16),
    /// `uint32`
    U32(u32),
    /// `int32`
    I32(i32),
    /// `float32`
    F32(f32),
    /// `bool`
    Bool(bool),
    /// `string`
    Str(String),
    /// `array`
    Array(Array),
    /// `uint64`
    U64(u64),
    /// `int64`
    I64(i64),
    /// `float64`
    F64(f64),
}

impl Value {
    /// Any non-negative integer value as `u64`.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v.into()),
            Self::U16(v) => Some(v.into()),
            Self::U32(v) => Some(v.into()),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Any numeric value as `f32`.
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => self.as_u64().map(|v| v as f32),
        }
    }

    /// The string, if this is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The boolean, if this is one.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// The array, if this is one.
    pub fn as_array(&self) -> Option<&Array> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// One entry of the tensor table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor name, e.g. `blk.0.attn_q.weight`.
    pub name: String,
    /// Dimensions in GGUF order: `dims[0]` is the fastest-varying (the row length).
    pub dims: Vec<u64>,
    /// `ggml_type` number from the file.
    pub ggml_type: u32,
    /// The element type, when it is one this program implements.
    pub dtype: Option<DType>,
    /// Absolute byte offset of the data in the file.
    pub offset: usize,
    /// Size in bytes, known only when `dtype` is.
    pub size: Option<usize>,
}

impl TensorInfo {
    /// Total number of elements.
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

/// A parsed GGUF file together with its bytes.
#[derive(Debug)]
pub struct Gguf {
    bytes: Arc<Bytes>,
    /// Format version (2 or 3).
    pub version: u32,
    /// Data alignment in bytes.
    pub alignment: u64,
    /// Absolute offset where tensor data begins.
    pub data_start: usize,
    metadata: Vec<(String, Value)>,
    meta_index: HashMap<String, usize>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(GgufError::Truncated { at: self.pos, what })?;
        let s = self.buf.get(self.pos..end).ok_or(GgufError::Truncated { at: self.pos, what })?;
        self.pos = end;
        Ok(s)
    }

    fn array<const N: usize>(&mut self, what: &'static str) -> Result<[u8; N]> {
        let at = self.pos;
        let s = self.take(N, what)?;
        s.try_into().map_err(|_| GgufError::Truncated { at, what })
    }

    fn u8(&mut self, what: &'static str) -> Result<u8> {
        Ok(u8::from_le_bytes(self.array(what)?))
    }
    fn u16(&mut self, what: &'static str) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array(what)?))
    }
    fn u32(&mut self, what: &'static str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array(what)?))
    }
    fn u64(&mut self, what: &'static str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array(what)?))
    }

    fn len(&mut self, what: &'static str) -> Result<usize> {
        let n = self.u64(what)?;
        usize::try_from(n).map_err(|_| GgufError::OutOfBounds(format!("{what}: length {n} does not fit in memory")))
    }

    fn string(&mut self, max: usize, what: &'static str) -> Result<String> {
        let n = self.len(what)?;
        if n > max {
            return Err(GgufError::Invalid(format!("{what}: length {n} exceeds the limit of {max}")));
        }
        let at = self.pos;
        let raw = self.take(n, what)?;
        // Model files in the wild contain the odd invalid byte in token text; keep the file
        // loadable and make the damage visible rather than failing on it.
        match std::str::from_utf8(raw) {
            Ok(s) => Ok(s.to_owned()),
            Err(_) if what == "string value" => Ok(String::from_utf8_lossy(raw).into_owned()),
            Err(_) => Err(GgufError::Invalid(format!("{what} at byte {at} is not valid UTF-8"))),
        }
    }
}

fn read_scalars<T>(c: &mut Cursor<'_>, n: usize, size: usize, f: impl Fn(&[u8]) -> Option<T>) -> Result<Vec<T>> {
    let total = n.checked_mul(size).ok_or_else(|| GgufError::OutOfBounds("array size overflows".into()))?;
    if total > c.remaining() {
        return Err(GgufError::Truncated { at: c.pos, what: "array" });
    }
    let raw = c.take(total, "array")?;
    raw.chunks_exact(size).map(|ch| f(ch).ok_or(GgufError::Truncated { at: c.pos, what: "array element" })).collect()
}

fn read_array(c: &mut Cursor<'_>, depth: usize) -> Result<Array> {
    if depth >= MAX_ARRAY_DEPTH {
        return Err(GgufError::Invalid(format!("arrays nested deeper than {MAX_ARRAY_DEPTH}")));
    }
    let ty = c.u32("array element type")?;
    let n = c.len("array length")?;
    // Every element occupies at least one byte, so a count beyond the remaining bytes is a lie.
    // Rejecting it here keeps `Vec::with_capacity` below proportional to the file size.
    if n > c.remaining() {
        return Err(GgufError::OutOfBounds(format!(
            "array claims {n} elements but only {} bytes remain",
            c.remaining()
        )));
    }
    macro_rules! scalars {
        ($variant:ident, $t:ty, $size:expr) => {
            Array::$variant(read_scalars(c, n, $size, |b| Some(<$t>::from_le_bytes(b.try_into().ok()?)))?)
        };
    }
    Ok(match ty {
        0 => Array::U8(read_scalars(c, n, 1, |b| b.first().copied())?),
        1 => Array::I8(read_scalars(c, n, 1, |b| b.first().map(|&v| v as i8))?),
        2 => scalars!(U16, u16, 2),
        3 => scalars!(I16, i16, 2),
        4 => scalars!(U32, u32, 4),
        5 => scalars!(I32, i32, 4),
        6 => scalars!(F32, f32, 4),
        7 => Array::Bool(read_scalars(c, n, 1, |b| b.first().map(|&v| v != 0))?),
        8 => {
            if n.saturating_mul(8) > c.remaining() {
                return Err(GgufError::OutOfBounds("string array is longer than the file".into()));
            }
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(c.string(MAX_STRING_LEN, "string value")?);
            }
            Array::Str(v)
        }
        9 => {
            if n.saturating_mul(12) > c.remaining() {
                return Err(GgufError::OutOfBounds("nested array is longer than the file".into()));
            }
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(read_array(c, depth + 1)?);
            }
            Array::Nested(v)
        }
        10 => scalars!(U64, u64, 8),
        11 => scalars!(I64, i64, 8),
        12 => scalars!(F64, f64, 8),
        other => return Err(GgufError::Invalid(format!("unknown array element type {other}"))),
    })
}

fn read_value(c: &mut Cursor<'_>, ty: u32) -> Result<Value> {
    Ok(match ty {
        0 => Value::U8(c.u8("value")?),
        1 => Value::I8(c.u8("value")? as i8),
        2 => Value::U16(c.u16("value")?),
        3 => Value::I16(c.u16("value")? as i16),
        4 => Value::U32(c.u32("value")?),
        5 => Value::I32(c.u32("value")? as i32),
        6 => Value::F32(f32::from_bits(c.u32("value")?)),
        7 => match c.u8("bool")? {
            0 => Value::Bool(false),
            1 => Value::Bool(true),
            other => return Err(GgufError::Invalid(format!("bool value {other}"))),
        },
        8 => Value::Str(c.string(MAX_STRING_LEN, "string value")?),
        9 => Value::Array(read_array(c, 0)?),
        10 => Value::U64(c.u64("value")?),
        11 => Value::I64(c.u64("value")? as i64),
        12 => Value::F64(f64::from_bits(c.u64("value")?)),
        other => return Err(GgufError::Invalid(format!("unknown value type {other}"))),
    })
}

fn align_up(x: u64, a: u64) -> Option<u64> {
    x.checked_add(a - 1).map(|v| v / a * a)
}

impl Gguf {
    /// Maps and parses the file at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = Bytes::map(path).map_err(|e| GgufError::Io(e.to_string()))?;
        Self::parse(Arc::new(bytes))
    }

    /// Parses a file that is already in memory.
    pub fn from_vec(v: Vec<u8>) -> Result<Self> {
        Self::parse(Arc::new(Bytes::from_vec(v)))
    }

    /// Parses `bytes`, validating the header, the metadata and the tensor table.
    pub fn parse(bytes: Arc<Bytes>) -> Result<Self> {
        let buf = bytes.as_slice();
        let mut c = Cursor { buf, pos: 0 };
        let magic = c.array::<4>("magic")?;
        if &magic == b"FUGG" {
            return Err(GgufError::BigEndian);
        }
        if &magic != b"GGUF" {
            return Err(GgufError::BadMagic);
        }
        let version = c.u32("version")?;
        if version == u32::from_be(2) || version == u32::from_be(3) {
            return Err(GgufError::BigEndian);
        }
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let n_tensors = c.len("tensor count")?;
        let n_kv = c.len("metadata count")?;
        // A metadata entry is at least 8 (key length) + 4 (type) + 1 bytes; a tensor entry is at
        // least 8 + 4 + 4 + 8 + 8 bytes. Counts beyond what the file can hold are rejected
        // before any allocation.
        if n_kv.saturating_mul(13) > c.remaining() {
            return Err(GgufError::OutOfBounds(format!("{n_kv} metadata entries cannot fit in the file")));
        }
        if n_tensors.saturating_mul(32) > c.remaining() {
            return Err(GgufError::OutOfBounds(format!("{n_tensors} tensors cannot fit in the file")));
        }

        let mut metadata = Vec::with_capacity(n_kv);
        let mut meta_index = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = c.string(MAX_KEY_LEN, "metadata key")?;
            let ty = c.u32("metadata type")?;
            let value = read_value(&mut c, ty)?;
            if meta_index.insert(key.clone(), metadata.len()).is_some() {
                return Err(GgufError::Invalid(format!("duplicate metadata key {key:?}")));
            }
            metadata.push((key, value));
        }

        let alignment = match meta_index.get("general.alignment").and_then(|&i| metadata.get(i)) {
            None => DEFAULT_ALIGNMENT,
            Some((_, v)) => {
                v.as_u64().ok_or_else(|| GgufError::Invalid("general.alignment is not an integer".into()))?
            }
        };
        if alignment == 0 || alignment % 8 != 0 || alignment > MAX_ALIGNMENT {
            return Err(GgufError::Invalid(format!(
                "alignment {alignment} is not a multiple of 8 up to {MAX_ALIGNMENT}"
            )));
        }

        struct Raw {
            name: String,
            dims: Vec<u64>,
            ty: u32,
            rel_offset: u64,
        }
        let mut raw = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = c.string(MAX_TENSOR_NAME_LEN, "tensor name")?;
            let n_dims = c.u32("tensor dimension count")? as usize;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(GgufError::Invalid(format!("tensor {name:?} has {n_dims} dimensions")));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = c.u64("tensor dimension")?;
                if d == 0 {
                    return Err(GgufError::Invalid(format!("tensor {name:?} has a zero dimension")));
                }
                dims.push(d);
            }
            let ty = c.u32("tensor type")?;
            let rel_offset = c.u64("tensor offset")?;
            raw.push(Raw { name, dims, ty, rel_offset });
        }

        if c.pos > MAX_HEADER_BYTES {
            return Err(GgufError::OutOfBounds(format!("header of {} bytes exceeds the limit", c.pos)));
        }
        let data_start = align_up(c.pos as u64, alignment)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| GgufError::OutOfBounds("data offset overflows".into()))?;
        let data_len = buf.len().saturating_sub(data_start);

        let mut tensors = Vec::with_capacity(raw.len());
        let mut tensor_index = HashMap::with_capacity(raw.len());
        for r in raw {
            let n_elements = r
                .dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| GgufError::OutOfBounds(format!("tensor {:?} has too many elements", r.name)))?;
            let dtype = DType::from_ggml(r.ty);
            let size = match dtype {
                None => None,
                Some(dt) => {
                    let row = r.dims.first().copied().unwrap_or(0);
                    let row = usize::try_from(row).map_err(|_| GgufError::OutOfBounds("row length".into()))?;
                    if dt.row_bytes(row).is_none() {
                        return Err(GgufError::Invalid(format!(
                            "tensor {:?}: row length {row} is not a multiple of the {} block size {}",
                            r.name,
                            dt.name(),
                            dt.block_len()
                        )));
                    }
                    let blocks = n_elements / dt.block_len() as u64;
                    let bytes = blocks
                        .checked_mul(dt.block_bytes() as u64)
                        .and_then(|b| usize::try_from(b).ok())
                        .ok_or_else(|| GgufError::OutOfBounds(format!("tensor {:?} is too large", r.name)))?;
                    Some(bytes)
                }
            };
            if r.rel_offset % alignment != 0 {
                return Err(GgufError::Invalid(format!(
                    "tensor {:?} offset {} is not aligned to {alignment}",
                    r.name, r.rel_offset
                )));
            }
            let rel = usize::try_from(r.rel_offset).map_err(|_| GgufError::OutOfBounds("tensor offset".into()))?;
            if let Some(size) = size {
                let end = rel.checked_add(size).ok_or_else(|| {
                    GgufError::OutOfBounds(format!("tensor {:?} ends past the address space", r.name))
                })?;
                if end > data_len {
                    return Err(GgufError::OutOfBounds(format!(
                        "tensor {:?} needs bytes {rel}..{end} of the data section but the file has {data_len}",
                        r.name
                    )));
                }
            } else if rel > data_len {
                return Err(GgufError::OutOfBounds(format!("tensor {:?} starts after the end of the file", r.name)));
            }
            if tensor_index.insert(r.name.clone(), tensors.len()).is_some() {
                return Err(GgufError::Invalid(format!("duplicate tensor name {:?}", r.name)));
            }
            tensors.push(TensorInfo {
                name: r.name,
                dims: r.dims,
                ggml_type: r.ty,
                dtype,
                offset: data_start + rel,
                size,
            });
        }

        Ok(Self { bytes, version, alignment, data_start, metadata, meta_index, tensors, tensor_index })
    }

    /// Every metadata entry in file order.
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    /// Looks up a metadata value.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta_index.get(key).and_then(|&i| self.metadata.get(i)).map(|(_, v)| v)
    }

    /// The tensor table in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Looks up a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).and_then(|&i| self.tensors.get(i))
    }

    /// The bytes of a tensor. Fails for element types this program does not implement.
    pub fn tensor_bytes(&self, t: &TensorInfo) -> Result<&[u8]> {
        let size = t
            .size
            .ok_or_else(|| GgufError::Unsupported(format!("tensor {:?} has ggml type {}", t.name, t.ggml_type)))?;
        let end = t.offset.checked_add(size).ok_or_else(|| GgufError::OutOfBounds("tensor end".into()))?;
        self.bytes.as_slice().get(t.offset..end).ok_or_else(|| GgufError::OutOfBounds(format!("tensor {:?}", t.name)))
    }

    /// Shared handle on the underlying bytes.
    pub fn bytes(&self) -> &Arc<Bytes> {
        &self.bytes
    }

    /// Size of the whole file in bytes.
    pub fn file_len(&self) -> usize {
        self.bytes.as_slice().len()
    }
}

/// Serialises a GGUF file. Used by the tiny-model generator and by tests.
pub mod writer {
    use super::{Array, DType, Value};

    /// A tensor to write: `dims` in GGUF order and the raw bytes in `dtype`'s layout.
    #[derive(Debug, Clone)]
    pub struct Tensor {
        /// Name.
        pub name: String,
        /// Dimensions, row length first.
        pub dims: Vec<u64>,
        /// Element type.
        pub dtype: DType,
        /// Encoded data.
        pub data: Vec<u8>,
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn put_array(out: &mut Vec<u8>, a: &Array) {
        macro_rules! scalars {
            ($ty:expr, $v:expr) => {{
                out.extend_from_slice(&($ty as u32).to_le_bytes());
                out.extend_from_slice(&($v.len() as u64).to_le_bytes());
                for x in $v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }};
        }
        match a {
            Array::U8(v) => scalars!(0, v),
            Array::I8(v) => scalars!(1, v),
            Array::U16(v) => scalars!(2, v),
            Array::I16(v) => scalars!(3, v),
            Array::U32(v) => scalars!(4, v),
            Array::I32(v) => scalars!(5, v),
            Array::F32(v) => scalars!(6, v),
            Array::Bool(v) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                out.extend(v.iter().map(|&b| u8::from(b)));
            }
            Array::Str(v) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for s in v {
                    put_str(out, s);
                }
            }
            Array::U64(v) => scalars!(10, v),
            Array::I64(v) => scalars!(11, v),
            Array::F64(v) => scalars!(12, v),
            Array::Nested(v) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for a in v {
                    put_array(out, a);
                }
            }
        }
    }

    fn put_value(out: &mut Vec<u8>, v: &Value) {
        let (ty, bytes): (u32, Vec<u8>) = match v {
            Value::U8(x) => (0, x.to_le_bytes().to_vec()),
            Value::I8(x) => (1, x.to_le_bytes().to_vec()),
            Value::U16(x) => (2, x.to_le_bytes().to_vec()),
            Value::I16(x) => (3, x.to_le_bytes().to_vec()),
            Value::U32(x) => (4, x.to_le_bytes().to_vec()),
            Value::I32(x) => (5, x.to_le_bytes().to_vec()),
            Value::F32(x) => (6, x.to_le_bytes().to_vec()),
            Value::Bool(x) => (7, vec![u8::from(*x)]),
            Value::U64(x) => (10, x.to_le_bytes().to_vec()),
            Value::I64(x) => (11, x.to_le_bytes().to_vec()),
            Value::F64(x) => (12, x.to_le_bytes().to_vec()),
            Value::Str(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                put_str(out, s);
                return;
            }
            Value::Array(a) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                put_array(out, a);
                return;
            }
        };
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&bytes);
    }

    /// Builds a version 3 file with 32-byte alignment.
    pub fn build(metadata: &[(String, Value)], tensors: &[Tensor]) -> Vec<u8> {
        const ALIGN: usize = 32;
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (k, v) in metadata {
            put_str(&mut out, k);
            put_value(&mut out, v);
        }
        let mut offset = 0usize;
        for t in tensors {
            put_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.dtype.ggml_id().to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = (offset + t.data.len()).div_ceil(ALIGN) * ALIGN;
        }
        out.resize(out.len().div_ceil(ALIGN) * ALIGN, 0);
        for t in tensors {
            out.extend_from_slice(&t.data);
            out.resize(out.len().div_ceil(ALIGN) * ALIGN, 0);
        }
        out
    }
}
