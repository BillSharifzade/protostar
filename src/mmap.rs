//! Read-only access to model bytes: a memory map of a file, or an in-memory buffer.
//!
//! This is the only place where the process maps a file. Everything else sees a `&[u8]`.

use std::fs::File;
use std::io;
use std::path::Path;

/// The bytes of a model file.
#[derive(Debug)]
pub struct Bytes {
    inner: Inner,
}

#[derive(Debug)]
enum Inner {
    Mapped(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Bytes {
    /// Maps `path` read-only.
    ///
    /// The file must not be truncated or modified by another process while the map is alive.
    /// A truncated file turns later reads into `SIGBUS`; this is the usual price of `mmap`.
    pub fn map(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        if file.metadata()?.len() == 0 {
            return Ok(Self::from_vec(Vec::new()));
        }
        // SAFETY: the mapping is read-only and private. The only way it can be invalidated is
        // another process shrinking the file, which the documentation above rules out; no Rust
        // aliasing rule is involved because nothing in this process writes to the file.
        #[allow(unsafe_code)]
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self { inner: Inner::Mapped(map) })
    }

    /// Wraps a buffer that is already in memory.
    pub fn from_vec(v: Vec<u8>) -> Self {
        Self { inner: Inner::Owned(v) }
    }

    /// The whole file.
    pub fn as_slice(&self) -> &[u8] {
        match &self.inner {
            Inner::Mapped(m) => m,
            Inner::Owned(v) => v,
        }
    }
}
