//! Reads .rrq files (docs/FORMAT.md) and the original safetensors files. Windows only.
//!
//! [`Rrq::open`] reads and validates the header. [`Reader`] streams one byte range of one file into
//! page-aligned buffers lent by the caller, so that disk reads and GPU uploads can overlap.

mod header;
mod reader;

pub use header::{
    Blobs, Config, Kind, Rrq, SourceFile, SourceRange, Sources, Span, Stage, Tensor, ALIGN, BLOB_ALIGN, STAGES, VERSION,
};
pub use reader::{
    AlignedBuf, Chunk, ChunkBuf, Mode, ReadOptions, Reader, Stats, Throttle, DEFAULT_CHUNK_SIZE, DEFAULT_QUEUE_DEPTH,
};
