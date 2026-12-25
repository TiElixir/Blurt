//! The Qwen2 forward pass. Model state (KV cache and position) lives here, apart from the weights,
//! so a rebuild after a precision change reuses every buffer: `reset` and `forward` again.
use crate::cuda::{self, check, DevBuf, Pinned, Stream, Weight};
use crate::weights::Weights;
use anyhow::{ensure, Result};
use rrq::Config;

/// Most tokens in one prefill pass; longer inputs are split. Bounds the activation buffers.
pub const MAX_CHUNK: usize = 1024;

/// What to run and how much to reserve for it.
#[derive(Clone, Copy)]
pub struct Sizes {
    /// KV capacity in tokens.
    pub ctx: usize,
    /// Most positions whose logits are wanted at once.
    pub logit_rows: usize,
}

struct LayerCache {
    keys: DevBuf,   // [position][kv_heads * head_dim], float32
    values: DevBuf,
}

pub struct State {
    pub sizes: Sizes,
    /// Tokens in the KV cache.
    pub len: usize,
    chunk: usize,
    kv: Vec<LayerCache>,
    cos: DevBuf,
    sin: DevBuf,
    ids: DevBuf,
    host_ids: Pinned,
    h: DevBuf,      // [chunk][hidden]: the residual stream
    norm: DevBuf,
    query: DevBuf,
    attn: DevBuf,
    proj: DevBuf,
    gate: DevBuf,   // [chunk][intermediate]
    up: DevBuf,
    logits: DevBuf, // [logit_rows][vocab]
    best: DevBuf,
    host: Pinned,   // the sampled key, or one row of logits
    pub stream: Stream,
    /// When set, the residual stream is copied to the host after these layers (0 = the embedding).
    pub capture: Vec<usize>,
    pub captured: Vec<(usize, Vec<f32>)>,
}

impl State {
    fn chunk_for(ctx: usize) -> usize {
        ctx.min(MAX_CHUNK)
    }

    /// Device bytes that `new` will allocate.
    pub fn bytes(c: &Config, s: Sizes) -> usize {
        let head_dim = c.hidden_size / c.num_attention_heads;
        let kv = 2 * c.num_hidden_layers * s.ctx * c.num_key_value_heads * head_dim * 4;
        let scratch = Self::chunk_for(s.ctx) * (5 * c.hidden_size + 2 * c.intermediate_size) * 4;
        kv + scratch + s.logit_rows * c.vocab_size * 4 + s.ctx * (head_dim * 4 + 4)
    }

    pub fn new(c: &Config, sizes: Sizes) -> Result<Self> {
        let Sizes { ctx, logit_rows } = sizes;
        ensure!(ctx > 0 && ctx <= c.max_position_embeddings, "--ctx must be 1..={}", c.max_position_embeddings);
        let head_dim = c.hidden_size / c.num_attention_heads;
        ensure!(head_dim == 64 || head_dim == 128, "head dimension {head_dim} is not supported");
        let chunk = Self::chunk_for(ctx);
        let row = |n: usize| DevBuf::new(chunk * n * 4);
        let kv_bytes = ctx * c.num_key_value_heads * head_dim * 4;
        let kv = (0..c.num_hidden_layers)
            .map(|_| Ok(LayerCache { keys: DevBuf::new(kv_bytes)?, values: DevBuf::new(kv_bytes)? }))
            .collect::<Result<_>>()?;

        // Rotary tables, computed in float32 the way the reference implementation does.
        let half = head_dim / 2;
        let inverse: Vec<f32> =
            (0..half).map(|i| 1.0 / (c.rope_theta as f32).powf((2 * i) as f32 / head_dim as f32)).collect();
        let mut cos = Vec::with_capacity(ctx * half);
        let mut sin = Vec::with_capacity(ctx * half);
        for p in 0..ctx {
            for &f in &inverse {
                let angle = p as f32 * f;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }

        Ok(Self {
            sizes,
            len: 0,
            chunk,
            kv,
            cos: DevBuf::from_slice(&cos)?,
            sin: DevBuf::from_slice(&sin)?,
            ids: DevBuf::new(ctx * 4)?,
            host_ids: Pinned::new(ctx * 4)?,
            h: row(c.hidden_size)?,
            norm: row(c.hidden_size)?,
            query: row(c.hidden_size)?,
            attn: row(c.hidden_size)?,
            proj: row(c.hidden_size)?,
            gate: row(c.intermediate_size)?,
            up: row(c.intermediate_size)?,
            logits: DevBuf::new(logit_rows * c.vocab_size * 4)?,
            best: DevBuf::new(8)?,
            host: Pinned::new(c.vocab_size * 4)?,
            stream: Stream::new()?,
            capture: Vec::new(),
            captured: Vec::new(),
        })
    }

    /// Forgets the cache; the next `forward` starts at position 0.
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// y = W x for `t` rows of x, for each (W, y): the one-token kernel does them in one launch, the
    /// tiled one in turn.
    fn linear<const N: usize>(&self, x: u64, out: [(&Weight, u64); N], t: usize) -> Result<()> {
        let s = self.stream.raw();
        // SAFETY: the buffers hold t rows of the matrices' dimensions; `empty` and `load` set those.
        if t == 1 {
            let weights = out.map(|(w, _)| w as *const Weight);
            let outputs = out.map(|(_, y)| y);
            check(unsafe { cuda::di_gemv(weights.as_ptr(), outputs.as_ptr(), N as i32, x, s) })
        } else {
            out.iter().try_for_each(|&(w, y)| check(unsafe { cuda::di_gemm(w, x, y, t as i32, s) }))
        }
    }

    /// Queues the transformer over `tokens` and appends them to the KV cache. Returns how many
    /// rows of hidden state (the last pass's tokens) `queue_logits` can now read.
    pub fn forward(&mut self, w: &Weights, tokens: &[u32]) -> Result<usize> {
        ensure!(!tokens.is_empty(), "no tokens");
        ensure!(
            self.len + tokens.len() <= self.sizes.ctx,
            "{} tokens do not fit: the context holds {} (see --ctx)",
            self.len + tokens.len(),
            self.sizes.ctx
        );
        let vocab = w.config.vocab_size as u32;
        ensure!(tokens.iter().all(|&t| t < vocab), "a token id is outside the vocabulary");
        let mut rest = tokens;
        let mut rows = 0;
        while !rest.is_empty() {
            // Keep the last pass big enough to hold every row whose logits are wanted.
            let keep = self.sizes.logit_rows.min(self.chunk);
            rows = if rest.len() <= self.chunk {
                rest.len()
            } else {
                self.chunk.min((rest.len() - keep).max(1))
            };
            let (now, later) = rest.split_at(rows);
            self.pass(w, now)?;
            rest = later;
        }
        Ok(rows)
    }

    fn pass(&mut self, w: &Weights, tokens: &[u32]) -> Result<()> {
        let c = &w.config;
        let (t, start) = (tokens.len(), self.len);
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let (heads, kv_heads) = (c.num_attention_heads as i32, c.num_key_value_heads as i32);
        let head_dim = (hidden / c.num_attention_heads) as i32;
        let kv_row = c.num_key_value_heads * head_dim as usize * 4;
        let eps = c.rms_norm_eps as f32;
        let (ti, h) = (t as i32, hidden as i32);
        let s = self.stream.raw();

        // Indexed by position, so no upload of this `forward` overwrites an earlier one.
        self.host_ids.view_mut::<u32>(start + t)[start..].copy_from_slice(tokens);
        self.stream.upload(self.ids.at(start * 4), &self.host_ids.as_slice()[start * 4..(start + t) * 4])?;
        // SAFETY (all kernel calls below): every buffer holds `chunk` rows and t <= chunk.
        check(unsafe { cuda::di_embed(&w.embed, self.ids.at(start * 4), ti, self.h.ptr(), s) })?;
        self.grab(0, t, hidden)?;

        // The residual update of the previous half layer, applied by the next norm.
        let mut pending = 0;
        for (i, layer) in w.layers.iter().enumerate() {
            let norm = self.norm.ptr();
            check(unsafe { cuda::di_rmsnorm(self.h.ptr(), pending, layer.input_norm, norm, ti, h, eps, s) })?;
            if pending != 0 {
                self.grab(i, t, hidden)?;
            }
            let (h_in, kv) = (self.h.ptr(), &self.kv[i]);
            let (keys, values) = (kv.keys.at(start * kv_row), kv.values.at(start * kv_row));
            let query = self.query.ptr();
            self.linear(norm, [(&layer.q, query), (&layer.k, keys), (&layer.v, values)], t)?;
            let (cos, sin) = (self.cos.ptr(), self.sin.ptr());
            check(unsafe {
                cuda::di_rope(query, keys, cos, sin, start as i32, ti, heads, kv_heads, head_dim, s)
            })?;
            check(unsafe {
                cuda::di_attention(query, kv.keys.ptr(), kv.values.ptr(), self.attn.ptr(), start as i32, ti, heads,
                                   kv_heads, head_dim, s)
            })?;
            self.linear(self.attn.ptr(), [(&layer.o, self.proj.ptr())], t)?;

            check(unsafe { cuda::di_rmsnorm(h_in, self.proj.ptr(), layer.post_norm, norm, ti, h, eps, s) })?;
            self.linear(norm, [(&layer.gate, self.gate.ptr()), (&layer.up, self.up.ptr())], t)?;
            check(unsafe { cuda::di_silu_mul(self.gate.ptr(), self.up.ptr(), (t * inter) as i64, s) })?;
            self.linear(self.up.ptr(), [(&layer.down, self.proj.ptr())], t)?;
            pending = self.proj.ptr();
            self.stream.flush();
        }
        check(unsafe { cuda::di_add(self.h.ptr(), pending, (t * hidden) as i64, s) })?;
        self.grab(w.layers.len(), t, hidden)?;
        self.len += t;
        Ok(())
    }

    fn grab(&mut self, at: usize, t: usize, hidden: usize) -> Result<()> {
        if self.capture.contains(&at) {
            self.stream.sync()?;
            self.captured.push((at, self.h.download(0, t * hidden)?));
        }
        Ok(())
    }

    /// Queues the final norm and head for `n` rows of the last pass, starting at `first`.
    pub fn queue_logits(&mut self, w: &Weights, first: usize, n: usize) -> Result<()> {
        ensure!(n >= 1 && n <= self.sizes.logit_rows && first + n <= self.chunk, "logit rows out of range");
        let hidden = w.config.hidden_size;
        let (from, eps) = (self.h.at(first * hidden * 4), w.config.rms_norm_eps as f32);
        let s = self.stream.raw();
        // SAFETY: n rows of hidden state start at `from`, and `logits` holds n rows.
        check(unsafe { cuda::di_rmsnorm(from, 0, w.norm, self.norm.ptr(), n as i32, hidden as i32, eps, s) })?;
        self.linear(self.norm.ptr(), [(&w.head(), self.logits.ptr())], n)
    }

    /// Argmax of logit row `row`, chosen on the GPU. Synchronises.
    pub fn argmax(&mut self, w: &Weights, row: usize) -> Result<u32> {
        let vocab = w.config.vocab_size;
        ensure!(row < self.sizes.logit_rows, "logit row out of range");
        // SAFETY: the row lies inside `logits`, and `best` holds one u64.
        check(unsafe { cuda::di_argmax(self.logits.at(row * vocab * 4), vocab as i32, self.best.ptr(), self.stream.raw()) })?;
        self.stream.download(&mut self.host, self.best.ptr(), 8)?;
        self.stream.sync()?;
        Ok(0xffff_ffff - self.host.view::<u64>(1)[0] as u32)
    }

    /// Logit row `row` on the host. Synchronises.
    pub fn logits(&mut self, w: &Weights, row: usize) -> Result<&[f32]> {
        let vocab = w.config.vocab_size;
        ensure!(row < self.sizes.logit_rows, "logit row out of range");
        self.stream.download(&mut self.host, self.logits.at(row * vocab * 4), vocab * 4)?;
        self.stream.sync()?;
        Ok(self.host.view::<f32>(vocab))
    }
}
