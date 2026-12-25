# The `.rrq` staged weight file, version 1

One file holds a Qwen2 model as three precision stages. An engine reads stage 0, runs at 2-bit, and reads stages 1 and
2 in the background to reach 4-bit and 8-bit. The 16-bit weights are not copied into the file: the header says where to
find them in the original safetensors files.

Conventions: every integer and every bf16 value is little-endian; matrices are row-major; `[rows, cols]` is
`[out_features, in_features]` for linear weights and `[vocab_size, hidden_size]` for the embedding and head; offsets and
lengths are in bytes.

## 1. File layout

```
0                  preamble (24 bytes), JSON, zero padding     header_len bytes
header_len         stage 0                                      stages[0].length bytes
                   stage 1                                      stages[1].length bytes
                   stage 2                                      stages[2].length bytes, ends the file
```

`header_len` and every stage offset and length are multiples of `alignment` (4096). The stages are contiguous:
`stages[0].offset == header_len`, `stages[s+1].offset == stages[s].offset + stages[s].length`, and the file size is
`stages[2].offset + stages[2].length`.

## 2. Preamble

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 8 | bytes | magic `52 52 51 46 49 4C 45 00` (`"RRQFILE\0"`) |
| 8 | 4 | u32 | format version, 1 |
| 12 | 4 | u32 | `json_len`, length of the JSON in bytes, without padding |
| 16 | 8 | u64 | `header_len`, preamble + JSON + padding |

The JSON is UTF-8 and starts at byte 24. The bytes from `24 + json_len` to `header_len` are zero. A reader rejects a
wrong magic, a version it does not know, and a file whose size does not match section 1.

## 3. JSON header

```
{
  "model": "Qwen2.5-7B-Instruct",
  "quantiser": "learned",            // or "plain": which rounding made the codes; decoding is the same
  "group_size": 64,                  // weights in a row that share one scale
  "alignment": 4096,
  "blob_alignment": 256,
  "levels": {"linear": [4, 4, 16], "embed": [16, null, 16]},     // per file stage; null: nothing stored
  "config": {
    "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size",
    "vocab_size", "rope_theta", "rms_norm_eps", "tie_word_embeddings", "max_position_embeddings",
    "hidden_act",
    "eos_token_ids": [151645, 151643]                            // always a list
  },
  "stages":  [{"offset", "length", "sha256"}, x3],               // offset from the start of the file
  "sources": [{"name", "size", "sha256"}, ...],                  // the 16-bit safetensors files
  "tensors": [ ... ]                                             // in execution order
}
```

Each entry of `tensors`:

```
{
  "name": "model.layers.0.self_attn.q_proj.weight",              // the name in the safetensors files
  "kind": "linear",                                              // "linear", "embed" or "plain"
  "shape": [3584, 3584],                                         // one number for a norm or bias
  "source": {"file": 0, "offset": 123456, "length": 25690112},   // index into sources; offset from file start
  "stages": [ stage 0 entry, stage 1 entry, stage 2 entry ]      // null where the stage holds nothing
}
```

A stage entry is `{"codes": [offset, length], "scales": [offset, length]}` for quantised tensors and
`{"data": [offset, length]}` for plain ones. **These offsets are relative to the start of the stage**, not of the file.

| Kind | Which tensors | Stage 0 | Stage 1 | Stage 2 |
|---|---|---|---|---|
| `linear` | names ending `proj.weight` | 2-bit base codes and scales | 2-bit residual | 4-bit residual |
| `embed` | `model.embed_tokens.weight`, `lm_head.weight` | 4-bit base codes and scales | `null` | 4-bit residual |
| `plain` | norms and biases | the original bf16 | `null` | `null` |

`model_dim = hidden_size`, `head_dim = hidden_size / num_attention_heads`, and only `q_proj`, `k_proj` and `v_proj`
have biases. When `tie_word_embeddings` is true there is no `lm_head.weight` entry: the head is the embedding matrix,
at the same precision.

### Execution order

```
model.embed_tokens.weight
for i in 0 .. num_hidden_layers-1, each prefixed model.layers.i. :
    input_layernorm.weight
    self_attn.q_proj.weight   self_attn.q_proj.bias
    self_attn.k_proj.weight   self_attn.k_proj.bias
    self_attn.v_proj.weight   self_attn.v_proj.bias
    self_attn.o_proj.weight
    post_attention_layernorm.weight
    mlp.gate_proj.weight   mlp.up_proj.weight   mlp.down_proj.weight
model.norm.weight
lm_head.weight                                    (untied models only)
```

`tensors` is in this order, and so are the blobs inside each stage.

## 4. Blobs

Within a stage the blobs follow execution order, codes before scales for each tensor. Each blob starts at the next
multiple of 256 bytes from the stage start. Gaps, and the tail up to the stage length, are zero.

**Codes** are unsigned integers `0 .. L-1`, where `L` is the number of levels of that stage (`levels` above), taken row
by row and packed with the first code in the lowest bits:

- 2-bit (`L = 4`): 4 codes per byte, `byte = c0 | c1 << 2 | c2 << 4 | c3 << 6`. Length `rows * cols / 4`.
- 4-bit (`L = 16`): 2 codes per byte, `byte = c0 | c1 << 4`. Length `rows * cols / 2`.

Rows are not padded: `cols` is a multiple of `group_size`, so every group and every row starts on a byte boundary.

**Scales** are bf16, `[rows][cols / group_size]`, row-major. Length `rows * cols / group_size * 2`. Each stage has its
own scales. The weight at `(row, col)` uses element `row * (cols / group_size) + col / group_size`.

**Plain data** is the tensor's bf16 bytes exactly as in the source file.

## 5. Reconstruction

Every stage is mid-rise: its levels are symmetric about zero and zero is not one of them.

```
level_k = code_k - (L_k - 1) / 2            L = 4:  -1.5 -0.5 0.5 1.5        L = 16:  -7.5 .. 7.5
w = 0.0f
for k in the stages of the operating point, ascending:
    w = w + level_k * float32(scale_k[row][col / group_size])
```

All arithmetic is IEEE float32, in that order. Each product is exact; the additions round, so do not reorder them or
fuse them into one multiply. A bf16 value `b` (as u16) is the float32 with bit pattern `uint32(b) << 16`.

| Operating point | `linear` file stages | `embed` file stages |
|---|---|---|
| 2-bit | 0 | 0 (4-bit values: there is no 2-bit embedding) |
| 4-bit | 0, 1 | 0 |
| 8-bit | 0, 1, 2 | 0, 2 |

Plain tensors are 16-bit at every operating point. Where bf16 weights are wanted (as in `python/progq/dequant.cu`),
convert the final sum once, rounding to nearest, ties to even: with `u` the float32 bits,
`(u + 0x7fff + ((u >> 16) & 1)) >> 16`.

## 6. The 16-bit weights

`sources[i].name` is a bare file name inside the model directory, which the engine is given; the file holds no paths.
`source.offset` is absolute within that file (safetensors preamble already added), `source.length` is
`2 * product(shape)`, and the bytes are bf16. Check `size`, and `sha256` if the cost is acceptable, before trusting the
offsets.

## 7. Checksums

`stages[s].sha256` is the lower-case hex SHA-256 of the whole region `[offset, offset + length)`, padding included, so
it can be computed on the buffer as it is read. `sources[i].sha256` covers the whole source file. There is no checksum
over the header itself; a reader should check that every blob lies inside its stage.

## 8. Reading with `FILE_FLAG_NO_BUFFERING`

- Read 4096 bytes at offset 0, take `header_len` from the preamble, then read `header_len` bytes.
- Buffers must be sector aligned (`VirtualAlloc` gives that). Stage offsets and lengths already are.
- Stages are gigabytes and one `ReadFile` call takes a 32-bit length, so read a stage in chunks that are
  multiples of 4096.
- Source files are not aligned. For a tensor, read from `offset` rounded down to 4096 to `offset + length` rounded up,
  and skip the lead-in. The last read of a file returns fewer bytes than asked; that is not an error.
- Blob offsets are multiples of 256 from a 4096-aligned buffer start, so bf16 scales can be used in place.

## 9. Worked example

A linear tensor with `group_size = 64`, `shape = [1, 64]`; follow its first four weights (`col / 64 = 0` for all).

| Weight | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| stage 0 code | 3 | 0 | 2 | 1 |
| stage 1 code | 1 | 2 | 2 | 0 |
| stage 2 code | 9 | 3 | 15 | 0 |

On disk, where `S0`, `S1`, `S2` are the stage offsets and `c`, `s` the tensor's codes and scales offsets from its
stage entries:

| Where | Bytes | Meaning |
|---|---|---|
| `S0 + c0` | `63` | `3 \| 0<<2 \| 2<<4 \| 1<<6 = 0x63`, first of 16 bytes |
| `S0 + s0` | `80 3C` | bf16 `0x3C80` = 2^-6 |
| `S1 + c1` | `29` | `1 \| 2<<2 \| 2<<4 \| 0<<6 = 0x29`, first of 16 bytes |
| `S1 + s1` | `80 3B` | bf16 `0x3B80` = 2^-8 |
| `S2 + c2` | `39 0F` | `9 \| 3<<4 = 0x39`, `15 \| 0<<4 = 0x0F`, first of 32 bytes |
| `S2 + s2` | `80 39` | bf16 `0x3980` = 2^-12 |

| Weight | 2-bit | 4-bit | 8-bit |
|---|---|---|---|
| 0 | `1.5 / 2^6` = 0.0234375 | `- 0.5 / 2^8` = 0.021484375 | `+ 1.5 / 2^12` = 0.0218505859375 |
| 1 | `-1.5 / 2^6` = -0.0234375 | `+ 0.5 / 2^8` = -0.021484375 | `- 4.5 / 2^12` = -0.0225830078125 |
| 2 | `0.5 / 2^6` = 0.0078125 | `+ 0.5 / 2^8` = 0.009765625 | `+ 7.5 / 2^12` = 0.0115966796875 |
| 3 | `-0.5 / 2^6` = -0.0078125 | `- 1.5 / 2^8` = -0.013671875 | `- 7.5 / 2^12` = -0.0155029296875 |

## 10. Reference implementation

`python/progq/rrqfile.py` writes and reads the format; `python/progq/quant.py` defines the quantiser.
`python python/convert.py --model NAME` converts and `--verify` checks a file against its codes and source model.
