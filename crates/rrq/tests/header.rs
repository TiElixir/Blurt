//! Tiny synthetic .rrq files: a valid one, and copies of it with one thing wrong.
use std::path::{Path, PathBuf};

use rrq::{Blobs, Kind, Rrq, Sources};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const H: usize = 64;
const INTER: usize = 128;
const VOCAB: usize = 8;
const HEADER_LEN: usize = 8192;
const SOURCE: &str = "model.safetensors";

fn hex(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

fn tensors() -> Vec<(String, &'static str, Vec<usize>)> {
    let kv = H / 2;
    let mut out = vec![("model.embed_tokens.weight".to_owned(), "embed", vec![VOCAB, H])];
    let layer: [(&str, &str, Vec<usize>); 12] = [
        ("input_layernorm.weight", "plain", vec![H]),
        ("self_attn.q_proj.weight", "linear", vec![H, H]),
        ("self_attn.q_proj.bias", "plain", vec![H]),
        ("self_attn.k_proj.weight", "linear", vec![kv, H]),
        ("self_attn.k_proj.bias", "plain", vec![kv]),
        ("self_attn.v_proj.weight", "linear", vec![kv, H]),
        ("self_attn.v_proj.bias", "plain", vec![kv]),
        ("self_attn.o_proj.weight", "linear", vec![H, H]),
        ("post_attention_layernorm.weight", "plain", vec![H]),
        ("mlp.gate_proj.weight", "linear", vec![INTER, H]),
        ("mlp.up_proj.weight", "linear", vec![INTER, H]),
        ("mlp.down_proj.weight", "linear", vec![H, INTER]),
    ];
    out.extend(layer.into_iter().map(|(n, k, s)| (format!("model.layers.0.{n}"), k, s)));
    out.push(("model.norm.weight".to_owned(), "plain", vec![H]));
    out.push(("lm_head.weight".to_owned(), "embed", vec![VOCAB, H]));
    out
}

/// The JSON header and the three stages of a valid file.
fn build() -> (Value, Vec<Vec<u8>>) {
    let mut stages = vec![Vec::<u8>::new(); 3];
    let mut entries = Vec::new();
    let mut source_at = 100usize;
    for (name, kind, shape) in tensors() {
        let count: usize = shape.iter().product();
        let blob = |stage: &mut Vec<u8>, len: usize| {
            let at = stage.len().next_multiple_of(256);
            stage.resize(at, 0);
            stage.extend((0..len).map(|i| (i % 251) as u8 + 1));
            json!([at, len])
        };
        let mut parts = vec![Value::Null; 3];
        for (s, stage) in stages.iter_mut().enumerate() {
            let bits = match (kind, s) {
                ("linear", 0 | 1) => 2,
                ("linear", _) | ("embed", 0 | 2) => 4,
                ("plain", 0) => {
                    parts[s] = json!({"data": blob(stage, 2 * count)});
                    continue;
                }
                _ => continue,
            };
            let codes = blob(stage, count * bits / 8);
            let scales = blob(stage, count / 64 * 2);
            parts[s] = json!({"codes": codes, "scales": scales});
        }
        entries.push(json!({"name": name, "kind": kind, "shape": shape,
            "source": {"file": 0, "offset": source_at, "length": 2 * count}, "stages": parts}));
        source_at += 2 * count;
    }
    let mut at = HEADER_LEN;
    let mut table = Vec::new();
    for stage in &mut stages {
        stage.resize(stage.len().next_multiple_of(4096), 0);
        table.push(json!({"offset": at, "length": stage.len(), "sha256": hex(stage)}));
        at += stage.len();
    }
    let header = json!({
        "model": "tiny", "quantiser": "plain", "group_size": 64, "alignment": 4096, "blob_alignment": 256,
        "levels": {"linear": [4, 4, 16], "embed": [16, null, 16]},
        "config": {"hidden_size": H, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
            "intermediate_size": INTER, "vocab_size": VOCAB, "rope_theta": 1000000.0, "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false, "max_position_embeddings": 32, "hidden_act": "silu",
            "eos_token_ids": [3, 4]},
        "stages": table,
        "sources": [{"name": SOURCE, "size": source_at, "sha256": "0".repeat(64)}],
        "tensors": entries,
    });
    (header, stages)
}

fn assemble(header: &Value, stages: &[Vec<u8>]) -> Vec<u8> {
    let text = serde_json::to_vec(header).unwrap();
    let mut out = b"RRQFILE\0".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend((HEADER_LEN as u64).to_le_bytes());
    out.extend(text);
    assert!(out.len() <= HEADER_LEN);
    out.resize(HEADER_LEN, 0);
    stages.iter().for_each(|s| out.extend(s));
    out
}

fn dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open(path: &Path, bytes: &[u8]) -> anyhow::Result<Rrq> {
    std::fs::write(path, bytes).unwrap();
    Rrq::open(path)
}

#[test]
fn a_valid_file_opens() {
    let dir = dir("valid");
    let (header, stages) = build();
    let rrq = open(&dir.join("tiny.rrq"), &assemble(&header, &stages)).unwrap();
    assert_eq!(rrq.group_size, 64);
    assert_eq!(rrq.header_len, HEADER_LEN as u64);
    assert_eq!(rrq.config.eos_token_ids, [3, 4]);
    assert_eq!(rrq.tensors.len(), 15);
    let q = rrq.tensor("model.layers.0.self_attn.q_proj.weight").unwrap();
    assert_eq!(q.kind, Kind::Linear);
    assert!(matches!(q.stages[2], Some(Blobs::Quant { codes, scales }) if codes.len == 2048 && scales.len == 128));
    assert!(matches!(
        rrq.tensor("model.norm.weight").unwrap().stages,
        [Some(Blobs::Plain { .. }), None, None]
    ));
    for s in 0..3 {
        rrq.verify_stage(s).unwrap();
    }
    assert!(rrq.verify_stage(3).is_err());

    let size = rrq.sources[0].size;
    std::fs::write(dir.join(SOURCE), vec![0u8; size as usize]).unwrap();
    let sources = Sources::open(&rrq, &dir).unwrap();
    let (path, offset, length) = sources.range(q);
    assert_eq!(path, dir.join(SOURCE));
    assert_eq!((offset, length), (q.source.offset, 2 * 64 * 64));
    std::fs::write(dir.join(SOURCE), vec![0u8; size as usize - 1]).unwrap();
    assert!(Sources::open(&rrq, &dir).is_err(), "a source of another size");
    assert!(Sources::open(&rrq, dir.join("nowhere")).is_err());
}

#[test]
fn a_damaged_stage_fails_verification() {
    let dir = dir("damaged");
    let (header, mut stages) = build();
    stages[1][7] ^= 1;
    let rrq = open(&dir.join("tiny.rrq"), &assemble(&header, &stages)).unwrap();
    rrq.verify_stage(0).unwrap();
    assert!(rrq.verify_stage(1).is_err());
}

#[test]
fn a_damaged_preamble_is_rejected() {
    let path = dir("preamble").join("tiny.rrq");
    let (header, stages) = build();
    let good = assemble(&header, &stages);
    let json_len = u32::from_le_bytes(good[12..16].try_into().unwrap()) as usize;
    let reject = |what: &str, change: &dyn Fn(&mut Vec<u8>)| {
        let mut bytes = good.clone();
        change(&mut bytes);
        assert!(open(&path, &bytes).is_err(), "{what} was accepted");
    };
    reject("wrong magic", &|b| b[0] = b'X');
    reject("unknown version", &|b| b[8] = 2);
    reject("JSON longer than the header", &|b| {
        b[12..16].copy_from_slice(&u32::MAX.to_le_bytes())
    });
    reject("unaligned header length", &|b| b[16] = 1);
    reject("huge header length", &|b| {
        b[16..24].copy_from_slice(&(1u64 << 62).to_le_bytes())
    });
    reject("padding that is not zero", &|b| b[24 + json_len] = 1);
    reject("broken JSON", &|b| b[24] = b'[');
    reject("a truncated file", &|b| b.truncate(b.len() - 1));
    reject("a longer file", &|b| b.push(0));
    reject("an empty file", &|b| b.clear());
    reject("half a preamble", &|b| b.truncate(12));
    open(&path, &good).unwrap();
}

#[test]
fn a_header_that_breaks_the_spec_is_rejected() {
    let path = dir("spec").join("tiny.rrq");
    let (header, stages) = build();
    let reject = |pointer: &str, value: Value| {
        let mut h = header.clone();
        *h.pointer_mut(pointer).unwrap_or_else(|| panic!("no {pointer}")) = value.clone();
        assert!(
            open(&path, &assemble(&h, &stages)).is_err(),
            "{pointer} = {value} was accepted"
        );
    };
    let at = |pointer: &str| header.pointer(pointer).unwrap().as_u64().unwrap();
    reject("/alignment", json!(512));
    reject("/blob_alignment", json!(64));
    reject("/levels/linear", json!([4, 4, 4]));
    reject("/group_size", json!(0));
    reject("/group_size", json!(6));
    reject("/group_size", json!(128));
    reject("/config/hidden_size", json!(0));
    reject("/config/num_key_value_heads", json!(3));
    reject("/config/num_hidden_layers", json!(2));
    reject("/config/eos_token_ids", json!([]));
    reject("/stages/0/offset", json!(HEADER_LEN + 4096));
    reject("/stages/1/offset", json!(at("/stages/1/offset") - 4096));
    reject("/stages/2/length", json!(at("/stages/2/length") + 4096));
    reject("/stages/0/length", json!(at("/stages/0/length") + 1));
    reject("/stages/0/length", json!(u64::MAX - 4095));
    reject("/stages/0/sha256", json!("abc"));
    reject("/sources/0/name", json!("../model.safetensors"));
    reject("/sources/0/name", json!("C:model.safetensors"));
    reject("/tensors/1/name", json!("model.layers.0.self_attn.q_proj.weight"));
    reject("/tensors/2/kind", json!("plain"));
    reject("/tensors/2/shape", json!([64, 32]));
    reject("/tensors/2/source/file", json!(1));
    reject("/tensors/2/source/length", json!(8));
    reject("/tensors/2/source/offset", json!(at("/sources/0/size")));
    reject("/tensors/2/source/offset", json!(u64::MAX));
    reject(
        "/tensors/2/stages/0/codes/0",
        json!(at("/tensors/2/stages/0/codes/0") + 1),
    );
    reject("/tensors/2/stages/0/codes/0", json!(at("/stages/0/length") + 256));
    reject(
        "/tensors/2/stages/1/codes/1",
        json!(at("/tensors/2/stages/1/codes/1") * 2),
    );
    reject("/tensors/2/stages/2/scales/1", json!(u64::MAX));
    reject("/tensors/2/stages/1", Value::Null);
    reject("/tensors/0/stages/1", json!({"data": [0, 16]}));
    reject("/tensors/1/stages/0", json!({"codes": [0, 16], "scales": [256, 2]}));
    reject("/tensors", json!([]));
}
