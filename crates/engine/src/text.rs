//! Tokenizer, chat template and streaming text.
use anyhow::{anyhow, Result};
use std::path::Path;
use tokenizers::Tokenizer;

const SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

pub struct Text {
    tokenizer: Tokenizer,
    ids: Vec<u32>,
    /// `ids[shown..read]` is decoded context that is already printed.
    shown: usize,
    read: usize,
}

/// What Qwen2.5's template makes of a single user message (python/progq/gsm8k.py: prompt_ids).
pub fn chat(user: &str) -> String {
    format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

impl Text {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        Ok(Self { tokenizer, ids: Vec::new(), shown: 0, read: 0 })
    }

    /// Special tokens written in the text are recognised; none are added.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, true).map_err(|e| anyhow!("{e}"))
    }

    /// Adds a token and returns the text it completes. Bytes of an unfinished character are held back.
    pub fn push(&mut self, id: u32) -> Result<String> {
        self.ids.push(id);
        let before = self.decode(&self.ids[self.shown..self.read])?;
        let after = self.decode(&self.ids[self.shown..])?;
        if after.len() <= before.len() || after.ends_with('\u{fffd}') {
            return Ok(String::new());
        }
        let new = after.get(before.len()..).unwrap_or_default().to_owned();
        (self.shown, self.read) = (self.read, self.ids.len());
        Ok(new)
    }
}
