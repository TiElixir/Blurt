use anyhow::{bail, Context, Result};
use engine::model::Sizes;
use engine::sample::{generate, Sampling};
use engine::text::{chat, Text};
use engine::Engine;
use std::io::Write;

mod bench;
mod check;

const USAGE: &str = "dumbinfer run   --model NAME --bits 2|4|8|16 --prompt TEXT [--max-new N] [--ctx N] [--raw]
                 [--temperature T] [--seed S] [--rrq PATH] [--models-path DIR]
dumbinfer check --model NAME --bits B --reference FILE [--rrq PATH] [--models-path DIR]
dumbinfer bench-kernels
dumbinfer bench-model --model NAME --bits B [--rrq PATH] [--models-path DIR]";

pub struct Args {
    pub command: String,
    pub model: String,
    pub rrq: Option<String>,
    pub models_path: String,
    pub bits: u32,
    pub prompt: Option<String>,
    pub reference: Option<String>,
    pub max_new: usize,
    pub ctx: usize,
    pub raw: bool,
    pub temperature: f32,
    pub seed: u64,
}

fn parse() -> Result<Args> {
    let mut args = std::env::args().skip(1);
    let mut a = Args {
        command: args.next().context(USAGE)?,
        model: String::new(),
        rrq: None,
        models_path: "D:/Research Paper/models".into(),
        bits: 0,
        prompt: None,
        reference: None,
        max_new: 512,
        ctx: 4096,
        raw: false,
        temperature: 0.0,
        seed: 0,
    };
    while let Some(flag) = args.next() {
        if flag == "--raw" {
            a.raw = true;
            continue;
        }
        let v = args.next().with_context(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--model" => a.model = v,
            "--rrq" => a.rrq = Some(v),
            "--models-path" => a.models_path = v,
            "--bits" => a.bits = v.parse()?,
            "--prompt" => a.prompt = Some(v),
            "--reference" => a.reference = Some(v),
            "--max-new" => a.max_new = v.parse()?,
            "--ctx" => a.ctx = v.parse()?,
            "--temperature" => a.temperature = v.parse()?,
            "--seed" => a.seed = v.parse()?,
            _ => bail!("unknown argument {flag}\n{USAGE}"),
        }
    }
    if a.command != "bench-kernels" && (a.model.is_empty() || ![2, 4, 8, 16].contains(&a.bits)) {
        bail!("--model and --bits 2|4|8|16 are required\n{USAGE}");
    }
    Ok(a)
}

fn run(a: &Args) -> Result<()> {
    let prompt = a.prompt.as_deref().context("run needs --prompt")?;
    let (rrq, dir) = engine::paths(&a.model, a.rrq.as_deref(), &a.models_path)?;
    let mut text = Text::open(&dir)?;
    let ids = text.encode(&if a.raw { prompt.to_owned() } else { chat(prompt) })?;
    let ctx = a.ctx;
    if ids.len() >= ctx {
        bail!("the prompt has {} tokens and the context holds {ctx} (see --ctx)", ids.len());
    }
    let mut e = Engine::load(&rrq, &dir, a.bits, Sizes { ctx, logit_rows: 1 })?;
    let sampling = if a.temperature > 0.0 {
        Sampling::Temperature { t: a.temperature, seed: a.seed }
    } else {
        Sampling::Greedy
    };
    let eos = e.rrq.config.eos_token_ids.clone();
    let out = generate(&mut e, &ids, a.max_new, sampling, |token| {
        if !eos.contains(&token) {
            print!("{}", text.push(token)?);
            std::io::stdout().flush()?;
        }
        Ok(())
    })?;
    println!();
    println!("---");
    println!("load time: {:.2} s", e.load_time.as_secs_f64());
    println!("prompt: {} tokens, generated: {} ({})", ids.len(), out.tokens.len(),
             if out.stopped { "stopped at end of sequence" } else { "cut off" });
    println!("time to first token: {:.0} ms (after loading)", out.first_token.as_secs_f64() * 1e3);
    if let Some(rate) = out.tokens_per_second() {
        println!("tokens per second: {rate:.1}");
    }
    println!("{}", e.mem.report());
    Ok(())
}

fn main() -> Result<()> {
    let a = parse()?;
    match a.command.as_str() {
        "run" => run(&a),
        "check" => check::run(&a),
        "bench-kernels" => bench::kernels(),
        "bench-model" => bench::model(&a),
        other => bail!("unknown command {other}\n{USAGE}"),
    }
}
