use anyhow::{bail, Context, Result};
use engine::log::{Clock, Log};
use engine::progressive::{parse_script, Kv, Options, Session};
use engine::sample::Sampling;
use engine::text::{chat, Text};
use std::io::Write;
use std::path::Path;

mod bench;
mod check;
mod eval;
mod summary;

const USAGE: &str = "dumbinfer run   --model NAME (--bits B | --start B --final B) --prompt TEXT
                 [--kv rebuild|keep] [--switch-at 4:10,8:30,16:60] [--stop-at-end]
                 [--throttle GB/s] [--io unbuffered|buffered] [--log FILE.jsonl]
                 [--max-new N] [--ctx N] [--raw] [--temperature T] [--seed S] [--rrq PATH] [--models-path DIR]
                 [--ignore-eos]
                 B is 2, 4, 8 or 16; --bits B is --start B --final B
dumbinfer eval  --model NAME (--bits B | --start B --final B) --prompts IN.jsonl --out OUT.jsonl
                 [--kv rebuild|keep] [--switch-at ...] [--stop-at-end] [--throttle GB/s] [--io unbuffered|buffered]
                 [--max-new N (768)] [--ctx N] [--rrq PATH] [--models-path DIR]
                 greedy; prompts are lines {\"id\": N, \"ids\": [..]}; questions already in OUT are skipped
dumbinfer check --model NAME --bits B --reference FILE [--rrq PATH] [--models-path DIR]
dumbinfer bench-kernels
dumbinfer bench-model --model NAME --bits B [--rrq PATH] [--models-path DIR]";

pub struct Args {
    pub command: String,
    pub model: String,
    pub rrq: Option<String>,
    pub models_path: String,
    pub bits: u32,
    pub start: u32,
    pub last: u32,
    pub kv: Kv,
    pub switch_at: Vec<(u32, usize)>,
    pub stop_at_end: bool,
    pub throttle: Option<f64>,
    pub mode: rrq::Mode,
    pub log: Option<String>,
    pub prompt: Option<String>,
    pub reference: Option<String>,
    pub max_new: usize,
    pub ctx: usize,
    pub raw: bool,
    pub ignore_eos: bool,
    pub prompts: Option<String>,
    pub out: Option<String>,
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
        start: 0,
        last: 0,
        kv: Kv::Rebuild,
        switch_at: Vec::new(),
        stop_at_end: false,
        throttle: None,
        mode: rrq::Mode::Unbuffered,
        log: None,
        prompt: None,
        reference: None,
        max_new: 512,
        ctx: 4096,
        raw: false,
        ignore_eos: false,
        prompts: None,
        out: None,
        temperature: 0.0,
        seed: 0,
    };
    if a.command == "eval" {
        a.max_new = 768;
    }
    while let Some(flag) = args.next() {
        if flag == "--raw" {
            a.raw = true;
            continue;
        }
        if flag == "--stop-at-end" {
            a.stop_at_end = true;
            continue;
        }
        if flag == "--ignore-eos" {
            a.ignore_eos = true;
            continue;
        }
        let v = args.next().with_context(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--model" => a.model = v,
            "--rrq" => a.rrq = Some(v),
            "--models-path" => a.models_path = v,
            "--bits" => a.bits = v.parse()?,
            "--start" => a.start = v.parse()?,
            "--final" => a.last = v.parse()?,
            "--kv" => {
                a.kv = match v.as_str() {
                    "rebuild" => Kv::Rebuild,
                    "keep" => Kv::Keep,
                    _ => bail!("--kv is rebuild or keep"),
                }
            }
            "--switch-at" => a.switch_at = parse_script(&v)?,
            "--throttle" => a.throttle = Some(v.parse::<f64>()? * 1e9),
            "--io" => {
                a.mode = match v.as_str() {
                    "unbuffered" => rrq::Mode::Unbuffered,
                    "buffered" => rrq::Mode::Buffered,
                    _ => bail!("--io is unbuffered or buffered"),
                }
            }
            "--log" => a.log = Some(v),
            "--prompt" => a.prompt = Some(v),
            "--prompts" => a.prompts = Some(v),
            "--out" => a.out = Some(v),
            "--reference" => a.reference = Some(v),
            "--max-new" => a.max_new = v.parse()?,
            "--ctx" => a.ctx = v.parse()?,
            "--temperature" => a.temperature = v.parse()?,
            "--seed" => a.seed = v.parse()?,
            _ => bail!("unknown argument {flag}\n{USAGE}"),
        }
    }
    let valid = |b: u32| [2, 4, 8, 16].contains(&b);
    if a.command == "run" || a.command == "eval" {
        if a.bits != 0 {
            if a.start != 0 || a.last != 0 {
                bail!("give --bits, or --start and --final, not both\n{USAGE}");
            }
            (a.start, a.last) = (a.bits, a.bits);
        }
        if a.model.is_empty() || !valid(a.start) || !valid(a.last) {
            bail!("--model and --bits B (or --start B --final B) are required\n{USAGE}");
        }
    } else if a.command != "bench-kernels" && (a.model.is_empty() || !valid(a.bits)) {
        bail!("--model and --bits 2|4|8|16 are required\n{USAGE}");
    }
    Ok(a)
}

fn run(a: &Args, clock: Clock) -> Result<()> {
    let prompt = a.prompt.as_deref().context("run needs --prompt")?;
    let (rrq, dir) = engine::paths(&a.model, a.rrq.as_deref(), &a.models_path)?;
    let log = match &a.log {
        Some(path) => Log::create(Path::new(path))?,
        None => Log::default(),
    };
    let sampling = if a.temperature > 0.0 {
        Sampling::Temperature { t: a.temperature, seed: a.seed }
    } else {
        Sampling::Greedy
    };
    let options = Options {
        start: a.start,
        last: a.last,
        kv: a.kv,
        mode: a.mode,
        throttle: a.throttle,
        switch_at: a.switch_at.clone(),
        stop_at_end: a.stop_at_end,
        ctx: a.ctx,
        max_new: a.max_new,
        sampling,
        stop_at_eos: !a.ignore_eos,
        ..Options::default()
    };
    // Loading starts here; the tokenizer is read while it goes on.
    let mut session = Session::start(&rrq, &dir, options, clock, log)?;
    let mut text = Text::open(&dir)?;
    let ids = text.encode(&if a.raw { prompt.to_owned() } else { chat(prompt) })?;
    let eos = session.engine.rrq.config.eos_token_ids.clone();
    let out = session.generate(&ids, |token| {
        if !eos.contains(&token.id) {
            print!("{}", text.push(token.id)?);
            std::io::stdout().flush()?;
        }
        Ok(true)
    })?;
    println!();
    println!("---");
    summary::print(&session, &out, ids.len());
    if let Some(error) = &out.error {
        bail!("the loader failed: {error}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let clock = Clock::new()?;
    let a = parse()?;
    match a.command.as_str() {
        "run" => run(&a, clock),
        "eval" => eval::run(&a, clock),
        "check" => check::run(&a),
        "bench-kernels" => bench::kernels(),
        "bench-model" => bench::model(&a),
        other => bail!("unknown command {other}\n{USAGE}"),
    }
}
