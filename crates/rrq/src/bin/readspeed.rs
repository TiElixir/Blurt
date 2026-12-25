//! Times reading one stage of a .rrq file, unbuffered and buffered.
//!
//! Unbuffered figures come from the disk. Buffered figures come from the Windows file cache whenever
//! the file has been read or written recently, so they are not disk speeds then.
use anyhow::{bail, Context, Result};
use rrq::{Mode, ReadOptions, Reader, Rrq, Stats, Throttle};

const USAGE: &str = "readspeed <file.rrq> [--stage N] [--mode unbuffered|buffered|both] [--chunk-kib N] [--qd N]
          [--repeat N] [--throttle GB/s] [--sweep] [--verify]";

fn run(rrq: &Rrq, stage: usize, options: &ReadOptions) -> Result<Stats> {
    let s = &rrq.stages[stage];
    let mut reader = Reader::open(&rrq.path, s.offset, s.length, options)?;
    reader.read_all(options.buffers()?, |_, _| Ok(()))?;
    Ok(reader.stats())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut path = None;
    let (mut stage, mut repeat, mut sweep, mut verify) = (0usize, 3usize, false, false);
    let mut modes = vec![Mode::Unbuffered, Mode::Buffered];
    let mut options = ReadOptions::default();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--stage" => stage = value()?.parse()?,
            "--chunk-kib" => options.chunk_size = value()?.parse::<usize>()? << 10,
            "--qd" => options.queue_depth = value()?.parse()?,
            "--repeat" => repeat = value()?.parse()?,
            "--throttle" => options.throttle = Some(Throttle::new(value()?.parse::<f64>()? * 1e9)),
            "--mode" => match value()?.as_str() {
                "unbuffered" => modes = vec![Mode::Unbuffered],
                "buffered" => modes = vec![Mode::Buffered],
                "both" => {}
                other => bail!("unknown mode {other}\n{USAGE}"),
            },
            "--sweep" => sweep = true,
            "--verify" => verify = true,
            _ if path.is_none() && !arg.starts_with('-') => path = Some(arg),
            _ => bail!("unknown argument {arg}\n{USAGE}"),
        }
    }
    let rrq = Rrq::open(path.context(USAGE)?)?;
    anyhow::ensure!(stage < rrq.stages.len() && repeat > 0, "{USAGE}");
    let bytes = rrq.stages[stage].length;
    println!("{}: stage {stage}, {bytes} bytes", rrq.path.display());

    if sweep {
        println!("unbuffered, GB/s, median of {repeat}");
        let depths = [1, 2, 4, 8, 16, 32];
        println!("chunk KiB \\ depth {}", depths.map(|d| format!("{d:>6}")).join(""));
        for kib in [256, 512, 1024, 2048, 4096, 8192, 16384] {
            let mut line = format!("{kib:>17}");
            for depth in depths {
                let o = ReadOptions {
                    chunk_size: kib << 10,
                    queue_depth: depth,
                    ..options.clone()
                };
                let mut speeds: Vec<f64> = (0..repeat)
                    .map(|_| run(&rrq, stage, &o).map(|s| s.gb_per_s()))
                    .collect::<Result<_>>()?;
                speeds.sort_by(f64::total_cmp);
                line += &format!("{:6.2}", speeds[speeds.len() / 2]);
            }
            println!("{line}");
        }
    } else {
        for mode in modes {
            let o = ReadOptions {
                mode,
                ..options.clone()
            };
            for _ in 0..repeat {
                let s = run(&rrq, stage, &o)?;
                println!(
                    "{:<10} chunk {} KiB, depth {}: {:.3} GB/s ({:.3} s)",
                    format!("{mode:?}").to_lowercase(),
                    o.chunk_size >> 10,
                    if mode == Mode::Buffered { 1 } else { o.queue_depth },
                    s.gb_per_s(),
                    s.elapsed.as_secs_f64()
                );
            }
        }
    }
    if verify {
        for s in 0..rrq.stages.len() {
            rrq.verify_stage(s)?;
            println!("stage {s}: checksum ok");
        }
    }
    Ok(())
}
