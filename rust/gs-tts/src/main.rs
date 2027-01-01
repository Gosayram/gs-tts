//! gs-tts CLI in Rust: the fast and lightweight pipeline mechanism.

use clap::{Parser, Subcommand};
use gs_tts::clean;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "gs-tts",
    version,
    about = "Dataset registry → licenses → download → cleaning → stress marks → training → ONNX"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Defects and loudness → work/clean/{NNNNNN.wav, metadata.csv, rejected.jsonl}
    Clean {
        /// metadata.csv with audio,text,speaker columns
        #[arg(long, default_value = "work/metadata.csv")]
        metadata: PathBuf,
        /// Root of the audio paths from metadata.csv
        #[arg(long, default_value = "data/dialogs")]
        audio_root: PathBuf,
        /// Output folder
        #[arg(long, default_value = "work/clean")]
        out: PathBuf,
        /// Minimum duration, sec
        #[arg(long, default_value_t = clean::MIN_DUR)]
        min_dur: f64,
        /// Maximum duration, sec
        #[arg(long, default_value_t = clean::MAX_DUR)]
        max_dur: f64,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Clean {
            metadata,
            audio_root,
            out,
            min_dur,
            max_dur,
        } => {
            let s = clean::clean_metadata(&metadata, &audio_root, &out, min_dur, max_dur)?;
            println!(
                "cleaned {}, rejected {} — reasons in {}",
                s.kept,
                s.rejected,
                s.out_dir.join("rejected.jsonl").display()
            );
        }
    }
    Ok(())
}
