//! CLI gs-tts на Rust: быстрый и лёгкий механизм конвейера.

use clap::{Parser, Subcommand};
use gs_tts::clean;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "gs-tts",
    version,
    about = "Реестр датасетов → лицензии → скачивание → очистка → ударения → обучение → ONNX"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Брак и громкость → work/clean/{NNNNNN.wav, metadata.csv, rejected.jsonl}
    Clean {
        /// metadata.csv с колонками audio,text,speaker
        #[arg(long, default_value = "work/metadata.csv")]
        metadata: PathBuf,
        /// Корень аудио-путей из metadata.csv
        #[arg(long, default_value = "data/dialogs")]
        audio_root: PathBuf,
        /// Выходная папка
        #[arg(long, default_value = "work/clean")]
        out: PathBuf,
        /// Минимальная длительность, сек
        #[arg(long, default_value_t = clean::MIN_DUR)]
        min_dur: f64,
        /// Максимальная длительность, сек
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
                "очищено {}, отбраковано {} — причины в {}",
                s.kept,
                s.rejected,
                s.out_dir.join("rejected.jsonl").display()
            );
        }
    }
    Ok(())
}
