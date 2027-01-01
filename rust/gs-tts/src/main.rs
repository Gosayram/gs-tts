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
    /// Build a LJSpeech-style dataset from raw audiobooks (Silero VAD + Whisper ASR)
    BuildDataset {
        /// Folder with source audio (.mp3/.m4b/.wav/.flac/.ogg)
        #[arg(long, default_value = "raw_books")]
        input: PathBuf,
        /// Output folder (wavs/ + metadata.csv + gs_metadata.csv)
        #[arg(long, default_value = "dataset_out")]
        out: PathBuf,
        /// Speaker name for gs_metadata.csv
        #[arg(long, default_value = "speaker")]
        speaker: String,
        /// Output sample rate, Hz
        #[arg(long, default_value_t = 24000)]
        target_sr: u32,
        /// Minimum clip duration, sec
        #[arg(long, default_value_t = 2.0)]
        min_dur: f64,
        /// Maximum clip duration, sec
        #[arg(long, default_value_t = 12.0)]
        max_dur: f64,
        /// Silence padding on clip edges, ms
        #[arg(long, default_value_t = 150)]
        pad_ms: usize,
        /// Silero VAD v5 ONNX model (downloaded on first run)
        #[arg(long, default_value = "work/models/silero_vad.onnx")]
        vad_model: PathBuf,
        /// whisper.cpp ggml model (downloaded on first run)
        #[arg(long, default_value = "work/models/ggml-large-v3-turbo-q5_0.bin")]
        whisper_model: PathBuf,
        /// ASR language
        #[arg(long, default_value = "ru")]
        language: String,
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
        Cmd::BuildDataset {
            input,
            out,
            speaker,
            target_sr,
            min_dur,
            max_dur,
            pad_ms,
            vad_model,
            whisper_model,
            language,
        } => {
            gs_tts::build_dataset::download_file(
                &vad_model,
                "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
            )?;
            gs_tts::build_dataset::download_file(
                &whisper_model,
                "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
            )?;
            let opts = gs_tts::build_dataset::BuildOptions {
                input_dir: input,
                out_dir: out,
                speaker,
                target_sr,
                min_dur,
                max_dur,
                pad_ms,
                vad_model,
                whisper_model,
                language,
            };
            let s = gs_tts::build_dataset::build_dataset(&opts)?;
            println!(
                "kept {}, rejected {}, total {:.2} h",
                s.kept, s.rejected, s.hours
            );
        }
    }
    Ok(())
}
