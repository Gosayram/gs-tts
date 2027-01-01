//! Build a LJSpeech-style dataset from raw audiobooks:
//! Silero VAD slicing → Whisper ASR → tempo/hallucination filters → wavs/ + metadata.csv.

use crate::asr::Asr;
use crate::codec::decode_mono;
use crate::resample::resample;
use crate::vad::{Vad, VadOptions};
use anyhow::Result;
use std::io::Write;
use std::path::{Path, PathBuf};

const VAD_SR: u32 = 16_000;
const ASR_BAD_PHRASES: [&str; 4] = [
    "субтитры",
    "редактор",
    "продолжение следует",
    "подписывайтесь",
];

pub struct BuildOptions {
    pub input_dir: PathBuf,
    pub out_dir: PathBuf,
    pub speaker: String,
    pub target_sr: u32,
    pub min_dur: f64,
    pub max_dur: f64,
    pub pad_ms: usize,
    pub vad_model: PathBuf,
    pub whisper_model: PathBuf,
    pub language: String,
}

pub struct BuildSummary {
    pub kept: usize,
    pub rejected: usize,
    pub hours: f64,
}

/// Whisper hallucination filters: bad phrases, letter requirement, speech tempo.
pub fn is_valid_sample(text: &str, duration: f64) -> bool {
    if text.is_empty() {
        return false;
    }
    let lower = text.to_lowercase();
    if ASR_BAD_PHRASES.iter().any(|p| lower.contains(p)) {
        return false;
    }
    if !text.chars().any(|c| c.is_alphabetic()) {
        return false;
    }
    // speech tempo in chars per second; normal Russian speech is ~8-24 cps
    let cps = text.chars().count() as f64 / duration;
    (5.0..=28.0).contains(&cps)
}

fn clean_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "")
}

fn done_marker(out_dir: &Path, file: &Path) -> PathBuf {
    let name = file.display().to_string();
    let hash = name.bytes().fold(0x811c9dc5u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x01000193)
    });
    out_dir.join(".done").join(format!("{hash:016x}"))
}

/// Download a model file once; skip when it already exists.
pub fn download_file(path: &Path, url: &str) -> Result<()> {
    use std::io::Read;
    if path.exists() {
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    println!("downloading {} …", url);
    let response = ureq::get(url).call()?;
    let mut reader = response.into_reader().take(20_000_000_000);
    let mut file = std::fs::File::create(path)?;
    std::io::copy(&mut reader, &mut file)?;
    Ok(())
}

fn next_clip_index(wavs_dir: &Path) -> usize {
    let mut max = 0usize;
    if let Ok(entries) = std::fs::read_dir(wavs_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(num) = name
                .strip_prefix("utt_")
                .and_then(|s| s.strip_suffix(".wav"))
                .and_then(|s| s.parse::<usize>().ok())
            {
                max = max.max(num + 1);
            }
        }
    }
    max
}

/// Build the dataset. Resumable: finished source files are skipped by markers.
pub fn build_dataset(opts: &BuildOptions) -> Result<BuildSummary> {
    let wavs_dir = opts.out_dir.join("wavs");
    std::fs::create_dir_all(&wavs_dir)?;
    std::fs::create_dir_all(opts.out_dir.join(".done"))?;

    let files: Vec<PathBuf> = walk_audio(&opts.input_dir);
    if files.is_empty() {
        anyhow::bail!(
            "no audio files in {} — put .mp3/.m4b/.wav/.flac/.ogg there",
            opts.input_dir.display()
        );
    }
    let pending: Vec<&PathBuf> = files
        .iter()
        .filter(|f| !done_marker(&opts.out_dir, f).exists())
        .collect();
    println!(
        "files: {} total, {} pending (resumable)",
        files.len(),
        pending.len()
    );
    if pending.is_empty() {
        return Ok(BuildSummary {
            kept: 0,
            rejected: 0,
            hours: 0.0,
        });
    }

    let mut vad = Vad::new(&opts.vad_model)?;
    let asr = Asr::new(&opts.whisper_model, &opts.language)?;
    let vad_opts = VadOptions {
        min_speech_ms: (opts.min_dur * 1000.0) as usize,
        max_speech_ms: (opts.max_dur * 1000.0) as usize,
        pad_ms: opts.pad_ms,
        ..VadOptions::default()
    };

    let mut clip_idx = next_clip_index(&wavs_dir);
    let mut kept = 0usize;
    let mut rejected = 0usize;
    let mut total_seconds = 0f64;

    let mut lj = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(opts.out_dir.join("metadata.csv"))?;
    let mut gs = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(opts.out_dir.join("gs_metadata.csv"))?;

    for file in pending {
        println!("processing: {}", file.display());
        let (wave, sr) = decode_mono(file)?;
        let mono16 = resample(&wave, sr, VAD_SR)?;
        let hq = resample(&wave, sr, opts.target_sr)?;

        let segments = vad.speech_timestamps(&mono16, &vad_opts)?;
        for seg in &segments {
            let r = f64::from(opts.target_sr) / f64::from(VAD_SR);
            let s = ((seg.start as f64 * r) as usize).min(hq.len());
            let e = ((seg.end as f64 * r) as usize).min(hq.len());
            let clip = &hq[s..e];
            let duration = clip.len() as f64 / f64::from(opts.target_sr);
            if !(opts.min_dur..=opts.max_dur).contains(&duration) {
                continue;
            }
            // peak normalization to 0.92
            let peak = clip.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let gain = if peak > 0.0 { 0.92 / peak } else { 1.0 };
            let clip: Vec<f32> = clip.iter().map(|x| x * gain).collect();

            let name = format!("utt_{clip_idx:06}");
            let path = wavs_dir.join(format!("{name}.wav"));
            crate::clean::write_wav_file(&path, &clip, opts.target_sr);

            let text = clean_text(&asr.transcribe(&mono16[seg.start..seg.end], None)?);
            if is_valid_sample(&text, duration) {
                writeln!(lj, "{name}|{text}|{text}")?;
                writeln!(gs, "{name}.wav,{text},{}", opts.speaker)?;
                kept += 1;
                total_seconds += duration;
                clip_idx += 1;
            } else {
                let _ = std::fs::remove_file(&path);
                rejected += 1;
            }
        }
        std::fs::File::create(done_marker(&opts.out_dir, file))?;
    }
    lj.flush()?;
    gs.flush()?;

    Ok(BuildSummary {
        kept,
        rejected,
        hours: total_seconds / 3600.0,
    })
}

fn walk_audio(dir: &Path) -> Vec<PathBuf> {
    let exts = ["mp3", "m4b", "m4a", "wav", "flac", "ogg", "opus"];
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                out.extend(walk_audio(&path));
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| exts.contains(&e.to_lowercase().as_str()))
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}
