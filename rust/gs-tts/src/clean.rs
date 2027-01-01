//! Audio cleaning: duration bounds, clipping, silence, loudness to a target.
//!
//! A port of `src/gs_tts/clean.py` to Rust with parallel processing (rayon).
//! Reject reasons are the same stable keys: `duration_out_of_range`, `silent`,
//! `clipping`, `decode_error` (Python uses `unsupported_format`).

use anyhow::Context;
use rayon::prelude::*;
use serde::Serialize;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const TARGET_RMS_DB: f64 = -20.0; // target speech loudness
pub const PEAK_GUARD: f64 = 0.99; // gain never lifts the peak above this
pub const MIN_DUR: f64 = 1.0; // sec
pub const MAX_DUR: f64 = 15.0; // sec
pub const CLIP_PEAK: f64 = 0.995; // peak above this — clipping
pub const SILENT_DB: f64 = -60.0; // RMS below this — silence

#[derive(Clone, Serialize)]
pub struct Verdict {
    pub id: String,
    pub src: String,
    pub out: String, // file name in the output folder; empty if rejected
    pub gain_db: f64,
    pub peak_db: f64,
    pub rms_db: f64,
    pub ok: bool,
    pub reasons: Vec<String>,
}

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-9).log10()
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn clean_one(idx: usize, src: &Path, out_dir: &Path, min_dur: f64, max_dur: f64) -> Verdict {
    let name = format!("{idx:06}.wav");
    let mut verdict = Verdict {
        id: name.clone(),
        src: src.display().to_string(),
        out: String::new(),
        gain_db: 0.0,
        peak_db: 0.0,
        rms_db: 0.0,
        ok: false,
        reasons: Vec::new(),
    };
    let (wave, sr) = match crate::codec::decode_mono(src) {
        Ok(v) => v,
        Err(_) => {
            verdict.reasons.push("decode_error".into());
            return verdict;
        }
    };
    let dur = wave.len() as f64 / sr as f64;
    let peak = wave.iter().fold(0.0f32, |m, s| m.max(s.abs())) as f64;
    let sum_sq: f64 = wave.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (sum_sq / wave.len().max(1) as f64).sqrt();
    let (peak_db, rms_db) = (db(peak), db(rms));
    verdict.peak_db = round1(peak_db);
    verdict.rms_db = round1(rms_db);
    if !(min_dur..=max_dur).contains(&dur) {
        verdict.reasons.push("duration_out_of_range".into());
    }
    if rms_db < SILENT_DB {
        verdict.reasons.push("silent".into());
    }
    if peak >= CLIP_PEAK {
        verdict.reasons.push("clipping".into());
    }
    if verdict.reasons.is_empty() {
        let gain_db = (TARGET_RMS_DB - rms_db).min(db(PEAK_GUARD) - peak_db);
        let boosted: Vec<f32> = wave
            .iter()
            .map(|&s| s * (10f64.powf(gain_db / 20.0)) as f32)
            .collect();
        write_wav(&out_dir.join(&name), &boosted, sr);
        verdict.out = name;
        verdict.gain_db = (gain_db * 100.0).round() / 100.0;
        verdict.ok = true;
    }
    verdict
}

fn write_wav(path: &Path, wave: &[f32], sr: u32) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).expect("wav created");
    for &s in wave {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        writer.write_sample(v).expect("sample written");
    }
    writer.finalize().expect("wav finalized");
}

/// Public wav writer shared with the dataset builder.
pub fn write_wav_file(path: &Path, wave: &[f32], sr: u32) {
    write_wav(path, wave, sr);
}

pub struct CleanSummary {
    pub kept: usize,
    pub rejected: usize,
    pub out_dir: PathBuf,
}

/// Clean files from metadata.csv (audio,text,speaker columns) in parallel.
pub fn clean_metadata(
    metadata_csv: &Path,
    audio_root: &Path,
    out_dir: &Path,
    min_dur: f64,
    max_dur: f64,
) -> anyhow::Result<CleanSummary> {
    std::fs::create_dir_all(out_dir)?;
    let mut rows = csv::ReaderBuilder::new()
        .from_path(metadata_csv)
        .with_context(|| format!("cannot read {}", metadata_csv.display()))?;
    let headers = rows.headers()?.clone();
    let audio_idx = headers
        .iter()
        .position(|h| h == "audio")
        .context("no audio column")?;
    let text_idx = headers.iter().position(|h| h == "text");
    let speaker_idx = headers.iter().position(|h| h == "speaker");
    struct Row {
        audio: String,
        text: String,
        speaker: String,
    }
    let all: Vec<Row> = rows
        .records()
        .filter_map(|r| r.ok())
        .map(|r| Row {
            audio: r.get(audio_idx).unwrap_or_default().to_owned(),
            text: text_idx
                .and_then(|i| r.get(i))
                .unwrap_or_default()
                .to_owned(),
            speaker: speaker_idx
                .and_then(|i| r.get(i))
                .unwrap_or_default()
                .to_owned(),
        })
        .collect();

    let verdicts: Vec<Verdict> = all
        .par_iter()
        .enumerate()
        .map(|(i, row)| clean_one(i, &audio_root.join(&row.audio), out_dir, min_dur, max_dur))
        .collect();

    let mut kept_csv = csv::WriterBuilder::new().from_path(out_dir.join("metadata.csv"))?;
    kept_csv.write_record(["audio", "text", "speaker"])?;
    let mut rejected = Vec::new();
    for (verdict, row) in verdicts.iter().zip(all.iter()) {
        if verdict.ok {
            kept_csv.write_record([&verdict.out, &row.text, &row.speaker])?;
        } else {
            rejected.push(verdict.clone());
        }
    }
    kept_csv.flush()?;

    let mut rej = std::fs::File::create(out_dir.join("rejected.jsonl"))?;
    for r in &rejected {
        writeln!(rej, "{}", serde_json::to_string(r)?)?;
    }
    std::fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&verdicts)?,
    )?;

    Ok(CleanSummary {
        kept: verdicts.len() - rejected.len(),
        rejected: rejected.len(),
        out_dir: out_dir.to_path_buf(),
    })
}
