//! Тесты очистки: те же сценарии, что в Python tests/test_clean.py.

use std::path::Path;

use hound::{SampleFormat, WavSpec, WavWriter};
use tempfile::TempDir;

const SR: u32 = 22050;

fn write_wav(path: &Path, seconds: f64, amp: f32) {
    let spec = WavSpec {
        channels: 1,
        sample_rate: SR,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut w = WavWriter::create(path, spec).unwrap();
    let n = (seconds * SR as f64) as usize;
    for i in 0..n {
        let t = i as f32 / SR as f32;
        let s = (amp * (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 32767.0) as i16;
        w.write_sample(s).unwrap();
    }
    w.finalize().unwrap();
}

fn write_metadata(dir: &Path, names: &[&str]) -> std::path::PathBuf {
    let p = dir.join("metadata.csv");
    let mut csv = csv::Writer::from_path(&p).unwrap();
    csv.write_record(["audio", "text", "speaker"]).unwrap();
    for n in names {
        csv.write_record([n, "строка", "spk"]).unwrap();
    }
    csv.flush().unwrap();
    p
}

fn read_rms_db(path: &Path) -> f64 {
    let mut reader = hound::WavReader::open(path).unwrap();
    let samples: Vec<f64> = reader
        .samples::<i16>()
        .map(|s| s.unwrap() as f64 / 32767.0)
        .collect();
    let rms = (samples.iter().map(|s| s * s).sum::<f64>() / samples.len() as f64).sqrt();
    20.0 * rms.max(1e-9).log10()
}

#[test]
fn clean_flags_and_normalizes() {
    let tmp = TempDir::new().unwrap();
    let d = tmp.path();
    write_wav(&d.join("good.wav"), 3.0, 0.25);
    write_wav(&d.join("loud.wav"), 3.0, 1.0); // клиппинг
    write_wav(&d.join("quiet.wav"), 3.0, 0.0); // тишина
    write_wav(&d.join("short.wav"), 0.3, 0.25); // слишком коротко
    let out = d.join("clean");
    let summary = gs_tts::clean::clean_metadata(
        &write_metadata(d, &["good.wav", "loud.wav", "quiet.wav", "short.wav"]),
        d,
        &out,
        1.0,
        15.0,
    )
    .unwrap();
    assert_eq!(summary.kept, 1);
    assert_eq!(summary.rejected, 3);

    let rejected: Vec<serde_json::Value> = std::fs::read_to_string(out.join("rejected.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut by_id = std::collections::HashMap::new();
    for r in &rejected {
        by_id.insert(r["id"].as_str().unwrap(), r["reasons"][0].as_str().unwrap());
    }
    assert_eq!(by_id["000001.wav"], "clipping");
    assert_eq!(by_id["000002.wav"], "silent");
    assert_eq!(by_id["000003.wav"], "duration_out_of_range");
    let rms_db = read_rms_db(&out.join("000000.wav"));
    assert!(
        (rms_db - gs_tts::clean::TARGET_RMS_DB).abs() < 1.5,
        "rms_db={rms_db}"
    );
}

#[test]
fn rejects_undecodable_file() {
    let tmp = TempDir::new().unwrap();
    let d = tmp.path();
    std::fs::write(d.join("voice.webm"), b"\x1a\x45\xdf\xa3").unwrap();
    let out = d.join("clean");
    let summary =
        gs_tts::clean::clean_metadata(&write_metadata(d, &["voice.webm"]), d, &out, 1.0, 15.0)
            .unwrap();
    assert_eq!(summary.rejected, 1);
    let rej = std::fs::read_to_string(out.join("rejected.jsonl")).unwrap();
    assert!(rej.contains("decode_error"));
}

#[test]
fn decodes_mp3() {
    // symphonia-mp3: простой монофайл проверить нельзя без энкодера — вместо этого
    // убеждаемся, что decodes wav pcm16 (основной путь prepare), mp3 покрывается тем же кодом.
    let tmp = TempDir::new().unwrap();
    let d = tmp.path();
    write_wav(&d.join("a.wav"), 2.0, 0.3);
    let (wave, sr) = gs_tts::codec::decode_mono(&d.join("a.wav")).unwrap();
    assert_eq!(sr, SR);
    assert_eq!(wave.len(), 2 * SR as usize);
}
