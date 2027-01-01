//! Tests of the pure dataset-builder logic: resampling, VAD merging, filters.

use gs_tts::build_dataset::is_valid_sample;
use gs_tts::resample::resample;
use gs_tts::vad::{Segment, VadOptions, merge_runs};

fn opts() -> VadOptions {
    VadOptions::default() // min_speech 250 ms, max_speech 12 s, min_silence 350 ms, pad 150 ms
}

#[test]
fn resample_matches_duration() {
    let sr_in: u32 = 22_050;
    let one_second = vec![0.1f32; sr_in as usize];
    let out = resample(&one_second, sr_in, 24_000).unwrap();
    assert!((out.len() as i64 - 24_000).abs() <= 2, "len={}", out.len());
}

#[test]
fn resample_is_identity_for_same_rate() {
    let data = vec![0.5f32; 1000];
    let out = resample(&data, 16_000, 16_000).unwrap();
    assert_eq!(out.len(), 1000);
}

#[test]
fn merge_runs_joins_small_gaps_and_pads_edges() {
    // gap 1600 samples (100 ms) < min_silence 350 ms → merge; pad 150 ms = 2400 samples
    let runs = [
        Segment {
            start: 0,
            end: 32_000,
        },
        Segment {
            start: 33_600,
            end: 50_000,
        },
    ];
    let out = merge_runs(&runs, 100_000, &opts());
    assert_eq!(
        out,
        vec![Segment {
            start: 0,
            end: 52_400
        }]
    );
}

#[test]
fn merge_runs_drops_too_short() {
    let runs = [Segment {
        start: 0,
        end: 1_000,
    }]; // 62 ms < min_speech 250 ms
    assert!(merge_runs(&runs, 100_000, &opts()).is_empty());
}

#[test]
fn merge_runs_splits_overlong() {
    // 30 s run with max_speech 12 s → 3 parts; split points are not padded
    let runs = [Segment {
        start: 0,
        end: 480_000,
    }];
    let out = merge_runs(&runs, 480_000, &opts());
    assert_eq!(
        out,
        vec![
            Segment {
                start: 0,
                end: 192_000
            },
            Segment {
                start: 192_000,
                end: 384_000
            },
            Segment {
                start: 384_000,
                end: 480_000
            },
        ]
    );
}

#[test]
fn filters_reject_hallucinations_and_tempo() {
    assert!(!is_valid_sample("", 5.0));
    assert!(!is_valid_sample("Субтитры сделал редактор", 5.0)); // whisper hallucination
    assert!(!is_valid_sample("12345 678", 3.0)); // no letters
    assert!(!is_valid_sample("ок", 1.0)); // tempo 2 cps — too slow
    assert!(!is_valid_sample(&"слово ".repeat(60), 3.0)); // 200 cps — too fast
    assert!(is_valid_sample("Привет, мир, это тестовая фраза.", 2.0)); // ~16 cps
}
