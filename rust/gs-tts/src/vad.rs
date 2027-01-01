//! Silero VAD (v5 ONNX) speech segmentation, pure Rust via ort.

use anyhow::{Context, Result};
use ndarray::Array2;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use std::path::Path;

const WINDOW: usize = 512; // samples at 16 kHz
const STATE_DIM: usize = 128;

/// A voiced region in 16 kHz samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
}

pub struct VadOptions {
    pub threshold: f32,        // 0.5 — voice probability threshold
    pub min_speech_ms: usize,  // drop shorter segments
    pub max_speech_ms: usize,  // split longer segments
    pub min_silence_ms: usize, // merge segments across smaller gaps
    pub pad_ms: usize,         // silence padding on both edges
}

impl Default for VadOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_speech_ms: 250,
            max_speech_ms: 12_000,
            min_silence_ms: 350,
            pad_ms: 150,
        }
    }
}

/// Streaming Silero VAD model with carried internal state.
pub struct Vad {
    session: Session,
    state: ndarray::Array3<f32>,
}

impl Vad {
    pub fn new(model: &Path) -> Result<Self> {
        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(4)?
            .commit_from_file(model)
            .with_context(|| format!("cannot load VAD model {}", model.display()))?;
        Ok(Self {
            session,
            state: ndarray::Array3::zeros((2, 1, STATE_DIM)),
        })
    }

    /// Clear the carried state between different audio files.
    pub fn reset(&mut self) {
        self.state = ndarray::Array3::zeros((2, 1, STATE_DIM));
    }

    /// Voice probability for one 512-sample window (state is carried between calls).
    fn window_prob(&mut self, window: &[f32]) -> Result<f32> {
        let x = Array2::from_shape_vec((1, window.len()), window.to_vec())?;
        let input = ort::value::Value::from_array(x)?;
        let state = ort::value::Value::from_array(self.state.clone())?;
        let sr = ort::value::Tensor::from_array(ndarray::arr0(16000i64))?;
        let out = self.session.run(ort::inputs![
            "input" => input,
            "state" => state,
            "sr" => sr,
        ])?;
        let prob = out["output"]
            .try_extract_array::<f32>()?
            .iter()
            .next()
            .copied()
            .unwrap_or(0.0);
        let new_state = out["stateN"].try_extract_array::<f32>()?;
        self.state = new_state
            .into_owned()
            .into_dimensionality::<ndarray::Ix3>()?;
        Ok(prob)
    }

    /// Split a 16 kHz waveform into speech segments.
    pub fn speech_timestamps(&mut self, wave: &[f32], opts: &VadOptions) -> Result<Vec<Segment>> {
        self.reset();
        // collect voiced runs (in samples) window by window
        let mut runs: Vec<Segment> = Vec::new();
        let mut current: Option<Segment> = None;
        for (i, chunk) in wave.chunks(WINDOW).enumerate() {
            let mut padded = chunk.to_vec();
            padded.resize(WINDOW, 0.0);
            let prob = self.window_prob(&padded)?;
            let voiced = prob >= opts.threshold;
            let start = i * WINDOW;
            let end = start + chunk.len();
            if voiced {
                match current.as_mut() {
                    None => current = Some(Segment { start, end }),
                    Some(seg) => seg.end = end,
                }
            } else if let Some(seg) = current.take() {
                runs.push(seg);
            }
        }
        if let Some(seg) = current {
            runs.push(seg);
        }
        Ok(merge_runs(&runs, wave.len(), opts))
    }
}

/// Merge voiced runs: drop too-short, merge small gaps, pad edges, cap length.
pub fn merge_runs(runs: &[Segment], wave_len: usize, opts: &VadOptions) -> Vec<Segment> {
    let ms = |v: usize| v * 16; // samples at 16 kHz
    let min_speech = ms(opts.min_speech_ms);
    let max_speech = ms(opts.max_speech_ms);
    let min_silence = ms(opts.min_silence_ms);
    let pad = ms(opts.pad_ms);

    let mut merged: Vec<Segment> = Vec::new();
    for run in runs {
        match merged.last_mut() {
            Some(last) if run.start.saturating_sub(last.end) < min_silence => {
                last.end = last.end.max(run.end);
            }
            _ => merged.push(*run),
        }
    }

    let mut result: Vec<Segment> = Vec::new();
    for seg in merged {
        if seg.end - seg.start < min_speech {
            continue;
        }
        // split over-long segments at run boundaries; the cap is a hard limit
        let mut parts: Vec<Segment> = Vec::new();
        let mut cursor = seg.start;
        while seg.end - cursor > max_speech {
            let mut cut = cursor + max_speech;
            if let Some(boundary) = runs.iter().map(|r| r.end).find(|&e| e > cursor && e <= cut)
                && cut - boundary > ms(200)
            {
                cut = boundary;
            }
            parts.push(Segment {
                start: cursor,
                end: cut,
            });
            cursor = cut;
        }
        parts.push(Segment {
            start: cursor,
            end: seg.end,
        });
        // pad only the outer edges of the original segment
        parts[0].start = parts[0].start.saturating_sub(pad);
        let last = parts.last_mut().expect("at least one part");
        last.end = (last.end + pad).min(wave_len);
        result.extend(parts);
    }
    result
}
