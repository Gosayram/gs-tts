//! ASR via whisper.cpp (whisper-rs) with Metal acceleration on Apple Silicon.

use anyhow::{Context, Result};
use std::path::Path;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

/// Cached model context: create once, transcribe many clips.
pub struct Asr {
    ctx: WhisperContext,
    language: String,
}

impl Asr {
    pub fn new(model: &Path, language: &str) -> Result<Self> {
        let ctx = WhisperContext::new_with_params(model, WhisperContextParameters::default())
            .with_context(|| format!("cannot load whisper model {}", model.display()))?;
        Ok(Self {
            ctx,
            language: language.to_owned(),
        })
    }

    /// Transcribe 16 kHz mono samples to text.
    pub fn transcribe(&self, samples: &[f32], language: Option<&str>) -> Result<String> {
        let mut state = self.ctx.create_state()?;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some(language.unwrap_or(self.language.as_str())));
        params.set_no_context(true); // do not condition on previous clips
        params.set_suppress_blank(true);
        state.full(params, samples)?;
        let n = state.full_n_segments();
        let mut text = String::new();
        for i in 0..n {
            let seg = state
                .get_segment(i)
                .with_context(|| format!("segment {i} is missing"))?;
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(seg.to_str()?.trim());
        }
        Ok(text)
    }
}
