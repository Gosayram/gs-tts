//! Offline resampling via rubato FFT resamplers (chunked, high quality).

use anyhow::Result;
use rubato::{FftFixedInOut, Resampler};

/// Resample mono samples between arbitrary sample rates.
pub fn resample(samples: &[f32], sr_in: u32, sr_out: u32) -> Result<Vec<f32>> {
    if samples.is_empty() || sr_in == sr_out {
        return Ok(samples.to_vec());
    }
    let mut resampler = FftFixedInOut::<f32>::new(sr_in as usize, sr_out as usize, 1024, 1)?;
    let ratio = f64::from(sr_out) / f64::from(sr_in);
    let expected = (samples.len() as f64 * ratio).round() as usize;
    let mut output: Vec<f32> = Vec::with_capacity(expected);
    let mut pos = 0usize;
    loop {
        let needed = resampler.input_frames_next();
        if pos >= samples.len() {
            break;
        }
        let take = needed.min(samples.len() - pos);
        let mut chunk = vec![samples[pos..pos + take].to_vec()];
        if take < needed {
            // zero-pad the final short chunk so the tail is flushed
            chunk[0].resize(needed, 0.0);
        }
        let mut out_buf = resampler.output_buffer_allocate(true);
        let (_, out_frames) = resampler.process_into_buffer(&chunk, &mut out_buf, None)?;
        output.extend_from_slice(&out_buf[0][..out_frames]);
        pos += take;
        if take < needed {
            break;
        }
    }
    output.resize(expected, 0.0);
    Ok(output)
}
