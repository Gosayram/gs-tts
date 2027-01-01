//! Декодирование аудио в моно f32 через symphonia (MP3/WAV/FLAC/OGG, чистый Rust).

use anyhow::{Context, bail};
use std::io::ErrorKind;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Моно-волна и частота дискретизации файла.
pub fn decode_mono(path: &Path) -> anyhow::Result<(Vec<f32>, u32)> {
    let src = std::fs::File::open(path).with_context(|| format!("не открыт {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(src), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("нет аудиодорожки")?;
    let track_id = track.id;
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;

    let mut mono: Vec<f32> = Vec::new();
    let mut sample_rate = 0u32;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue, // битый пакет — пропускаем
            Err(e) => return Err(e.into()),
        };
        let spec = *decoded.spec();
        let channels = spec.channels.count();
        if channels == 0 {
            bail!("пустая раскладка каналов");
        }
        sample_rate = spec.rate;
        let mut buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        buf.copy_interleaved_ref(decoded);
        let frames = buf.len() / channels;
        let samples = buf.samples();
        for frame in 0..frames {
            let sum: f32 = (0..channels).map(|c| samples[frame * channels + c]).sum();
            mono.push(sum / channels as f32);
        }
    }
    if sample_rate == 0 || mono.is_empty() {
        anyhow::bail!("нет декодированных сэмплов");
    }
    Ok((mono, sample_rate))
}
