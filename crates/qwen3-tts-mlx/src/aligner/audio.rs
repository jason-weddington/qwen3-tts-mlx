//! Audio front end: resampling to 16 kHz, peak normalisation and the log-mel
//! spectrogram of `WhisperFeatureExtractor`.

use std::{collections::HashMap, f64::consts::PI};

use mlx_rs::{
    Array,
    error::Exception,
    fft::rfft,
    ops::{log10, maximum},
};

use super::AlignError;

pub(super) const SAMPLE_RATE: u32 = 16_000;
const MAX_SAMPLE_RATE: u32 = 768_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const BINS: usize = N_FFT / 2 + 1;

/// Mono samples at any rate to the 16 kHz waveform the model reads.
pub(super) fn prepare(samples: &[f32], sample_rate: u32) -> Result<Vec<f32>, AlignError> {
    if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
        return Err(AlignError::SampleRate(sample_rate));
    }
    if samples.is_empty() {
        return Err(AlignError::EmptyAudio);
    }
    let mut audio = if sample_rate == SAMPLE_RATE {
        samples.to_vec()
    } else {
        resample(samples, sample_rate, SAMPLE_RATE)
    };
    // The reflect padding of the spectrogram needs more than half a window.
    if audio.len() <= N_FFT / 2 {
        return Err(AlignError::AudioTooShort {
            samples: audio.len(),
        });
    }
    let peak = audio.iter().fold(0.0_f32, |peak, x| peak.max(x.abs()));
    if peak > 1.0 {
        for x in &mut audio {
            *x = (*x / peak).clamp(-1.0, 1.0);
        }
    }
    Ok(audio)
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Modified Bessel function of the first kind, order zero.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..64 {
        term *= (x / (2.0 * f64::from(k))).powi(2);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Band-limited resampling with a Kaiser-windowed sinc, about 100 dB of
/// stopband attenuation and the pass band of `soxr_hq`, the reference's default.
fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    const ATTENUATION: f64 = 100.0;
    // Above this many phases the filters are computed for each output sample.
    const CACHED_PHASES: u64 = 1024;
    let divisor = gcd(from, to);
    let (up, down) = (u64::from(to / divisor), u64::from(from / divisor));
    // Band edges relative to the lower Nyquist frequency, then in cycles per input sample.
    let nyquist = 0.5 * f64::from(from.min(to)) / f64::from(from);
    let cutoff = nyquist * (1.0 + 0.913) / 2.0;
    let transition = nyquist * (1.0 - 0.913);
    let beta = 0.1102 * (ATTENUATION - 8.7);
    let taps = (ATTENUATION - 8.0) / (2.285 * 2.0 * PI * transition);
    let half = (taps / 2.0).ceil() as i64;

    let filter = |phase: u64| -> Vec<f32> {
        let fraction = phase as f64 / up as f64;
        let mut filter: Vec<f64> = (1 - half..=half)
            .map(|k| {
                let t = fraction - k as f64;
                let x = 2.0 * PI * cutoff * t;
                let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
                let window = (1.0 - (t / half as f64).powi(2)).max(0.0).sqrt();
                sinc * bessel_i0(beta * window)
            })
            .collect();
        let gain: f64 = filter.iter().sum();
        for x in &mut filter {
            *x /= gain;
        }
        filter.into_iter().map(|x| x as f32).collect()
    };

    let mut cache = HashMap::new();
    let length = (samples.len() as u64 * up).div_ceil(down);
    (0..length)
        .map(|n| {
            let position = n * down;
            let (index, phase) = ((position / up) as i64, position % up);
            let computed;
            let taps: &[f32] = if up <= CACHED_PHASES {
                cache.entry(phase).or_insert_with(|| filter(phase))
            } else {
                computed = filter(phase);
                &computed
            };
            // Samples beyond either edge are zero.
            let first = index + 1 - half;
            let skip = (-first).max(0) as usize;
            let start = first.max(0) as usize;
            taps.iter()
                .skip(skip)
                .zip(samples.get(start..).unwrap_or_default())
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

fn hertz_to_mel(hertz: f64) -> f64 {
    if hertz >= 1000.0 {
        15.0 + (hertz / 1000.0).ln() * (27.0 / 6.4_f64.ln())
    } else {
        3.0 * hertz / 200.0
    }
}

fn mel_to_hertz(mel: f64) -> f64 {
    if mel >= 15.0 {
        1000.0 * ((6.4_f64.ln() / 27.0) * (mel - 15.0)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// The log-mel spectrogram, with its window and Slaney filter bank.
pub(super) struct LogMel {
    window: Vec<f32>,
    /// `[BINS, mel bins]`
    filters: Array,
}

impl LogMel {
    pub fn new(mel_bins: i32) -> Self {
        let bins = mel_bins as usize;
        let top = hertz_to_mel(f64::from(SAMPLE_RATE / 2));
        let edges: Vec<f64> = (0..bins + 2)
            .map(|i| mel_to_hertz(top * i as f64 / (bins + 1) as f64))
            .collect();
        let mut filters = vec![0.0_f32; BINS * bins];
        for (row, values) in filters.chunks_exact_mut(bins).enumerate() {
            let hertz = f64::from(SAMPLE_RATE / 2) * row as f64 / (BINS - 1) as f64;
            for (band, value) in values.iter_mut().enumerate() {
                let [low, center, high] = [edges[band], edges[band + 1], edges[band + 2]];
                let rising = (hertz - low) / (center - low);
                let falling = (high - hertz) / (high - center);
                *value = (rising.min(falling).max(0.0) * 2.0 / (high - low)) as f32;
            }
        }
        Self {
            window: (0..N_FFT)
                .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / N_FFT as f64).cos()) as f32)
                .collect(),
            filters: Array::from_slice(&filters, &[BINS as i32, mel_bins]),
        }
    }

    /// `[mel bins, len / 160]` from more than 200 samples at 16 kHz.
    pub fn compute(&self, audio: &[f32]) -> Result<Array, Exception> {
        let pad = N_FFT / 2;
        let len = audio.len();
        let padded: Vec<f32> = audio[1..=pad]
            .iter()
            .rev()
            .chain(audio)
            .chain(audio[len - 1 - pad..len - 1].iter().rev())
            .copied()
            .collect();
        // Like the reference, drop the last of the `len / HOP + 1` centred frames.
        let count = len / HOP;
        let mut frames = Vec::with_capacity(count * N_FFT);
        for i in 0..count {
            let frame = &padded[i * HOP..i * HOP + N_FFT];
            frames.extend(frame.iter().zip(&self.window).map(|(x, w)| x * w));
        }
        let frames = Array::from_slice(&frames, &[count as i32, N_FFT as i32]);
        let power = rfft(&frames, N_FFT as i32, -1)?.abs()?.square()?;
        let mel = power.matmul(&self.filters)?;
        let log = log10(maximum(mel, Array::from_f32(1e-10))?)?;
        let floor = log.max(None)?.subtract(Array::from_f32(8.0))?;
        maximum(log, floor)?
            .add(Array::from_f32(4.0))?
            .divide(Array::from_f32(4.0))?
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_mel_matches_whisper_feature_extractor() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/aligner_mel.safetensors"
        );
        let fixture = Array::load_safetensors(path).unwrap();
        fixture["samples"].eval().unwrap();
        let expected = &fixture["log_mel"];
        let actual = LogMel::new(128)
            .compute(fixture["samples"].as_slice::<f32>())
            .unwrap();
        assert_eq!(actual.shape(), expected.shape());
        let max_error = actual
            .subtract(expected)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item_cast::<f32>();
        assert!(max_error <= 0.001, "max absolute error {max_error}");
    }

    fn sine(hertz: f64, rate: u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (0.8 * (2.0 * PI * hertz * i as f64 / f64::from(rate)).sin()) as f32)
            .collect()
    }

    #[test]
    fn resampling_keeps_the_pass_band_and_removes_aliases() {
        const EDGE: usize = 200;
        let low = resample(&sine(1000.0, 24_000, 24_000), 24_000, 16_000);
        assert_eq!(low.len(), 16_000);
        for (i, (a, b)) in low
            .iter()
            .zip(sine(1000.0, 16_000, 16_000))
            .enumerate()
            .take(16_000 - EDGE)
            .skip(EDGE)
        {
            assert!((a - b).abs() <= 0.01, "sample {i}: {a} against {b}");
        }
        let high = resample(&sine(10_000.0, 24_000, 24_000), 24_000, 16_000);
        let peak = high[EDGE..16_000 - EDGE]
            .iter()
            .fold(0.0_f32, |peak, x| peak.max(x.abs()));
        assert!(peak < 0.008, "aliased amplitude {peak}");
    }

    #[test]
    fn peaks_above_one_are_normalised() {
        let mut audio = vec![0.5_f32; 400];
        audio[0] = -2.0;
        let audio = prepare(&audio, SAMPLE_RATE).unwrap();
        assert_eq!((audio[0], audio[1]), (-1.0, 0.25));
    }
}
