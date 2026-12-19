use std::{
    error::Error,
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use qwen3_tts_mlx::{SynthesisRequest, Synthesizer};

const RATE: u32 = 24_000;
const SENTENCES: [&str; 10] = [
    "Hey, do you have a minute to talk?",
    "I put the keys on the table by the front door.",
    "Could you remind me to call my sister after lunch?",
    "That sounds great, but can we move it to Thursday?",
    "I thought the rain would stop before we left.",
    "Take the next left and look for the little blue house.",
    "Thanks for waiting. I had to find a quieter room.",
    "We can pick up coffee on the way if you like.",
    "Let me check my calendar and get back to you in a few minutes.",
    "I didn't catch the last part. Could you say that again?",
];

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Measurement {
    samples: Vec<f32>,
    first_ms: f64,
    total_s: f64,
    rtf: f64,
}

fn measure(synth: &Synthesizer, text: &str, speaker: &str) -> Result<Measurement> {
    let mut samples = Vec::new();
    let mut first = None;
    let cancel = Arc::default();
    let request = SynthesisRequest {
        text,
        speaker,
        language: "english",
        instruct: None,
        seed: None,
        generation: None,
    };
    let start = Instant::now();
    for chunk in synth.stream(request, cancel) {
        let chunk = chunk?;
        if !chunk.samples.is_empty() {
            first.get_or_insert_with(|| start.elapsed());
            samples.extend(chunk.samples);
        }
    }
    let total_s = start.elapsed().as_secs_f64();
    let first_ms = first.ok_or("empty audio stream")?.as_secs_f64() * 1000.0;
    let rtf = total_s / (samples.len() as f64 / f64::from(RATE));
    Ok(Measurement {
        samples,
        first_ms,
        total_s,
        rtf,
    })
}

fn write_wav(mut writer: impl Write, samples: &[f32]) -> io::Result<()> {
    let data_size = u32::try_from(samples.len())
        .ok()
        .and_then(|n| n.checked_mul(2))
        .filter(|&n| n <= u32::MAX - 36)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV exceeds RIFF size"))?;
    writer.write_all(b"RIFF")?;
    writer.write_all(&(36 + data_size).to_le_bytes())?;
    writer.write_all(b"WAVEfmt ")?;
    writer.write_all(&16_u32.to_le_bytes())?;
    writer.write_all(&1_u16.to_le_bytes())?; // PCM
    writer.write_all(&1_u16.to_le_bytes())?; // Mono
    writer.write_all(&RATE.to_le_bytes())?;
    writer.write_all(&(RATE * 2).to_le_bytes())?;
    writer.write_all(&2_u16.to_le_bytes())?;
    writer.write_all(&16_u16.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&data_size.to_le_bytes())?;
    for &sample in samples {
        let pcm = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer.write_all(&pcm.to_le_bytes())?;
    }
    writer.flush()
}

fn median(mut values: [f64; 10]) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[4] + values[5]) / 2.0
}

fn run() -> Result<()> {
    const USAGE: &str = "usage: qwen3-tts-bench <model-dir> --out <dir> [--speaker NAME]";
    let mut args = std::env::args_os().skip(1);
    let model = PathBuf::from(args.next().ok_or(USAGE)?);
    if args.next().as_deref() != Some("--out".as_ref()) {
        return Err(USAGE.into());
    }
    let out = PathBuf::from(args.next().ok_or(USAGE)?);
    let speaker = match args.next() {
        None => "ryan".into(),
        Some(flag) if flag == "--speaker" => args
            .next()
            .ok_or(USAGE)?
            .into_string()
            .map_err(|_| "speaker must be valid UTF-8")?,
        Some(_) => return Err(USAGE.into()),
    };
    if args.next().is_some() {
        return Err(USAGE.into());
    }

    let synth = Synthesizer::load(model)?;
    fs::create_dir_all(&out).map_err(|err| format!("sentence 01 output directory: {err}"))?;
    measure(&synth, SENTENCES[0], &speaker).map_err(|err| format!("sentence 01 warm-up: {err}"))?;
    let mut first = [0.0; 10];
    let mut total = [0.0; 10];
    let mut rtfs = [0.0; 10];
    for (index, sentence) in SENTENCES.iter().enumerate() {
        let number = index + 1;
        let Measurement {
            samples,
            first_ms,
            total_s,
            rtf,
        } = measure(&synth, sentence, &speaker)
            .map_err(|err| format!("sentence {number:02}: {err}"))?;
        let path = out.join(format!("{number:02}.wav"));
        File::create(&path)
            .and_then(|file| write_wav(BufWriter::new(file), &samples))
            .map_err(|err| format!("sentence {number:02}, {}: {err}", path.display()))?;
        println!(
            "{number:02}  {} samples  first {first_ms:.2} ms  total {total_s:.3} s  RTF {rtf:.3}",
            samples.len()
        );
        first[index] = first_ms;
        total[index] = total_s;
        rtfs[index] = rtf;
    }
    println!(
        "median  first {:.2} ms  total {:.3} s  RTF {:.3}",
        median(first),
        median(total),
        median(rtfs)
    );
    Ok(())
}

fn main() -> std::process::ExitCode {
    if let Err(error) = run() {
        eprintln!("{error}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_and_pcm() {
        let mut bytes = Vec::new();
        write_wav(&mut bytes, &[-2.0, -0.5, 0.0, 0.5, 2.0]).unwrap();
        assert_eq!(&bytes[..44], b"RIFF\x2e\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\xc0\x5d\0\0\x80\xbb\0\0\x02\0\x10\0data\x0a\0\0\0");
        assert_eq!(&bytes[44..], [1, 128, 0, 192, 0, 0, 0, 64, 255, 127]);
    }
}
