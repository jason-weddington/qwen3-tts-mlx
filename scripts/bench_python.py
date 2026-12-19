#!/usr/bin/env -S uv run
# /// script
# dependencies = ["mlx-audio==0.6.12", "mlx==0.32.4"]
# ///
"""Measure mlx-audio streaming on the Rust benchmark workload."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from mlx_audio.tts.utils import load_model

RATE = 24_000
FRAME_RATE = 12.5
CHUNK_FRAMES = 4
FRAME_SAMPLES = 1_920
SENTENCES = (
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
)


def generation_options(model_dir):
    config = json.loads((model_dir / "generation_config.json").read_text())
    defaults = {
        "temperature": 0.9,
        "top_k": 50,
        "top_p": 1.0,
        "repetition_penalty": 1.05,
        "max_new_tokens": 2048,
    }
    options = {
        key: default if config.get(key) is None else config[key]
        for key, default in defaults.items()
    }
    options["max_tokens"] = options.pop("max_new_tokens")
    return options


def measure(model, text, speaker, options):
    chunks = []
    first_ms = None
    start = perf_counter()
    for result in model.generate_custom_voice(
        text,
        speaker=speaker,
        language="english",
        instruct=None,
        stream=True,
        streaming_interval=CHUNK_FRAMES / FRAME_RATE,
        **options,
    ):
        pcm = np.array(result.audio, dtype=np.float32, copy=True)
        if pcm.size:
            if first_ms is None:
                first_ms = (perf_counter() - start) * 1000
            chunks.append((pcm, result.sample_rate, result.token_count))
    total_s = perf_counter() - start
    if first_ms is None:
        raise ValueError("empty audio stream")

    samples = 0
    for index, (pcm, rate, frames) in enumerate(chunks):
        last = index == len(chunks) - 1
        valid_frames = 1 <= frames <= CHUNK_FRAMES if last else frames == CHUNK_FRAMES
        if not valid_frames or pcm.shape != (frames * FRAME_SAMPLES,) or rate != RATE:
            raise ValueError(
                f"chunk {index + 1}: unexpected shape {pcm.shape}, "
                f"sample rate {rate}, or frame count {frames}"
            )
        samples += pcm.size
    return samples, first_ms, total_s, total_s / (samples / RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--speaker", default="ryan")
    args = parser.parse_args()
    options = generation_options(args.model_dir)
    model = load_model(args.model_dir.resolve())
    measure(model, SENTENCES[0], args.speaker, options)

    measurements = []
    for number, sentence in enumerate(SENTENCES, start=1):
        samples, first_ms, total_s, rtf = measure(model, sentence, args.speaker, options)
        measurements.append((first_ms, total_s, rtf))
        print(
            f"{number:02}  {samples} samples  first {first_ms:.2f} ms  "
            f"total {total_s:.3f} s  RTF {rtf:.3f}",
            flush=True,
        )
    first_ms, total_s, rtf = map(median, zip(*measurements))
    print(f"median  first {first_ms:.2f} ms  total {total_s:.3f} s  RTF {rtf:.3f}")


if __name__ == "__main__":
    main()
