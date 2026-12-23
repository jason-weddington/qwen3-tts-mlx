#!/usr/bin/env -S uv run
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "qwen-asr==0.0.6", "transformers==4.57.6", "torch==2.16.0",
#     "librosa==0.11.0", "soxr", "numpy", "safetensors",
# ]
# ///
"""Record the Python reference's alignments and log-mel output as float32 on the CPU."""

import argparse
import json
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from qwen_asr import Qwen3ForcedAligner
from safetensors import safe_open
from safetensors.numpy import save_file

FIXTURES = Path(__file__).resolve().parents[1] / "crates/qwen3-tts-mlx/tests/fixtures"
MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
# The cut cases keep the first 1.2 s of a 24 kHz clip and the full word list.
CUT_SAMPLES = 28800
MEL_SAMPLES = 16000


def revision(path):
    """The commit of a `hf download --local-dir` folder or a cache snapshot."""
    metadata = path / ".cache/huggingface/download/model.safetensors.metadata"
    name = metadata.read_text().splitlines()[0] if metadata.is_file() else path.name
    assert re.fullmatch(r"[0-9a-f]{40}", name), "cannot tell which checkpoint revision this is"
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    path = parser.parse_args().model_dir.resolve(strict=True)
    assert version("qwen-asr") == "0.0.6"

    with safe_open(FIXTURES / "aligner_speech.safetensors", framework="numpy") as speech_file:
        speech = json.loads(speech_file.metadata()["speech"])
        clips = {key: speech_file.get_tensor(key) for key in speech_file.keys()}

    aligner = Qwen3ForcedAligner.from_pretrained(str(path), dtype=torch.float32, device_map="cpu")
    processor = aligner.aligner_processor

    def align(samples, words):
        # Keep the reference's cleaning and prompt, but give it the caller's words
        # in place of its own word splitter.
        cleaned = [processor.clean_token(word) for word in words]
        prompt = "<|audio_start|><|audio_pad|><|audio_end|>"
        prompt += "".join(word + "<timestamp><timestamp>" for word in cleaned)
        processor.encode_timestamp = lambda text, language: (cleaned, prompt)
        audio = samples.astype(np.float32) / 32768.0
        items = aligner.align((audio, speech["sample_rate"]), "", "English")[0]
        assert len(items) == len(words)
        return [[round(item.start_time * 1000), round(item.end_time * 1000)] for item in items]

    cases = []
    for cut in (None, CUT_SAMPLES):
        for case in speech["cases"]:
            times = align(clips[case["clip"]][:cut], case["words"])
            print(case["clip"], cut, times)
            cases.append({
                "clip": case["clip"], "language": case["language"], "sentence": case["sentence"],
                "cut_samples": cut, "words": case["words"], "times": times,
            })

    # The first second of the first clip, taken as 16 kHz samples.
    samples = clips[speech["cases"][0]["clip"]][:MEL_SAMPLES].astype(np.float32) / 32768.0
    features = aligner.processor.feature_extractor(
        samples, sampling_rate=16000, padding=True, truncation=False, return_tensors="np",
    )["input_features"][0]
    save_file(
        {"samples": samples, "log_mel": np.ascontiguousarray(features, dtype=np.float32)},
        FIXTURES / "aligner_mel.safetensors",
    )

    metadata = {
        "versions": {
            name: version(name)
            for name in ("qwen-asr", "transformers", "torch", "librosa", "soxr", "numpy")
        },
        "checkpoint": {"model": MODEL, "revision": revision(path), "dtype": "float32"},
        "speech": {
            "versions": speech["versions"],
            "model": speech["model"],
            "revision": speech["revision"],
            "speakers": sorted({case["speaker"] for case in speech["cases"]}),
            "sentences": [case["sentence"] for case in speech["cases"]],
        },
    }
    (FIXTURES / "aligner_cases.json").write_text(
        json.dumps(
            {"schema_version": 1, "metadata": metadata, "cases": cases},
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
