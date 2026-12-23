#!/usr/bin/env -S uv run
# /// script
# dependencies = ["mlx-audio==0.6.12", "mlx==0.32.4"]
# ///
"""Speak the aligner fixture sentences with stock voices of the 1.7B CustomVoice bf16 checkpoint."""

import argparse
import json
import re
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx_audio.tts.utils import load_model

MODEL = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
# (key, speaker, language, sentence, words). The words are what a caller would
# pass to `Aligner::align`, punctuation included.
CASES = [
    ("en0", "ryan", "english", "The train leaves at seven, so we have plenty of time.",
     ["The", "train", "leaves", "at", "seven,", "so", "we", "have", "plenty", "of", "time."]),
    ("en1", "ryan", "english", "My iPhone died near McDonald's, so I'll walk home.",
     ["My", "iPhone", "died", "near", "McDonald's,", "so", "I'll", "walk", "home."]),
    ("ja0", "ono_anna", "japanese", "朝、駅の前で友達と待ち合わせをします。",
     ["朝、", "駅", "の", "前", "で", "友達", "と", "待ち合わせ", "を", "し", "ます。"]),
    ("ja1", "ono_anna", "japanese", "今日はいい天気なので、公園を歩きましょう。",
     ["今日", "は", "いい", "天気", "な", "ので、", "公園", "を", "歩き", "ましょう。"]),
]
FIXTURES = Path(__file__).resolve().parents[1] / "crates/qwen3-tts-mlx/tests/fixtures"
SAMPLE_RATE = 24000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    path = args.model_dir.resolve(strict=True)
    assert path.parents[1].name == f"models--mlx-community--{MODEL}", f"use the stock {MODEL} snapshot"
    assert re.fullmatch(r"[0-9a-f]{40}", path.name), "use the Hugging Face cache snapshot"
    assert version("mlx-audio") == "0.6.12"
    assert version("mlx") == mx.__version__ == "0.32.4"

    model = load_model(path)
    clips, cases = {}, []
    for index, (key, speaker, language, sentence, words) in enumerate(CASES):
        mx.random.seed(index)
        results = list(model.generate_custom_voice(
            text=sentence, speaker=speaker, language=language, max_tokens=80,
        ))
        assert len(results) == 1 and results[0].sample_rate == SAMPLE_RATE
        audio = results[0].audio.astype(mx.float32).reshape(-1)
        seconds = audio.size / SAMPLE_RATE
        print(f"{key}: {seconds:.2f} s")
        assert 2.0 <= seconds <= 5.0, f"{key} is {seconds:.2f} s"
        clips[key] = mx.round(mx.clip(audio, -1.0, 1.0) * 32767).astype(mx.int16)
        cases.append({
            "clip": key, "speaker": speaker, "language": language,
            "sentence": sentence, "words": words, "seed": index,
        })

    metadata = {
        "versions": {name: version(name) for name in ("mlx-audio", "mlx")},
        "model": MODEL,
        "revision": path.name,
        "sample_rate": SAMPLE_RATE,
        "cases": cases,
    }
    mx.save_safetensors(
        str(FIXTURES / "aligner_speech.safetensors"), clips,
        metadata={"speech": json.dumps(metadata, ensure_ascii=False)},
    )


if __name__ == "__main__":
    main()
