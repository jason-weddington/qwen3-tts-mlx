#!/usr/bin/env -S uv run
# /// script
# dependencies = ["mlx-audio==0.6.12", "mlx==0.32.4"]
# ///
"""Generate parity fixtures from the stock 1.7B CustomVoice bf16 or 8-bit checkpoint."""

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from mlx_audio.tts.utils import load_model

MODEL = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
CASES = [
    ("The train leaves at seven, so we have plenty of time to pack.", "ryan", "english", None),
    ("I'll leave a note by the front door before I head down to the station.", "Ryan", "auto", None),
    ("今天下午我们一起去公园散步，然后回来做一顿好吃的晚饭。", "eric", "auto", None),
    ("Wir treffen uns am Samstag im Park und trinken danach zusammen Kaffee.", "ryan", "german", "Speak gently and slowly."),
    ("今日は駅の近くで友達と待ち合わせをして、一緒に昼ごはんを食べます。", "ono_anna", "japanese", "明るく楽しそうに話してください。"),
]
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPOSITORY_ROOT / "crates/qwen3-tts-mlx/tests/fixtures"


def record_prompt(model, text, speaker, language, instruct):
    calls = []
    talker = model.talker

    def record(kind, embedding):
        def call(ids):
            calls.append((kind, ids.tolist()[0]))
            return embedding(ids)
        return call

    text_emb = record("text", talker.get_text_embeddings())
    codec_emb = record("codec", talker.get_input_embeddings())
    with (
        patch.object(talker, "get_text_embeddings", return_value=text_emb),
        patch.object(talker, "get_input_embeddings", return_value=codec_emb),
    ):
        model._prepare_generation_inputs(
            text=text, speaker=speaker, language=language, instruct=instruct,
        )

    expected = ["text", "text", "codec", "codec", "codec"]
    if instruct:
        expected.append("text")
    assert [kind for kind, _ in calls] == expected, calls
    text_ids, tts_ids, speaker_ids, codec_prefill, codec_suffix = [
        ids for _, ids in calls[:5]
    ]
    config = model.config
    assert tts_ids == [
        config.tts_bos_token_id, config.tts_eos_token_id, config.tts_pad_token_id,
    ]
    talker_config = config.talker_config
    assert speaker_ids == [talker_config.spk_id[speaker.lower()]]
    assert codec_suffix == [talker_config.codec_pad_id, talker_config.codec_bos_id]
    assert text_ids == model.tokenizer.encode(
        f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    )
    instruct_ids = calls[5][1] if instruct else None
    if instruct:
        assert instruct_ids == model.tokenizer.encode(
            f"<|im_start|>user\n{instruct}<|im_end|>\n"
        )
    return {
        "text": text, "speaker": speaker, "language": language, "instruct": instruct,
        "text_ids": text_ids, "instruct_ids": instruct_ids,
        "codec_prefix": codec_prefill + speaker_ids + codec_suffix,
    }


def greedy(model, text, speaker, language, instruct, options):
    decoded = []
    decode = model.speech_tokenizer.decode

    def capture(codes):
        assert tuple(codes.shape) == (1, 32, 16), codes.shape
        decoded.append(codes.tolist()[0])
        return decode(codes)

    with patch.object(model.speech_tokenizer, "decode", side_effect=capture):
        results = list(model.generate_custom_voice(
            text=text, speaker=speaker, language=language, instruct=instruct, **options,
        ))
    assert len(decoded) == len(results) == 1
    result = results[0]
    assert result.sample_rate == 24000
    audio = result.audio.astype(mx.float32)
    assert audio.shape == (32 * 1920,), audio.shape
    mx.eval(audio)
    return decoded[0], audio


def write_json(destination, name, data):
    (destination / name).write_text(
        json.dumps({"schema_version": 1, **data}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument("--stream-output", type=Path)
    output_mode.add_argument("--eight-bit-output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Python optimization disables fixture verification; run without -O or PYTHONOPTIMIZE")
    destination = FIXTURES
    model_name = MODEL
    if args.eight_bit_output is not None:
        destination = args.eight_bit_output.resolve()
        if destination.is_relative_to(REPOSITORY_ROOT):
            parser.error("--eight-bit-output must be outside the repository")
        model_name = MODEL.removesuffix("bf16") + "8bit"
    assert version("mlx-audio") == "0.6.12"
    assert version("mlx") == mx.__version__ == "0.32.4"
    path = args.model_dir.resolve(strict=True)
    readme = path / "README.md"
    model_hint = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    assert model_name in model_hint or f"models--mlx-community--{model_name}" == path.parents[1].name, (
        f"use the stock {model_name} checkpoint"
    )
    quantization = json.loads((path / "config.json").read_text(encoding="utf-8")).get("quantization")
    if args.eight_bit_output is not None:
        assert quantization and quantization.get("bits") == 8, "use the 8-bit checkpoint"
    else:
        assert not quantization, "use the bf16 checkpoint"
    assert re.fullmatch(r"[0-9a-f]{40}", path.name), "use the Hugging Face cache snapshot"
    if args.eight_bit_output is not None:
        destination.mkdir()
    model = load_model(path)
    assert model.config.tts_model_size == "1b7"
    if args.stream_output is not None:
        output = args.stream_output.resolve()
        assert not output.is_relative_to(FIXTURES.resolve()), "use a temporary output path"
        assert output.suffix == ".safetensors"
        meta = json.loads((FIXTURES / "fixtures_meta.json").read_text())
        assert meta["hf_revision"] == path.name
        fixture = json.loads((FIXTURES / "codes.json").read_text())
        assert fixture["schema_version"] == 1
        codes = mx.array(fixture["cases"][0], dtype=mx.int32)
        assert codes.shape == (32, 16)
        decoder = model.speech_tokenizer.decoder
        decoder.reset_streaming_state()
        chunks = []
        for start in range(0, 32, 4):
            chunk = decoder.streaming_step(codes[start : start + 4].T[None])
            assert chunk.shape == (1, 1, 7680)
            mx.eval(chunk)
            chunks.append(chunk.reshape(-1).astype(mx.float32))
        samples = mx.concatenate(chunks)
        assert samples.shape == (61440,)
        mx.save_safetensors(str(output), {"case0": samples})
        return
    options = model._resolve_generation_options(0.0, 32, None, None, None)
    prompts, codes, waveforms = [], [], {}
    for index, case in enumerate(CASES):
        print(f"Generating case {index}", flush=True)
        prompts.append(record_prompt(model, *case))
        frames, audio = greedy(model, *case, options)
        repeated, _ = greedy(model, *case, options)
        assert frames == repeated, f"greedy codes changed for case {index}"
        codes.append(frames)
        if args.eight_bit_output is None:
            waveforms[f"case{index}"] = audio

    sources = [
        "config.json", "generation_config.json", "vocab.json", "merges.txt",
        "tokenizer_config.json", "speech_tokenizer/config.json",
    ]
    write_json(destination, "prompts.json", {"cases": prompts})
    write_json(destination, "codes.json", {"cases": codes})
    if args.eight_bit_output is None:
        mx.save_safetensors(str(destination / "waveforms.safetensors"), waveforms)
    write_json(destination, "fixtures_meta.json", {
        "versions": {
            name: version(name) for name in ("mlx-audio", "mlx", "transformers")
        },
        "model_basename": model_name,
        "hf_revision": path.name,
        "source_sha256s": {
            name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in sources
        },
        "generation_options": options,
        "sample_rate": 24000,
    })


if __name__ == "__main__":
    main()
