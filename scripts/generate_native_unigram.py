"""Regenerate the native Unigram ID fixture from verified local models."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_hf_benchmark_data import encode_ids, load_sentencepiece_model
import sentencepiece as spm

OUTPUT = Path(__file__).resolve().parents[1] / "test/fixtures/native_unigram.json"
VERSION = "0.2.3"
OPTIONS = dict(enable_sampling=False, add_bos=False, add_eos=False)
MANIFEST = json.loads((OUTPUT.parent / "manifest.json").read_text(encoding="utf-8"))
MODELS = {"T5": "native-t5", "XLMR": "native-xlm-r"}
INPUTS = {
    "korean_emoji": "한글😀",
    "japanese": "日本語",
    "chinese": "中文",
    "chinese_spans": "中文 文字",
    "greek_query": "query: αβγ",
    "english": "hello world",
    "english_punctuation": "Hello, world!",
    "empty": "",
    "spaces": "  hello   world  ",
    "hangul_nfc": "한글",
    "hangul_nfd": "\u1112\u1161\u11ab\u1100\u1173\u11af",
}


def main():
    if spm.__version__ != VERSION:
        raise SystemExit(f"Install sentencepiece=={VERSION}, found {spm.__version__}")
    cases = {key: {"input": text} for key, text in INPUTS.items()}
    digests = {}
    for model, fixture in MODELS.items():
        artifact = MANIFEST[fixture]["files"][0]
        digest = digests[model] = artifact["sha256"]
        cache = OUTPUT.parents[2] / ".dart_tool/fixtures" / digest
        path = Path(os.getenv(artifact["env"], cache))
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{model}: SHA-256 mismatch for {path}")
        processor = load_sentencepiece_model(str(path))
        for key, text in INPUTS.items():
            cases[key][model] = encode_ids(processor, text, **OPTIONS)

    data = dict(sentencepiece=VERSION, options=OPTIONS, sha256=digests, cases=cases)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        staging = Path(tmp) / OUTPUT.name
        staging.write_bytes(payload.encode("utf-8"))
        staging.replace(OUTPUT)


if __name__ == "__main__":
    main()
