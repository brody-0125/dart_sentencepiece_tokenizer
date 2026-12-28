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
DIGESTS = {
    "T5": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "XLMR": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
}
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
    for model, digest in DIGESTS.items():
        path = Path(os.environ[f"{model}_SPIECE_MODEL"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{model}: SHA-256 mismatch for {path}")
        processor = load_sentencepiece_model(str(path))
        for key, text in INPUTS.items():
            cases[key][model] = encode_ids(processor, text, **OPTIONS)

    data = dict(sentencepiece=VERSION, options=OPTIONS, sha256=DIGESTS, cases=cases)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        staging = Path(tmp) / OUTPUT.name
        staging.write_bytes(payload.encode("utf-8"))
        staging.replace(OUTPUT)


if __name__ == "__main__":
    main()
