"""Compare the checkout with Python SentencePiece using local model files."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import sentencepiece as spm

CASES = {
    "empty": "",
    "ascii": "Hello, world!",
    "whitespace": "  hello   world  ",
    "line-break": "a\nb\tc",
    "Korean": "안녕하세요 세계",
    "CJK": "你好",
    "combining": "Cafe\u0301",
    "emoji": "👩🏽‍💻",
    "uncommon-pair": "\U000f0000\U000f0001a",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.json and len(args.models) != 1:
        parser.error("--json requires one model")
    failures = 0
    if not args.json:
        print(f"Python sentencepiece {spm.__version__} · special tokens off")
        print("\n| Model | SHA-256 | Exact ID sequences | Mismatching cases |")
        print("|---|---|---|---|")
    for path in args.models:
        data = path.read_bytes()
        reference = spm.SentencePieceProcessor(model_proto=data)
        expected = [reference.encode(s, out_type=int) for s in CASES.values()]
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory) / "inputs.json"
            inputs.write_text(json.dumps(list(CASES.values())), encoding="utf-8")
            result = subprocess.check_output(
                ["dart", "run", "scripts/encode_ids.dart", str(path.resolve()), str(inputs)],
                cwd=Path(__file__).resolve().parents[1], text=True,
            )
        actual = json.loads(result)
        missing = [name for name, a, b in zip(CASES, expected, actual, strict=True) if a != b]
        failures += len(missing)
        if args.json:
            print(json.dumps({
                name: None if a == b else {"expected": a, "actual": b}
                for name, a, b in zip(CASES, expected, actual, strict=True)
            }))
            continue
        print(f"| {path.name} | {hashlib.sha256(data).hexdigest()} | "
              f"{len(CASES)-len(missing)}/{len(CASES)} | {', '.join(missing) or '—'} |")
    if args.strict and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
