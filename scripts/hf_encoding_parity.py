"""Compare complete HF encodings. Requires the seven HF fixtures and pinned NLLB."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

import tokenizers

from hf_normalizer_parity import SHA, parse_options

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("normalized", "ids", "offsets", "tokens", "type_ids", "special_tokens_mask",
          "sequence_ids", "word_ids", "attention_mask")


def cases():
    base = ["", "hello world", "Hello, world!", "한글", "한글", "ＡＢＣ", "a\x01b",
            "a\r\nb", "Ａ\u0301", "b\t\ta", "a\n b", "A\u200bB", "école", "e\u0301cole",
            "a     b", "𐐀🫠", "👩‍💻", "▁", "▁a", "a▁b", "a  ", "a\u00a0b"]
    for a in [" ", "  ", "\t", "\n", "\r\n", "\u3000", "🫠", "A", "AB", "e\u0301", "ﬃ",
              "<s>", "</s>", "한국어", "あ", "a", "\x01"]:
        base.extend(a + b for b in ["", " B", "A", "한글", "<s>", "🫠", "\t", "  "])
    for name, add in [("default", None), ("off", False), ("on", True)]:
        for x in dict.fromkeys(base):
            yield name, x, None, add
    extra = ["<unk>", "<mask>", "<ma\x01sk>", "«한글»", "e\u0301cole", "𐐀🫠A", "a<s>b",
             "한<s> 국어", "▁Ａ", "\x01\x02가", "\r\n\r\nx", "x 🫠 y", "¡Hola! ¿Qué tal?",
             "A👩‍💻B", "\t<s>\t", "\u2028A\r\nB", "손 씻기", "abc abc", "  Hello, world! ", "<s></s>"]
    for x in extra:
        yield "extra", x, None, None
    for x, y in zip(extra, reversed(extra)):
        for add in [None, True, False]:
            yield "pair", x, y, add
    rng = random.Random(78)
    parts = ["\r\n", "\n", "\t", " ", "   ", "Ｂ", "🫠", "９", "한", "a", "b", "C", "X",
             "é", "<s>", "</s>", "<unk>", "<mask>", "<pad>", "\x01", "\x7f", "🇰🇷", "👩‍💻",
             "e\u0301", "\u2028", "東京", "한글", "你好", "▁", "ﬃ", "\u200d", "中", ".", ",",
             "0", "!", "<", ">", "THE", "and", "ing", "🤝", "🙂", "!", "S", "나는"]
    generated = ("".join(rng.choice(parts) for _ in range(rng.randint(1, 8))) for _ in range(512))
    for x in dict.fromkeys(generated):
        yield "generated", x, None, None


def boundary_cases():
    """Additional V5 review inputs, disjoint from the original comparison."""
    seen = {(x, y, a) for _, x, y, a in cases()}
    parts = [
        '\t', '\r', '\n', '\r\n', '\x01', '\x7f', '\x00', '\xad',
        '\ufeff', '\x85', '\xa0', '\u200b', '\u200d', '\u2028', '\u2029', '\u3000',
        ' ', '  ', '⠀', '▁', 'ᄀ', 'ᅡ', 'ᆨ', '각',
        'ㄱㅏ', '한', '가', 'A', 'Ab', 'ａ', 'a', 'z',
        'é', '́', '̧', 'ﬃ', '㍍', '♥️', '🌍', '🧑🏾\u200d💻',
        '🇰🇷', '<mask>', '<s>', '<pad>', '</s>', '<unk>', '<extra_id_0>', '<0x61>',
        '<bos>', '<eos>',
    ]
    for first, second in itertools.product(parts, repeat=2):
        key = (first + second, None, None)
        if key not in seen:
            seen.add(key)
            yield "edges", *key
    rng = random.Random(4339)

    def generate():
        return "".join(rng.choices(parts, k=rng.randint(2, 12)))

    for i in range(500):
        key = (generate(), generate() if i % 3 == 0 else None, [True, False, None][i % 3])
        if key not in seen:
            seen.add(key)
            yield "random", *key


def models(nllb):
    manifest = json.loads((ROOT / "test/fixtures/manifest.json").read_text())
    files = {f["env"]: f["sha256"] for m in manifest.values() for f in m["files"]
             if f["env"].endswith("TOKENIZER_JSON")}
    files["NLLB_TOKENIZER_JSON"] = SHA
    for key, digest in sorted(files.items()):
        path = nllb if key == "NLLB_TOKENIZER_JSON" else Path(
            os.environ.get(key, ROOT / ".dart_tool/fixtures" / digest))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing fixture or SHA mismatch for {key} at {path}")
        yield key, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nllb", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--boundaries", action="store_true", help="Run the separate Unicode boundary corpus")
    args, mode, policy = parse_options(parser, default="tokenizers0233")
    if tokenizers.__version__ != "0.23.3":
        raise SystemExit("Install tokenizers==0.23.3")
    inputs = list(boundary_cases() if args.boundaries else cases())
    fixtures = list(models(args.nllb))
    if len(inputs) != (2912 if args.boundaries else 1024) or len(fixtures) != 8:
        raise SystemExit("Unexpected fixture or case count")
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "cases.json"
        file.write_text(json.dumps(inputs))
        driver = Path(__file__).with_name("check_hf_encoding.dart")
        output = subprocess.check_output(["dart", str(driver), f"{mode}/{policy}", str(file),
                                          *(str(path) for _, path in fixtures)])
    # Split only on LF. U+2028 and U+2029 are valid input data.
    lines = output.decode("utf-8").rstrip("\n").split("\n")
    if len(lines) != len(inputs) * len(fixtures):
        raise SystemExit("Incomplete comparison")
    results = iter(map(json.loads, lines))
    rows = []
    failures = Counter()
    for key, path in fixtures:
        tk = tokenizers.Tokenizer.from_file(str(path))
        count = 0
        for group, x, y, add in inputs:
            e = tk.encode(x, y, add_special_tokens=add is not False)
            ref = [tk.normalizer.normalize_str(x) if tk.normalizer else x,
                   e.ids, list(map(list, e.offsets)), e.tokens, e.type_ids, e.special_tokens_mask,
                   e.sequence_ids, e.word_ids, e.attention_mask]
            dart = next(results)
            if len(dart) != len(FIELDS):
                raise SystemExit("Unexpected encoding shape")
            failures.update(f for f, a, b in zip(FIELDS, ref, dart) if a != b)
            count += dart == ref
            rows.append(dict(model=key, group=group, text=x, pair=y, add=add, dart=dart, python=ref))
        print(key, count, "/", len(inputs))
    if args.report:
        args.report.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print("All fields equal", sum(r["dart"] == r["python"] for r in rows), "/", len(rows))
    if failures:
        raise SystemExit(f"Mismatches by field: {dict(failures)}")


if __name__ == "__main__":
    main()
