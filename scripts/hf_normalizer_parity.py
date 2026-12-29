"""Compare #78, composed edits and a separate NLLB corpus with tokenizers 0.23.3."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import tokenizers

SHA = "e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665"
MODEL = {"type": "BPE", "vocab": {"A": 0, "B": 1, "🫠": 2, "<unk>": 3},
         "merges": [], "unk_token": "<unk>"}


def replace(pattern, content="", kind="Regex"):
    return {"type": "Replace", "pattern": {kind: pattern}, "content": content}


def cases(pre):
    def tiny(group, ops, inputs, **extra):
        spec = {"model": MODEL, "normalizer": {"type": "Sequence", "normalizers": ops},
                **extra}
        return {"group": group, "spec": spec, "inputs": inputs}

    for rule in ["^A", "A$", "^🫠A", "A", "B"]:
        yield tiny("issue78", [pre, replace(rule)], ["AA", "🫠AA", "BAAB", "A🫠A", "A", ""])

    texts = ["".join(x) for n in range(4) for x in itertools.product("AB🫠", repeat=n)]
    prepend = {"type": "Prepend", "prepend": "🫠B"}
    for ops in [
        [pre, replace("AB", "B")], [pre, replace("A", "🫠BA", "String")],
        [pre, replace("AB", "AB")], [pre, replace("^", "🫠")],
        [pre, replace("(?=B)", "A")], [pre, replace("$", "B")],
        [pre, replace("^A"), prepend], [prepend, pre, replace("B"), replace("🫠", "BA")],
        [replace("A", "ＡＢ"), pre, replace("B🫠", "A"), pre],
        [pre, replace("^.", "B")], [replace("A"), replace("B", "AA")],
    ]:
        yield tiny("edits", ops, texts)
    unicode_texts = ["ＡＢ🫠", "e\u0301B", "ﬃA", "ＢＡＡＢ", "A\x01B",
                     "B㍍A", "🫠①Ａ", "Ａe\u0301ﬃB", "🫠\u00a0B", "A\tB", "㍿Ａ"]
    for ops in [[pre], [pre, replace("A")], [replace("Ｂ", "Ａ"), pre, replace("f", "B")]]:
        yield tiny("unicode", ops, unicode_texts)
    for pt in [{"type": "WhitespaceSplit"}, {"type": "Metaspace", "replacement": "▁",
                                            "prepend_scheme": "always", "split": True}]:
        yield tiny("split", [pre, replace("A")], ["AB B", "A🫠  B", "A AB", "AB", "A", ""],
                   pre_tokenizer=pt)
    yield tiny("added", [pre, replace("A")], ["AB<X>AB", "<X>A🫠", "BA<X>ABA", "A<X>A"],
               added_tokens=[{"id": 4, "content": "<X>", "special": True, "normalized": False,
                              "single_word": False, "lstrip": False, "rstrip": False}])
    # These are independent probes. The issue's downstream 54 strings are not published.
    real = ["", "a", " ", "  ", "   ", " A", "  A", "A  B", "a   b  c", "a  ", "a\tb",
            "hello\nworld", "hello\r\nworld", "ＡＢＣ", "A\u3000B", "a\xa0b", "ﬃ", "xﬃabc",
            "e\u0301", "e\u0301cole", "école", "①②③", "㍍A", "a\x01b", "🫠A", "🫠🫠",
            "안녕하세요", "한글 테스트", "가나다", "한글", "東京", "你好 世界", "مرحبا",
            "नमस्ते", "Straße", "Café", "A\u200bB", "👍🏽", "👩‍💻", "B  🫠 A"]
    yield {"group": "nllb", "inputs": real}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nllb", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    raw = args.nllb.read_bytes()
    if tokenizers.__version__ != "0.23.3" or hashlib.sha256(raw).hexdigest() != SHA:
        raise SystemExit("Requires tokenizers==0.23.3 and the NLLB tokenizer.json pinned in #78")
    model = json.loads(raw)
    groups = list(cases(model["normalizer"]["normalizers"][0]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.json"
        path.write_text(json.dumps(groups), encoding="utf-8")
        driver = Path(__file__).with_name("check_hf_normalizer.dart")
        lines = subprocess.check_output(["dart", str(driver), str(path), str(args.nllb)],
                                        encoding="utf-8").splitlines()
    if len(lines) != sum(len(g["inputs"]) for g in groups):
        raise RuntimeError("Incomplete Dart output")
    results = iter(map(json.loads, lines))
    rows = []
    for index, g in enumerate(groups):
        ref = tokenizers.Tokenizer.from_str(json.dumps(g.get("spec", model), ensure_ascii=False))
        for text in g["inputs"]:
            enc = ref.encode(text, add_special_tokens=False)
            expected = [ref.normalizer.normalize_str(text), enc.ids, list(map(list, enc.offsets))]
            actual = next(results)
            rows.append(dict(group=g["group"], case=index, text=text, dart=actual, python=expected))
    if args.report:
        args.report.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for name, items in itertools.groupby(rows, key=lambda r: r["group"]):
        items = list(items)
        print(name, len(items), "normalized / IDs / offsets / joint IDs+offsets:",
              *(sum(r["dart"][i] == r["python"][i] for r in items)
                for i in [0, 1, 2, slice(1, None)]))
    errors = [r for r in rows if r["dart"] != r["python"]]
    for r in errors[:8]:
        print(r)
    # Pin both known deviations precisely. A new difference, even for one
    # of these inputs, must fail. A future fix can match Python directly.
    known = {
        "hello\r\nworld": ["hello world", [133863, 15697], [[0, 5], [6, 12]]],
        "한글": ["한글", [2180, 250636], [[0, 1], [3, 4]]],
    }
    unexpected = [r for r in errors if r["group"] != "nllb" or known.get(r["text"]) != r["dart"]]
    if unexpected:
        raise SystemExit(f"{len(unexpected)} unexpected differences")
    print(f"Unexpected differences: 0. Known NLLB differences: {len(errors)}.")


if __name__ == "__main__":
    main()
