"""Compare #78, composed edits and a separate NLLB corpus with tokenizers 0.23.3."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import unicodedata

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
    ]:
        yield tiny("edits", ops, texts)
    yield tiny("dot", [pre, replace("^.", "B")], texts)
    yield tiny("standalone", [replace("A"), replace("B", "AA")], texts)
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
    added = dict(id=4, content="X", normalized=True, single_word=False,
                 lstrip=False, rstrip=False, special=False)
    yield tiny("normalized-added", [pre, replace("A")], ["AX", "🫠AX", "A"*40+"X"],
               added_tokens=[added])
    yield tiny("normalized-added", [pre, replace("AB", "X")], ["AB", "🫠AB"],
               added_tokens=[added])
    yield tiny("normalized-added", [pre], ["e\u0301", "Be\u0301"],
               added_tokens=[dict(added, content="é")])
    # These are independent probes. The issue's downstream 54 strings are not published.
    real = ["", "a", " ", "  ", "   ", " A", "  A", "A  B", "a   b  c", "a  ", "a\tb",
            "hello\nworld", "hello\r\nworld", "ＡＢＣ", "A\u3000B", "a\xa0b", "ﬃ", "xﬃabc",
            "e\u0301", "e\u0301cole", "école", "①②③", "㍍A", "a\x01b", "🫠A", "🫠🫠",
            "안녕하세요", "한글 테스트", "가나다", "한글", "東京", "你好 世界", "مرحبا",
            "नमस्ते", "Straße", "Café", "A\u200bB", "👍🏽", "👩‍💻", "B  🫠 A"]
    yield {"group": "nllb", "inputs": real}


def boundaries(pre):
    # Use the pinned charsmap on a small model so large sweeps are cheap.
    # Give each jamo and syllable its own ID to catch accidental composition.
    syllables = [chr(c) for c in range(0xac00, 0xd7a4)]
    decomposed = [unicodedata.normalize("NFD", c) for c in syllables]
    alphabet = sorted(set("".join(decomposed) + " AB🫠éffiＡe\u0301"))
    vocab = {c: i for i, c in enumerate(["<unk>", *alphabet, *syllables])}
    model = dict(MODEL, vocab=vocab)

    def tiny(name, inputs, ops):
        return {"group": name, "spec": {"model": model, "normalizer": {
            "type": "Sequence", "normalizers": ops}}, "inputs": inputs}

    added = dict(id=4, content="X", normalized=True, single_word=False,
                 lstrip=False, rstrip=False, special=False)
    for op, token in [(replace("^A"), added), (replace("A$"), added),
                      ({"type": "Prepend", "prepend": "B"}, added),
                      (replace("A"), dict(added, single_word=True, lstrip=True, rstrip=True))]:
        inputs = ["".join(x) for n in range(4) for x in itertools.product("AB🫠X ", repeat=n)]
        yield {"group": "added-boundary", "spec": {"model": MODEL, "normalizer": {
            "type": "Sequence", "normalizers": [pre, op]}, "added_tokens": [token]},
            "inputs": inputs}
    yield tiny("jamo", decomposed, [pre])
    yield tiny("composed", syllables, [pre])
    edges = ["", " ", "A", "🫠", "\r", "\n", "\r\n", "  ", "B ", "\t"]
    crlf = sorted({a + "\r\n" + b for a, b in itertools.product(edges, repeat=2)})
    yield tiny("crlf", crlf, [pre])
    yield tiny("crlf-fold", crlf, [pre, replace(" {2,}", " ")])
    controls = ["", "\x01", "\x01\x02", "\x1e", "\x7f", "\u00ad", "\u200b"]
    texts = sorted({a + b + c for a, b, c in itertools.product(
        controls, ["", "A", "🫠", "e\u0301", "ﬃ", "가", "Ａ\u0301", "㍍", "\r\n"],
        ["", "B", "\x01A", "🫠B", "\x01\x02B"])})
    yield tiny("controls", texts, [pre])
    yield tiny("composed-edits", texts, [replace("^A"), pre, replace("B", "A🫠"), pre])


def parse_options(parser, *, default):
    presets = {"compatible": ("dartDefault", "original"), "grapheme": ("huggingFace", "original"),
               "tokenizers0233": ("huggingFace", "huggingFace")}
    parser.add_argument("--mode", choices=presets, help="V4 preset, mutually exclusive with split options")
    parser.add_argument("--compatibility-mode", choices=["dartDefault", "huggingFace", "legacy"])
    parser.add_argument("--offset-policy", choices=["original", "huggingFace"])
    args = parser.parse_args()
    if args.mode is not None and (args.compatibility_mode or args.offset_policy):
        parser.error("Choose either --mode or separate pipeline and offset settings")
    if args.compatibility_mode or args.offset_policy:
        mode = args.compatibility_mode or "dartDefault"
        policy = args.offset_policy or "original"
    else:
        mode, policy = presets[args.mode or default]
    return args, "dartDefault" if mode == "legacy" else mode, policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nllb", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--extended", action="store_true",
                        help="Also check every modern Hangul syllable and boundary probes with HF matching and offsets")
    args, mode, policy = parse_options(parser, default="compatible")
    if args.extended and (mode, policy) != ("huggingFace", "huggingFace"):
        parser.error("--extended requires both options set to huggingFace")
    raw = args.nllb.read_bytes()
    if tokenizers.__version__ != "0.23.3" or hashlib.sha256(raw).hexdigest() != SHA:
        raise SystemExit("Requires tokenizers==0.23.3 and the NLLB tokenizer.json pinned in #78")
    model = json.loads(raw)
    groups = list(cases(model["normalizer"]["normalizers"][0]))
    if args.extended:
        groups.extend(boundaries(model["normalizer"]["normalizers"][0]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.json"
        path.write_text(json.dumps(groups), encoding="utf-8")
        driver = Path(__file__).with_name("check_hf_normalizer.dart")
        lines = subprocess.check_output(["dart", str(driver), str(path), f"{mode}/{policy}", str(args.nllb)],
                                        encoding="utf-8").rstrip("\n").split("\n")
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
    if sum(r["group"] == "issue78" for r in rows) != 30:
        raise RuntimeError("Incomplete #78 regression coverage")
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
    # Only the ID-preserving mode retains the original Hangul normalization.
    known = {
        "🫠🫠": ["🫠🫠", [248059, 3, 3], [[0, 1], [0, 1], [1, 2]]],
        "한글": ["한글", [2180, 250636], [[0, 1], [3, 4]]],
    }
    if mode != "dartDefault":
        known.clear()
    # Validate the Dart default against 1.4.4 identity goldens, keeping
    # the Python differences visible in the raw report.
    def expected_difference(row):
        if row["group"] == "dot" and mode == "dartDefault":
            # 1.4.4 RegExp consumes precisely the first UTF-16 code unit.
            text = row["text"]
            raw = text.encode("utf-16-le")
            normalized = ("B" + raw[2:].decode("utf-16-le", "surrogatepass")) if raw else ""
            offsets = [[i, i + 1] for i in range(len(text))]
            if text.startswith("🫠"):
                offsets.insert(0, [0, 1])
            return row["dart"] == [normalized, [MODEL["vocab"].get(c, 3) for c in normalized], offsets]
        if row["group"] == "standalone" and mode == "dartDefault":
            text = row["text"]
            return row["dart"] == [text, [MODEL["vocab"][c] for c in text],
                                   [[i, i + 1] for i in range(len(text))]]
        return row["group"] == "nllb" and known.get(row["text"]) == row["dart"]

    if mode == "dartDefault" and any(not expected_difference(r) for r in rows
                                     if r["group"] in ("standalone", "dot")):
        raise SystemExit("Default standalone or code-unit behavior changed")
    unexpected = [r for r in errors if not expected_difference(r)]
    if unexpected:
        raise SystemExit(f"{len(unexpected)} unexpected differences")
    print(f"Unexpected differences: 0. Expected default differences: {len(errors)}.")


if __name__ == "__main__":
    main()
