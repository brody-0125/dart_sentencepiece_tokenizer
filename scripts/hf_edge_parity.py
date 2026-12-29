"""Regression matrix for PR #80. Compare Python and the frozen develop ID stream."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import tokenizers as hf
from tokenizers import normalizers as N, pre_tokenizers as P

# develop 46f81c3, HuggingFaceTokenizerLoader.fromMap, encode(x).ids.
# Digest of the ordered list of ID arrays, JSON encoded without whitespace.
DEFAULT_IDS = "f9a1493575b496af9bcc10c17aa957e2613b87e5e0f0e15e8457e358f55cfe6b"
TEXT = ["", "A", "B", "AB", "AA", "🫠A", "A🫠B", " A B", "A B", "A▁B",
        "B<T>A", "A<T>B", "<T>A", "<T>🫠", " X", "B X", "A\nB", "\tB",
        "한A", "BBB", "A🫠", "\x01🫠B"]
FLAGS = (True, False)


def model():
    vocab = ["<unk>", "A", "B", "X", " ", "▁", "🫠", "한", "가", "x", "<s>", "<pad>", "Z"]
    return hf.Tokenizer(hf.models.BPE(vocab={s: i for i, s in enumerate(vocab)},
                                      merges=[], unk_token="<unk>"))


def replace(pattern, content=""):
    return N.Replace(hf.Regex(pattern), content)


def groups(pre):
    def with_pre(t):
        spec = json.loads(t.to_str())
        spec["normalizer"] = {"type": "Sequence", "normalizers": [pre, spec["normalizer"]]}
        return hf.Tokenizer.from_str(json.dumps(spec))

    for pattern, content in [(".", "X"), ("^.$", "X"), ("^A", ""), (r"\w", "X"),
                             (r"\d", "X"), ("[AB]+", "X"), ("^", "B"), ("A*", "X"), ("A?", "X")]:
        t = model()
        t.normalizer = replace(pattern, content)
        yield with_pre(t), TEXT

    for scheme, split, ws in itertools.product(("always", "first", "never"), (False, True), FLAGS):
        t = model()
        meta = P.Metaspace(replacement="▁", prepend_scheme=scheme, split=split)
        t.pre_tokenizer = P.Sequence([P.WhitespaceSplit(), meta]) if ws else meta
        t.add_special_tokens(["<T>"])
        t.normalizer = replace("^A")
        yield t, TEXT

    for ops in [[replace("^A"), replace("^", "X")], [replace("^A"), N.Prepend("X")],
                [replace("A"), replace("$", "X")], [replace("A", "BX"), replace("BX", "A")],
                [replace("AB", "X"), replace("^", "Z")], [replace("^", "X"), replace("X", "A")]]:
        t = model()
        t.normalizer = N.Sequence(ops)
        yield t, TEXT

    for length, direction in itertools.product([1, 5, 8], ["left", "right"]):
        t = model()
        t.enable_padding(direction=direction, length=length, pad_to_multiple_of=4,
                         pad_id=11, pad_token="<pad>")
        yield t, ["A" * n for n in range(2, 12)]

    for (a, b), norm in itertools.product(
            [("A", "AB"), ("AB", "A"), ("X", "Y"), ("B", "X"), ("A", "X")], FLAGS):
        t = model()
        t.normalizer = replace(a, b)
        t.add_tokens([hf.AddedToken("<T>", normalized=norm),
                      hf.AddedToken("X", normalized=norm, single_word=True)])
        yield t, TEXT

    for char in "- #:_!%,;a":
        t = model()
        t.normalizer = replace("\\" + char, "X")
        yield with_pre(t), ["A" + char + "B"]

    for norm, (a, b), ws in itertools.product(FLAGS, [("A", "AB"), ("M", "MN"), ("▁", "▁A")], FLAGS):
        t = model()
        t.normalizer = replace("X", a)
        t.add_tokens([hf.AddedToken(a, normalized=norm),
                      hf.AddedToken(b, normalized=norm, single_word=True)])
        if ws:
            t.pre_tokenizer = P.WhitespaceSplit()
        yield t, [b + "A", "A" + b + "A", "🫠" + b + "A", "A " + b + " A", b, b + " " + a]

    replacements = [("A", ""), ("A", " X "), ("AA", "X"), ("A", "▁"), ("^", "X"),
                    ("A", "X"), ("B", "X"), ("A", "X X"), ("A", "BX")]
    for norm, (pattern, content), strip in itertools.product(FLAGS, replacements, FLAGS):
        t = model()
        t.normalizer = replace(pattern, content)
        t.add_tokens([hf.AddedToken("X", normalized=norm, lstrip=strip, rstrip=strip)])
        yield t, ["A", "AX", "AA", "ABAA", "BA", "BX", "BAAB", "BAX", "A X B",
                  "A   X  B", "🫠AAX", "A XA XA", "X X", "X  X", "X   X", " XX "]

    for scheme in ("first", "always", "never"):
        t = model()
        t.normalizer = replace("^A")
        t.pre_tokenizer = P.Metaspace(replacement="▁", prepend_scheme=scheme)
        t.add_special_tokens(["<T>"])
        yield with_pre(t), ["AB", "<T>B", "<T>AB", "A<T>AB", "A<T>B", "🫠<T>B"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nllb", type=Path)
    args = parser.parse_args()
    if hf.__version__ != "0.23.3":
        raise SystemExit("Install tokenizers==0.23.3")
    pre = json.loads(args.nllb.read_text())["normalizer"]["normalizers"][0]
    specs, rows = [], []
    for i, (t, texts) in enumerate(groups(pre)):
        specs.append({"spec": json.loads(t.to_str()), "inputs": [[x, None, None] for x in texts]})
        for x in texts:
            e = t.encode(x)
            rows.append((i, x, [t.normalizer.normalize_str(x) if t.normalizer else x,
                                e.ids, list(map(list, e.offsets)), e.tokens, e.type_ids,
                                e.special_tokens_mask, e.sequence_ids, e.word_ids, e.attention_mask]))
    if len(rows) != 1550:
        raise SystemExit("Unexpected edge corpus size")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.json"
        path.write_text(json.dumps(specs))
        cmd = ["dart", str(Path(__file__).with_name("check_hf_settings.dart")), str(path)]

        def run(mode):
            return [json.loads(line) for line in subprocess.check_output(cmd + [mode]).splitlines()]

        # A null addSpecialTokens uses the model defaults, as in the
        # original develop oracle. Passing true forces BOS/EOS in Dart.
        ids = [row[1] for row in run("dartDefault")]
        digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        print(f"dartDefault: {len(ids)} rows, ID digest {digest}")
        diffs = [(i, x, [k for k in range(9) if ref[k] != got[k]])
                 for (i, x, ref), got in zip(rows, run("huggingFace"), strict=True) if ref != got]
        print(f"HF: {len(rows) - len(diffs)}/{len(rows)} exact, first differences: {diffs[:10]}")
        if digest != DEFAULT_IDS or diffs:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
