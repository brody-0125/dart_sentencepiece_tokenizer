"""Run with Python sentencepiece==0.2.1 and protobuf after dart pub get."""

import itertools
import json
import subprocess
import tempfile
from pathlib import Path

import sentencepiece as sp
from sentencepiece import sentencepiece_model_pb2 as pb


def inputs():
    cases = [
        "", "aa", "aab", "a😀a", "XYa", "XY😀b", "abz", "hiXYworld",
        "hello\tworld", " hello", "hello  world", "Ａ", "ﬁ", "<unk>",
        "XYZb", "aabb", "aaab", "😀😀a",
    ]
    parts = itertools.product(
        ["", "a", "😀", "b ", "Ｘ"],
        ["a", "aa", "ab", "XY", "XYXY", "XYZ", "🐈🐕", "X", "😀", "\t", "\r\n", "<unk>"],
        ["", "a", "b", "😀a", "  b"],
    )
    return list(dict.fromkeys(cases + ["".join(p) for p in parts]))


def move_unknown(model, layout):
    # Keep the vocabulary identical for the explicit and omitted ID cases.
    index = next(i for i, p in enumerate(model.pieces) if p.piece == "a")
    unknown = pb.ModelProto.SentencePiece()
    unknown.CopyFrom(model.pieces[0])
    model.pieces[0].CopyFrom(model.pieces[index])
    model.pieces[index].CopyFrom(unknown)
    if layout == "explicit":
        model.trainer_spec.unk_id = index
    else:
        model.trainer_spec.ClearField("unk_id")


def reference(tokenizer, decoder, text):
    pieces = tokenizer.encode_as_immutable_proto(text).pieces
    ids = [p.id for p in pieces]
    spans = [[p.begin, p.end] for p in pieces]
    # Under #45 each byte covers the full source rune. SentencePiece assigns
    # the span to its final byte, so propagate it backwards within that rune.
    for j in reversed(range(len(ids) - 1)):
        start, end = spans[j]
        if (start == end == spans[j + 1][0] and tokenizer.is_byte(ids[j])
                and tokenizer.is_byte(ids[j + 1])):
            spans[j] = spans[j + 1]
    without_unknown = [i for i in ids if i != tokenizer.unk_id()]
    return [text, tokenizer.normalize(text), ids, spans,
            decoder.decode(without_unknown), decoder.decode(ids)]


def generate(directory):
    corpus = directory / "corpus.txt"
    corpus.write_text("\n".join(
        ["hello world", "the quick brown fox", "jumps over the lazy dog"] * 40
    ), encoding="utf-8")
    texts = inputs()
    for label, fallback, mode in itertools.product(
        ["<unk>", "X", "XY", "🐈🐕", "ab", "XYZ"],
        [False, True],
        ["plain", "prefix", "nfkc", "suffix"],
    ):
        sp.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(directory / "seed"),
            model_type="bpe", vocab_size=316 if fallback else 60,
            normalization_rule_name="nmt_nfkc" if mode == "nfkc" else "identity",
            add_dummy_prefix=mode != "plain", remove_extra_whitespaces=mode != "prefix",
            treat_whitespace_as_suffix=mode == "suffix", unk_piece=label,
            byte_fallback=fallback, minloglevel=2,
        )
        seed = (directory / "seed.model").read_bytes()
        for layout in ["zero", "explicit", "omitted"]:
            model = pb.ModelProto.FromString(seed)
            if layout != "zero":
                move_unknown(model, layout)
            data = model.SerializeToString()
            tokenizer = sp.SentencePieceProcessor(model_proto=data)
            # Use a separate decoder for Dart's two special-token policies.
            # Keep the literal UNKNOWN label when requested. After filtering
            # UNKNOWN, strip only the dummy prefix, not extra leading spaces.
            model.trainer_spec.unk_surface = label
            model.normalizer_spec.remove_extra_whitespaces = False
            decoder = sp.SentencePieceProcessor(model_proto=model.SerializeToString())
            name = f"{label.encode().hex()}-{layout}-{int(fallback)}-{mode}"
            (directory / f"{name}.model").write_bytes(data)
            rows = [reference(tokenizer, decoder, text) for text in texts]
            (directory / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        generate(Path(temp))
        subprocess.run(
            ["dart", "run", "scripts/check_bpe_unknown.dart", temp],
            cwd=Path(__file__).resolve().parents[1], check=True,
        )
