"""Run python scripts/hf_bpe_parity.py [path/to/NLLB/tokenizer.json] after dart pub get."""

import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import tokenizers


def inputs(alphabet, length):
    return ["".join(parts) for n in range(length + 1)
            for parts in itertools.product(alphabet, repeat=n)]


def check(directory, name, spec, texts, nllb=False):
    # Rebuild for every flag to avoid reusing the Python BPE cache.
    ref = tokenizers.Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
    rows = []
    for text in texts:
        result = ref.encode(text, add_special_tokens=False)
        rows.append([text, result.ids, result.offsets])
    data = {"flag": spec["model"].get("fuse_unk"), "rows": rows}
    if not nllb:
        data["tokenizer"] = spec
    (directory / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def generate(directory):
    texts = inputs("ab한Xλ🫠", 4)
    for flag in [True, False, None]:
        for mode in ["ordinary", "literal", "bytes"]:
            unk = "X" if mode == "literal" else "<unk>"
            vocab = {"a": 0, "b": 1, "한": 2, unk: 3, "한a": 4, "ab": 5}
            if mode == "bytes":
                vocab.update({f"<0x{i:02X}>": 6 + i for i in range(256)})
            model = {"type": "BPE", "unk_token": unk, "vocab": vocab,
                     "merges": ["한 a", "a b"], "byte_fallback": mode == "bytes"}
            if flag is not None:
                model["fuse_unk"] = flag
            spec = {"normalizer": {"type": "Sequence", "normalizers": []},
                    "model": model}
            check(directory, f"{mode}-{flag}", spec, texts)

    if len(sys.argv) == 2:
        raw = Path(sys.argv[1]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != (
            "e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665"
        ):
            raise ValueError("Unexpected NLLB tokenizer SHA-256")
        spec = json.loads(raw)
        texts = sorted(set(inputs(["a", "한", "ab", "🫠", "🫠🫠", "b"], 3))
                       | {"한글🫠🫠", "🫠" * 128 + "b"})
        for flag in [True, False]:
            spec["model"]["fuse_unk"] = flag
            check(directory, f"NLLB-{flag}", spec, texts, nllb=True)


if __name__ == "__main__":
    if tokenizers.__version__ != "0.23.3" or len(sys.argv) > 2:
        raise SystemExit("Requires tokenizers==0.23.3 and at most one NLLB path")
    with tempfile.TemporaryDirectory() as tmp:
        generate(Path(tmp))
        subprocess.run(["dart", str(Path(__file__).with_name("check_hf_bpe.dart")),
                        tmp, *sys.argv[1:]], check=True)
