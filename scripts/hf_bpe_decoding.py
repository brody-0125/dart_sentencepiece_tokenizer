"""Check identical BPE ID sequences against tokenizers 0.23.3 and Dart 1.4.4."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import tokenizers

from hf_default_compatibility import GEMMA4_SHA
from hf_encoding_parity import ROOT, cases, models

HERE = Path(__file__).resolve().parent
NLLB = "NLLB_TOKENIZER_JSON"


def fixtures(nllb):
    paths = dict(models(nllb))
    for key in ["HF_GEMMA_TOKENIZER_JSON", "HF_LLAMA_TOKENIZER_JSON",
                "HF_SIGLIP2_TOKENIZER_JSON", NLLB]:
        yield key, paths[key]
    path = ROOT / ".dart_tool/fixtures" / GEMMA4_SHA
    if hashlib.sha256(path.read_bytes()).hexdigest() != GEMMA4_SHA:
        raise SystemExit("Gemma 4 SHA mismatch")
    yield "HF_GEMMA4_TOKENIZER_JSON", path


def id_rows(key, tokenizer):
    rows = [tokenizer.encode(x, y, add_special_tokens=add is not False).ids
            for _, x, y, add in cases()]
    if len(rows) != 1024:
        raise SystemExit("Unexpected case count")
    specials = sorted(i for i, token in tokenizer.get_added_tokens_decoder().items()
                      if token.special)
    if not specials:
        raise SystemExit(f"Missing special tokens for {key}")
    rows.extend([[], specials[:3], [specials[0]] * 2])
    if key != NLLB:
        # Decode bytes directly even when the encoder never emits these IDs.
        lead, tail, bad = [tokenizer.token_to_id(label)
                           for label in ("<0xC3>", "<0xA9>", "<0xFF>")]
        if None in (lead, tail, bad):
            raise SystemExit(f"Missing byte labels for {key}")
        rows.extend([[lead], [lead, tail], [lead, specials[0], tail], [lead, tail, bad]])
    return rows


def digest(rows, decoded):
    return hashlib.sha256(json.dumps([rows, decoded], separators=(",", ":")).encode()).hexdigest()


def run(driver, model, file):
    data = subprocess.check_output(["dart", str(HERE / driver), str(model), str(file)])
    return [json.loads(line) for line in data.rstrip(b"\n").split(b"\n")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nllb", type=Path)
    args = parser.parse_args()
    if tokenizers.__version__ != "0.23.3":
        raise SystemExit("Install tokenizers==0.23.3")
    golden = json.loads((HERE / "hf_bpe_decode_144.json").read_text())
    checked = 0
    for key, path in fixtures(args.nllb):
        tokenizer = tokenizers.Tokenizer.from_file(str(path))
        rows = id_rows(key, tokenizer)
        reference = [[tokenizer.decode(ids, skip_special_tokens=skip) for skip in (True, False)]
                     for ids in rows]
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "ids.json"
            file.write_text(json.dumps(rows))
            default, = run("check_default_decoding.dart", path, file)
            if digest(rows, default) != golden[key]:
                raise SystemExit(f"{key} default decoding differs from 1.4.4")
            direct, snapshot = run("check_hf_decoding.dart", path, file)
        for mode, actual in [("direct", direct), ("snapshot", snapshot)]:
            for ids, expected, got in zip(rows, reference, actual, strict=True):
                if expected != got:
                    raise SystemExit(f"{key} {mode} IDs {ids}: expected {expected!r}, got {got!r}")
        checked += 2 * len(rows)
        print(key, len(rows), "rows passed with skipSpecialTokens on and off", flush=True)
    print(f"{checked} decodes matched Python before and after snapshot restore, "
          "and default mode matched 1.4.4")


if __name__ == "__main__":
    main()
