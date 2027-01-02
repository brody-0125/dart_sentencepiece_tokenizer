"""Check default encodings against published 1.4.4. Offsets intentionally change in #78."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from hf_encoding_parity import ROOT, models, cases, boundary_cases, FIELDS

GEMMA4_SHA = "91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc"


def digests(fixtures, inputs, lines):
    results = {}
    for key, _ in fixtures:
        digest = hashlib.sha256()
        for case in inputs:
            fields = json.loads(next(lines))
            if len(fields) != len(FIELDS):
                raise ValueError("Invalid encoding")
            del fields[FIELDS.index("offsets")]
            digest.update(json.dumps([case, fields], separators=(",", ":")).encode())
        results[key] = digest.hexdigest()
    if next(lines, None) is not None:
        raise ValueError("Extra encoding rows")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nllb", type=Path)
    args = parser.parse_args()
    fixtures = list(models(args.nllb))
    manifest = json.loads((ROOT / "test/fixtures/manifest.json").read_text())
    extra = {f["env"]: f["sha256"] for m in manifest.values() for f in m["files"]
             if f["env"].endswith("_MODEL")}
    extra["HF_GEMMA4_TOKENIZER_JSON"] = GEMMA4_SHA
    for name, digest in sorted(extra.items()):
        path = ROOT / ".dart_tool/fixtures" / digest
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"SHA mismatch for {name}")
        fixtures.append((name, path))
    inputs = list(cases()) + list(boundary_cases())
    golden = json.loads(Path(__file__).with_name("hf_default_144.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "inputs.json"
        file.write_text(json.dumps(inputs))
        driver = Path(__file__).with_name("check_hf_encoding.dart")
        data = subprocess.check_output(["dart", str(driver), "default", str(file),
                                        *(("native:" if name.endswith("_MODEL") else "") + str(path)
                                          for name, path in fixtures)])
    actual = digests(fixtures, inputs, iter(data.rstrip(b"\n").split(b"\n")))
    if actual != golden:
        failed = [k for k in set(actual) | set(golden) if actual.get(k) != golden.get(k)]
        raise SystemExit(f"Default encoding regression in {sorted(failed)}")
    print(f"Default encodings matched 1.4.4 for {len(inputs)*len(fixtures)} rows except offsets")


if __name__ == "__main__":
    main()
