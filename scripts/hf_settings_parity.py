"""Compare supported padding, templates and truncation with pinned Python tokenizers."""
import argparse
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import tokenizers as hf



def model():
    return hf.Tokenizer(hf.models.BPE(
        vocab={s: i for i, s in enumerate(["<unk>", "A", "B", "C", "X", "Y",
                                           "🫠", " ", "<s>", "</s>"])},
        merges=[], unk_token="<unk>"))


def groups():
    single = [("", None), ("A", None), ("ABC", None), ("A🫠B", None)]
    pairs = [("", ""), ("", "ABC"), ("ABC", ""), ("ABC", "XY"), ("XY", "ABC"),
             ("ABC", "XYA"), ("ABCAB", "X"), ("A", "XYABC"), ("🫠AB", "XYB")]
    examples = [(x, y, add) for x, y in single + pairs for add in (True, False)]
    for template in ("none", "simple", "special", "repeat"):
        for direction, strategy, budget in itertools.product(
                ("left", "right"), ("longest_first", "only_first", "only_second"),
                (0, 1, 2, 3, 4, 5, 6, 7)):
            tk = model()
            if template != "none":
                one, two = {"simple": ("$A", "$A $B:1"),
                            "special": ("<s> $A </s>", "<s> $A </s> $B:1 </s>:1"),
                            "repeat": ("$A $A", "$A $B:1 $A")}[template]
                tk.post_processor = hf.processors.TemplateProcessing(
                    single=one, pair=two, special_tokens=[("<s>", 8), ("</s>", 9)])
            limit = budget + (3 if template == "special" else 0)
            tk.enable_truncation(max_length=limit, strategy=strategy, direction=direction)
            if budget % 2:
                tk.enable_padding(direction=direction, length=9, pad_token="<unk>", pad_type_id=3)
            yield f"{template}/{direction}/{strategy}/{limit}", tk, examples
    for pattern in (r'\s+', r'\S', r'[\s]', r'[\S]', r'[^\s]', r'\\s', r'[\s.]', '.'):
        tk = model()
        tk.normalizer = hf.normalizers.Replace(hf.Regex(pattern), "X")
        yield pattern, tk, [(s, None, False) for s in
                            ("A\x85B", "A\ufeffB", "🫠\t B", "\r\n", r'\s', ".\u2028", "")]
    for direction in ("left", "right"):
        tk = model()
        tk.enable_padding(direction=direction, pad_to_multiple_of=4, pad_token="<unk>")
        yield "multiple/" + direction, tk, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if hf.__version__ != "0.23.3":
        raise SystemExit("Install tokenizers==0.23.3")
    specs, rows = [], []
    for group, tk, inputs in groups():
        specs.append({"spec": json.loads(tk.to_str()), "inputs": inputs})
        for x, y, add in inputs:
            try:
                e = tk.encode(x, y, add_special_tokens=add)
                ref = [tk.normalizer.normalize_str(x) if tk.normalizer else x,
                       e.ids, list(map(list, e.offsets)), e.tokens, e.type_ids, e.special_tokens_mask,
                       e.sequence_ids, e.word_ids, e.attention_mask]
            except Exception as exc:
                if "Second sequence not provided" in str(exc):
                    ref = "error:missing-second"
                elif "Sequence to truncate too short" in str(exc):
                    ref = "error:too-short"
                else:
                    raise
            rows.append(dict(group=group, text=x, pair=y, add=add, python=ref))
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "settings.json"
        file.write_text(json.dumps(specs))
        output = subprocess.check_output(["dart", str(Path(__file__).with_name("check_hf_settings.dart")), str(file)])
    for row, actual in zip(rows, output.rstrip(b'\n').split(b'\n'), strict=True):
        row["dart"] = json.loads(actual)
    if len(rows) != 5100:
        raise SystemExit("Incomplete settings matrix")
    if args.report:
        args.report.write_text(json.dumps(rows))
    mismatches = [r for r in rows if r["dart"] != r["python"]]
    errors = sum(isinstance(r["python"], str) for r in rows)
    print(f"Matched {len(rows) - len(mismatches)}/{len(rows)} including {errors} expected errors")
    if mismatches:
        for row in mismatches[:3]:
            print(row)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
