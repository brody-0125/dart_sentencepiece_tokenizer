# Compare Dart token IDs with Python SentencePiece

From the checkout, run `dart pub get`, then in a Python 3.10+ virtual environment:

```sh
python -m pip install sentencepiece==0.2.1
python scripts/python_parity.py --strict /path/to/sentencepiece.model /path/to/t5_spiece.model
```

The [script](../scripts/python_parity.py) checks exact ID sequences with BOS
and EOS disabled. It covers empty input, ASCII, repeated spaces, line breaks,
Korean, Chinese, decomposed accents, emoji and adjacent private-use characters.
Whether a character is unknown depends on the vocabulary. Omit `--strict` to
inspect differences without failing on a mismatch.

## Local baseline on develop at e5da2d2

Python sentencepiece 0.2.1 · special tokens off

| Model | SHA-256 | Exact ID sequences | Mismatching cases |
|---|---|---|---|
| sentencepiece.model | d6daa52d93d7aad10e8388bd526c4e501d914b47177398d1d9621f1fe48438c7 | 9/9 | — |
| t5_spiece.model | d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86 | 9/9 | — |

The ratio counts matching inputs, not individual tokens. The comparison
does not cover decoding, offsets, JSON loaders or all byte-fallback paths.
Run `dart test test/native_unigram_unknown_test.dart` for targeted fallback
coverage. See [the 1.4.3 differences](https://github.com/brody-0125/dart_sentencepiece_tokenizer/issues/68)
and the [Unigram migration notes](native-unigram-migration.md) before relying
on a published version. The small corpus does not settle the BPE edge cases.
