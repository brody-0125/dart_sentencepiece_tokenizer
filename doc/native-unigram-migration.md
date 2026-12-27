# Upgrading Native Unigram from 1.4.3

Use this guide when loading a SentencePiece **Unigram** protobuf with
`SentencePieceTokenizer.fromBytes`, `fromModelFile` or `fromModelFileSync`.
The file may end in `.model` or `.spm`. Native BPE and Hugging Face
`tokenizer.json` follow [separate rules](../README.md#compatibility-matrix).

## Token IDs and counts

With byte fallback disabled, each uninterrupted run of unknown characters
now produces one unknown ID. A recognized piece ends the run. The unknown
ID comes from the model's unknown piece and can vary across models.

For example, the [T5 model used by Aaalice](https://github.com/Aaalice233/Aaalice_NAI_Launcher/blob/599f78642c42e3b16e33c5d84988efd459d4e25d/assets/data/tokenizers/t5_spiece.model)
uses ID `3` for `▁` and ID `2` for `<unk>`. With default configuration,
compare `tokenizer.encode('中文 文字', addSpecialTokens: false)`.

| Result | 1.4.3 | After upgrading |
| --- | --- | --- |
| IDs | `[3, 2, 2, 3, 2, 2]` | `[3, 2, 3, 2]` |
| Token count | 6 | 4 |

The space separates two unknown runs. Each run now occupies one position
in the input tensor. A fixed token budget may therefore admit more text.

## Source offsets and byte fallback

Offsets are half-open ranges in Unicode code points (Dart runes) in the
original input. In the example above, the two unknown spans are `(0, 2)`
and `(3, 5)`. Recompute stored spans even when the ID sequence is unchanged.
Convert rune positions to UTF-16 indices before using Dart's `substring`
on text containing supplementary characters.

With byte fallback enabled, unknown characters can produce multiple byte
IDs. Each byte carries the span of its own character. For example, when
`中` falls back to its three UTF-8 bytes in `a中b`, all three spans are
`(1, 2)`.

## Literal pieces and whitespace

| Input or setting | Behavior after upgrading |
| --- | --- |
| Literal reserved, unused or byte labels | Only normal and user-defined pieces match plain text. Typing `<0x41>` does not inject the byte for `A`. Reserved pieces remain available by ID. |
| User-defined symbols | A model-defined symbol takes precedence over character substitutions at its position. |
| Leading spaces | With `add_dummy_prefix` enabled, the prefix is added even when leading spaces are preserved. Check any extra space your application prepends as a workaround. |
| Tabs and other whitespace | Folding applies to U+0020 after character mapping. An identity map preserves a tab. A map that converts tabs to spaces allows them to be folded. |
| Trailing literal `▁` | Trailing markers are trimmed when both `remove_extra_whitespaces` and `escape_whitespaces` are enabled. |

## Upgrade checks

1. Compare both versions using the same model bytes, preprocessing and
   special-token settings. Include adjacent unknown characters, emoji,
   reserved labels, leading spaces and inputs near the truncation limit.
2. Compare IDs, counts, offsets and attention masks. For translation,
   check the final IDs after mapping pieces through the model vocabulary.
   For prompt counters, refresh cached counts and check limit warnings.
3. If embedding inputs change, compare retrieval results against the
   existing index. Re-embed affected documents before switching queries
   to the new tokenizer if the vectors are incompatible.
4. To adopt the new rules in a saved tokenizer, reload the original
   protobuf, reapply runtime token additions and save a new snapshot with
   `toJson()`. Snapshots without `native_unigram` retain legacy matching.
   Keep the previous snapshot and package lockfile for rollback.
