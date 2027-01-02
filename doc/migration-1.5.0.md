# Upgrading from 1.4.x to 1.5.0

Keep the same model revision, loader and options when you first upgrade.
Check the output your application consumes before changing encoding modes.
The SDK requirement remains Dart 3.10.7 or later in the 3.x series.
If your dependency already uses a caret constraint such as `^1.4.4`, a
dependency update can select 1.5.0. Check the resolved version in
`pubspec.lock` when comparing results.

## What to check first

| Starting version | Check | Example from the pinned models |
| --- | --- | --- |
| 1.4.4 | Recompute stored offsets used for highlights, annotations or splitting. | XLM-R keeps the same token ID for decomposed Hangul but changes its source range. |
| 1.4.3 or earlier | Also compare IDs, lengths and masks, especially for unknown runs and native whitespace. | Native T5 encodes `한글` as `[3, 2]` instead of `[3, 2, 2]` in 1.4.3. |
| 1.4.2 or earlier | Also check byte decoding, literal special tokens and runtime vocabulary additions. | Native EmbeddingGemma can recognize `<s>` as a single user-defined symbol, including after restoring an older snapshot. |
| 1.4.0 or 1.4.1 | Include repeated spaces, tabs, newlines and literal Metaspace markers. | NLLB encodes `▁` as `[248059]` instead of `[]` in 1.4.1. |

The earlier differences include fixes already released in 1.4.2–1.4.4.
See the [native Unigram guide](native-unigram-migration.md),
[native BPE notes](../README.md#native-bpe-whitespace-and-user-defined-symbols)
and [release history](../CHANGELOG.md).

### Source offsets

The pinned XLM-R tokenizer returns `[0, 170252, 2]` for all three spellings
of `한글` below in both versions. The middle token's offset depends on the
exact input. Each row lists Unicode code points in hexadecimal.

| Input | Rune count | 1.4.4 | 1.5.0 default |
| --- | ---: | --- | --- |
| `D55C AE00` | 2 | (0, 2) | (0, 2) |
| `1112 1161 11AB AE00` | 4 | (0, 2) | (0, 4) |
| `1112 1161 11AB 1100 1173 11AF` | 6 | (0, 2) | (0, 4) |

Offsets are half-open rune ranges. A Precompiled normalizer can map several
input runes to one output rune. In the last row the range ends before the
final two runes. Check the selected text before using these offsets for
highlights. Dart's `substring` uses UTF-16 indices, so slice the runes
directly when working with the original offset policy. The following helper
returns the first nonempty source span as text.

```dart
String? firstSpan(SentencePieceTokenizer tokenizer, String input) {
  final encoding = tokenizer.encode(input, addSpecialTokens: false);
  for (final (start, end) in encoding.offsets) {
    if (start < end) {
      return String.fromCharCodes(input.runes.skip(start).take(end - start));
    }
  }
  return null;
}
```

## Choose how to load the model

- **Native SentencePiece** — Continue using `fromBytes` or `fromModelFile`
  with your existing `SentencePieceConfig`. The HF options apply to HF JSON.
- **Original HF JSON** — Existing `TokenizerJsonLoader` calls auto-detect
  the format and use the defaults. Use `HuggingFaceTokenizerLoader` to
  select a different mode or offset policy.
- **Package snapshot** — Use `TokenizerJsonLoader` to restore the saved
  configuration. Return to the source model to change the HF policies.

Run [the offline example](../example/migrate_1_5.dart) from a checkout.

```sh
dart pub get
dart run example/migrate_1_5.dart
```

The example gives `ab` a vocabulary ID but supplies no merge rules.
For `abxx`, the default yields `[3, 0, 0]`. HF mode respects the empty
merge list and `fuse_unk: true`, yielding `[1, 2, 0]`. This is why a mode
switch can change cached inputs even with identical model bytes.

For a real HF file, choose one of these calls based on the output you need.
Here `sourceJson` is the original HF file's contents. All snippets use
`import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';`.

```dart
// Existing 1.4.4 call. Defaults to dartDefault and original.
final current = HuggingFaceTokenizerLoader.fromJsonString(sourceJson);

// HF encoding with source positions for highlighting.
final highlights = HuggingFaceTokenizerLoader.fromJsonString(
  sourceJson,
  compatibilityMode: HfCompatibilityMode.huggingFace,
  offsetPolicy: OffsetPolicy.original,
);

// Compare both IDs and Precompiled offset accounting with tokenizers 0.23.3.
final comparison = HuggingFaceTokenizerLoader.fromJsonString(
  sourceJson,
  compatibilityMode: HfCompatibilityMode.huggingFace,
  offsetPolicy: OffsetPolicy.huggingFace,
);
```

Changing only `offsetPolicy` preserves token IDs. It does not restore the
old offset bug. Leave `config` unset to use the HF model's template in HF
mode. An explicit `SentencePieceConfig` overrides that template.

In HF BPE mode, byte encoding requires `model.byte_fallback: true`. With
the flag omitted, only the default mode infers it from a ByteFallback
decoder. HF BPE looks up uppercase byte labels in the model vocabulary.
For example, encoding `é` through fallback requires both `<0xC3>` and
`<0xA9>`. Lowercase aliases do not satisfy this check.

Before opting in, check your JSON decoder. For those same IDs, HF BPE
returns `<0xC3> <0xA9>` without a decoder, `<0xC3><0xA9>` with `Fuse` and
`é` with `ByteFallback`. Default mode keeps the 1.4.4 decoding behavior.
Compare decoded text with your application's `skipSpecialTokens` setting.
See the [HF loader reference](../README.md#choosing-hf-encoding-and-offset-behavior)
for supported decoder steps.

## Snapshots and rollback

Keep the original model and the previous snapshot under distinct paths.
`toJson()` writes a package snapshot. Overwriting the source
`tokenizer.json` would remove the file needed to choose a new policy.

| Snapshot | 1.5.0 reader | 1.4.4 reader |
| --- | --- | --- |
| 1.0 from 1.4.x | Loads without saved padding or truncation. Reapply your settings. | Loads without those settings. |
| 1.1 from native or default mode | Restores padding and truncation. | Can load the file but ignores these settings. |
| 1.2 from HF mode | Restores HF policies, runtime settings, BPE rules and decoder settings. | Rejects the file with `FormatException`. |

If you used a development build that saved an HF BPE snapshot without
`hf_bpe_decoder`, reload the original `tokenizer.json` and save a new snapshot.

In a rollback check, the same 1.1 snapshot of the pinned SigLIP2 tokenizer
encoded `𐐀🫠` to length 64 in 1.5.0 and length 3 in 1.4.4. If your
inference model requires fixed-width inputs, explicitly set the same
padding and truncation after loading in both versions. Use the values
from your model. This example assumes right padding to 64 with pad ID 0.

```dart
final fixed = TokenizerJsonLoader.fromJsonString(snapshot)
  ..enablePadding(length: 64, padTokenId: 0, padToken: '<pad>')
  ..enableTruncation(maxLength: 64);
```

If your application expects to manage lengths itself, clear both settings
on the restored instance before encoding.

```dart
final variable = TokenizerJsonLoader.fromJsonString(snapshot)
  ..noPadding()
  ..noTruncation();
```

## Before deploying

1. Capture IDs, masks, lengths, offsets and decoded text with your current
   version. Include your prompt prefixes, pairs, special tokens, long
   inputs and padding settings.
2. Run the same inputs with 1.5.0 and compare both the original model
   and any snapshot you serve. Check that offsets select the intended
   text. If IDs differ, verify the affected token counts, chunks and
   embeddings before reusing an index.
3. Store new snapshots separately by model revision, package version
   and settings. Test rollback with the previous package and its own
   snapshot. Retain the original model and any runtime token additions.

The default-mode comparison against 1.4.4 covered 3,936 single and paired
cases per model across 12 pinned files. IDs and masks matched in all
47,232 rows. Offsets differed in 7,044 rows across HF E5, T5, XLM-R,
MiniLM and NLLB. These counts describe the test corpus. The
[default regression check](../scripts/hf_default_compatibility.py)
deliberately excludes offsets, so check your stored spans separately.
