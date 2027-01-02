# dart_sentencepiece_tokenizer

![CI](https://github.com/brody-0125/dart_sentencepiece_tokenizer/actions/workflows/ci.yml/badge.svg)
[![Pub Monthly Downloads](https://img.shields.io/pub/dm/dart_sentencepiece_tokenizer)](https://pub.dev/packages/dart_sentencepiece_tokenizer)
![Dart](https://img.shields.io/badge/Dart-3.10.7+-0175C2.svg?logo=dart)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Compatible-FF6600)

A lightweight, pure Dart implementation of SentencePiece tokenizer. Load SentencePiece `.model` files in Flutter, on the web or on a server without FFI or native libraries. Supports BPE, Unigram and selected Hugging Face `tokenizer.json` pipelines.

**New in 1.5.0** — Choose Hugging Face tokenization and offset handling
independently. Existing loaders keep their default encoding behavior.
[Upgrade from 1.4.x](#upgrading-from-14x-to-150) · [Migration guide](doc/migration-1.5.0.md) · [Changelog](CHANGELOG.md)

## Contributors

- [Sasha Denisov (@DenisovAV)](https://github.com/DenisovAV)
- [View all contributors](https://github.com/brody-0125/dart_sentencepiece_tokenizer/graphs/contributors)

## Features

- **Pure Dart** - Zero dependencies, works everywhere (Flutter, Server, CLI, Web)
- **Memory Efficient** - Typed arrays (`Int32List`, `Uint8List`) for 50-70% memory reduction
- **BPE & Unigram** - Supports both algorithms used by Gemma and Llama models
- **Optimized BPE** - O(1) merge operations with linked list and merge caching
- **Full API** - Encoding, decoding, padding, truncation, offset mapping
- **Batch Processing** - Sequential and parallel (Isolate-based) batch encoding
- **Streaming API** - HuggingFace TextStreamer compatible for real-time LLM output
- **HuggingFace Compatible** - JSON serialization, dynamic token addition, tokenize() API
- **HuggingFace tokenizer.json** - Load SentencePiece BPE/Unigram tokenizers, including Precompiled normalizers, Metaspace pipelines, and Gemma-compatible `Split` metadata
- **CI/CD** - GitHub Actions with format check, lint, multi-version testing, and pinned Hugging Face fixture coverage
- **Well Tested** - Offline unit tests and pinned Hugging Face and native SentencePiece regressions

## Compatibility matrix

[Model fixtures](doc/supported-models.md) · [Choosing a tokenizer](doc/tokenizer-comparison.md)

Choose the loader by file format. Model names alone do not identify the
tokenization algorithm or the preprocessing pipeline.

| Source | Loader | Support and limits |
| --- | --- | --- |
| SentencePiece Unigram (`.model`, `.spm`) | `SentencePieceTokenizer.fromBytes` or `fromModelFile` | Native normalization, unknown runs and byte fallback. [Check output changes when upgrading](doc/native-unigram-migration.md). |
| SentencePiece BPE (`.model`, `.spm`) | `SentencePieceTokenizer.fromBytes` or `fromModelFile` | Native BPE merges, user-defined symbols and byte fallback. [Check whitespace handling when upgrading](#native-bpe-whitespace-and-user-defined-symbols). |
| Hugging Face Unigram (`tokenizer.json`) | `HuggingFaceTokenizerLoader` or `TokenizerJsonLoader` | `model.vocab` contains `[token, score]` pairs. `model.byte_fallback` controls encoding independently of the decoder. |
| Hugging Face BPE (`tokenizer.json`) | `HuggingFaceTokenizerLoader` or `TokenizerJsonLoader` | Requires a token-to-ID object. Array vocabularies are unsupported. Merge entries accept strings or pairs. |
| Package JSON snapshot (`toJson()`) | `TokenizerJsonLoader` | Restores the settings recorded at export. [Check snapshot versions and rollback behavior](#json-snapshot-compatibility). |

Both Hugging Face loaders support a [subset of pipeline components](#huggingface-tokenizerjson-loading).
For example, the standalone `NFC` normalizer is unsupported. A supported
model type alone does not guarantee that the entire JSON file will load.

## Installation

Requires Dart SDK `>=3.10.7 <4.0.0`. CI tests Dart 3.10 through
3.14 and the latest stable SDK.

```yaml
dependencies:
  dart_sentencepiece_tokenizer: ^1.5.0
```

## Upgrading from 1.4.x to 1.5.0

Keep your current model revision, loader and options for the first comparison.
The dependency constraint `^1.4.4` allows 1.5.0. Check the resolved version
in `pubspec.lock` after updating dependencies.

- **From 1.4.4** — Recompute saved source offsets. In 47,232 comparisons
  across 12 pinned models, default IDs and masks matched, while offsets
  differed in 7,044 cases. Default BPE decoding matched in 10,302 comparisons
  across five pinned models.
- **From 1.4.0–1.4.3** — Compare IDs, lengths and decoded text on your own
  inputs before reusing cached token counts or an embedding index. Include
  any snapshots your app loads.
- **If you save snapshots** — 1.5.0 restores padding and truncation settings
  from new snapshots. Keep the old files for rollback.

For HF JSON, the default settings are `HfCompatibilityMode.dartDefault`
and `OffsetPolicy.original`. Opting into HF mode can change IDs and input
lengths. To compare both modes while keeping source offsets for highlighting,
load the same original `tokenizer.json` string twice.

```dart
final defaults = HuggingFaceTokenizerLoader.fromJsonString(sourceJson);
final hf = HuggingFaceTokenizerLoader.fromJsonString(
  sourceJson,
  compatibilityMode: HfCompatibilityMode.huggingFace,
  offsetPolicy: OffsetPolicy.original,
);
const input = 'Hello, world!';
print(defaults.encode(input).ids);
print(hf.encode(input).ids);
```

See the [configuration table](#choosing-hf-encoding-and-offset-behavior)
and [migration guide](doc/migration-1.5.0.md) for version-specific checks.
From a repository checkout, run
[`dart run example/migrate_1_5.dart`](example/migrate_1_5.dart) to compare
both modes and restore a snapshot without downloading a model.

## Quick Start

### Flutter assets (mobile and web)

Register the model under the existing Flutter section of your app's
`pubspec.yaml` and run `flutter pub get`.

```yaml
flutter:
  assets:
    - assets/tokenizer.model
```

```dart
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:flutter/services.dart';

Future<SentencePieceTokenizer> loadTokenizer() async {
  final data = await rootBundle.load('assets/tokenizer.model');
  return SentencePieceTokenizer.fromBytes(
    data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
  );
}
```

Call `final tokenizer = await loadTokenizer();` after Flutter binding
initialization. Reuse it for subsequent calls to `tokenizer.encode(text).ids`.
See [Flutter integration](doc/flutter-integration.md) for loading and
[Python compatibility](doc/python-compatibility.md) for token ID checks.

### Dart file system

```dart
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

void main() {
  // Load tokenizer with Llama config (BOS only)
  final tokenizer = SentencePieceTokenizer.fromModelFileSync(
    'tokenizer.model',
    config: SentencePieceConfig.llama,
  );

  // Encode text
  final encoding = tokenizer.encode('Hello, world!');
  print(encoding.tokens); // [<s>, ▁Hello, ,, ▁world, !]
  print(encoding.ids);    // [1, 15043, 29892, 3186, 29991]

  // Decode back to text
  final text = tokenizer.decode(encoding.ids, skipSpecialTokens: true);
  print(text); // Hello, world!
}
```

## Usage

### Single Text Encoding

```dart
final encoding = tokenizer.encode('Hello world');

print(encoding.tokens);           // Token strings
print(encoding.ids);              // Token IDs (Int32List)
print(encoding.attentionMask);    // Attention mask (Uint8List)
print(encoding.typeIds);          // Type IDs (Uint8List)
print(encoding.offsets);          // Character offsets [(start, end), ...]
print(encoding.wordIds);          // Word indices
print(encoding.sequenceIds);      // Sequence indices (0, 1, or null)

// Without special tokens
final raw = tokenizer.encode('Hello', addSpecialTokens: false);
```

> **Note:** Input text exceeding 500,000 characters throws `ArgumentError` to prevent OOM.

### Sentence Pair Encoding

```dart
// For QA, NLI, sentence similarity tasks
final encoding = tokenizer.encodePair(
  'What is machine learning?',
  'Machine learning is a subset of AI.',
);

print(encoding.typeIds);     // [0,0,0,0,0,0, 1,1,1,1,1,1,1]
print(encoding.sequenceIds); // [null,0,0,0,0,null, 1,1,1,1,1,1,null]

// With truncation
final truncatedPair = tokenizer.encodePair(
  longQuestion,
  longAnswer,
  maxLength: 512,
  strategy: TruncationStrategy.longestFirst,
);
```

### Batch Encoding

```dart
// Sequential batch
final encodings = tokenizer.encodeBatch(['Hello', 'World', 'Test']);

// Batches of 8+ use isolates when there are no added-token rules.
final parallel = await tokenizer.encodeBatchParallel(texts);

// Pair batch
final pairs = [('Q1', 'A1'), ('Q2', 'A2')];
final pairEncodings = tokenizer.encodePairBatch(pairs, maxLength: 256);
```

### Padding

```dart
// Fluent API
final tokenizer = SentencePieceTokenizer.fromModelFileSync('model.model')
  ..enablePadding(length: 512, direction: SpPaddingDirection.right);

// Or pad to longest in batch
tokenizer.enablePadding(); // Auto-pads to longest

// Manual padding
final padded = encoding.withPadding(
  targetLength: 128,
  padTokenId: tokenizer.vocab.padId,
  padOnRight: true,
);

// Pad to multiple of N
final rounded = encoding.withPaddingToMultipleOf(
  multiple: 8,
  padTokenId: tokenizer.vocab.padId,
);
```

### Truncation

```dart
// Fluent API
final tokenizer = SentencePieceTokenizer.fromModelFileSync('model.model')
  ..enableTruncation(maxLength: 512, direction: SpTruncationDirection.right);

// Manual truncation
final truncated = encoding.withTruncation(
  maxLength: 64,
  preserveSpecialTokens: true,
);

// Truncation strategies for pairs
final (truncA, truncB) = Encoding.truncatePair(
  encodingA: encodingA,
  encodingB: encodingB,
  maxLength: 128,
  strategy: TruncationStrategy.longestFirst,
);
```

**Truncation Strategies:**
- `longestFirst` - Remove from longest sequence iteratively
- `onlyFirst` - Truncate first sequence only
- `onlySecond` - Truncate second sequence only
- `doNotTruncate` - No truncation

### Offset Mapping

Offsets are half-open ranges `[start, end)` in Unicode code points (Dart
`runes`). For example, if `😀` in `a😀b` falls back to four UTF-8 byte tokens,
all four have the span `(1, 2)` and `b` starts at position 2.
For text that contracts during normalization, see the
[Hangul example and rune slicing helper](doc/migration-1.5.0.md#source-offsets).

```dart
final encoding = tokenizer.encode('Hello world');

// Character position -> Token index
final tokenIdx = encoding.charToToken(6); // 'w' -> token index

// Token index -> Character span
final (start, end) = encoding.tokenToChars(1)!; // token -> (0, 5)

// Word index -> Token span
final (startToken, endToken) = encoding.wordToTokens(0)!;

// Token -> Word index
final wordIdx = encoding.tokenToWord(1);

// Token -> Sequence index (0, 1, or null for special tokens)
final seqIdx = encoding.tokenToSequence(1);
```

### Vocabulary Access

> **Note:** Default special token IDs (`unkId=0, bosId=1, eosId=2, padId=-1`) follow the
> [google/sentencepiece proto spec](https://github.com/google/sentencepiece/blob/master/src/sentencepiece_model.proto).
> Some models use different values (e.g. Gemma: `pad=0, eos=1, bos=2`), which are
> automatically parsed from the model file at load time.

```dart
print(tokenizer.vocabSize);     // 32000
print(tokenizer.vocab.unkId);   // 0
print(tokenizer.vocab.bosId);   // 1
print(tokenizer.vocab.eosId);   // 2
print(tokenizer.vocab.padId);   // -1 (if not defined)

// Token <-> ID conversion
tokenizer.convertTokensToIds(['▁hello', '▁world']); // [15043, 3186]
tokenizer.convertIdsToTokens([15043, 3186]);         // ['▁hello', '▁world']

// Check if token exists
tokenizer.vocab.contains('▁hello'); // true

// Get vocabulary map (HuggingFace compatible)
final vocabMap = tokenizer.getVocab(); // Map<String, int>
final vocabWithAdded = tokenizer.getVocab(withAddedTokens: true);
```

### HuggingFace-Compatible Tokenize

```dart
// Returns List<String> instead of Encoding (HuggingFace compatible)
final tokens = tokenizer.tokenize('Hello world');
print(tokens); // ['▁Hello', '▁world']

// Batch tokenization
final tokensBatch = tokenizer.tokenizeBatch(['Hello', 'World']);
```

### Dynamic Token Addition

```dart
// Add new tokens to vocabulary
final added = tokenizer.addTokens(['[CUSTOM1]', '[CUSTOM2]']);
print('Added $added tokens');

// Add special tokens
tokenizer.addSpecialTokens({
  'pad_token': '[PAD]',
  'mask_token': '[MASK]',
  'cls_token': '[CLS]',
  'sep_token': '[SEP]',
});

// Check added tokens
print(tokenizer.getAddedVocab()); // {'[CUSTOM1]': 32000, ...}
print(tokenizer.isAddedToken('[CUSTOM1]')); // true
```

### JSON Serialization

Save a package snapshot under a separate filename. Keep the original
Hugging Face `tokenizer.json` to reload the model with different options.

```dart
// File round trip
await tokenizer.saveToJson('tokenizer.snapshot.json');
final loaded = await TokenizerJsonLoader.fromJsonFile('tokenizer.snapshot.json');

// In-memory round trip
final snapshot = tokenizer.toJson();
final restored = TokenizerJsonLoader.fromJsonString(snapshot);
```

Both routes preserve the selected mode and offset policy. Check
[snapshot compatibility](#json-snapshot-compatibility) before sharing
files across package versions.

### HuggingFace tokenizer.json Loading

Load SentencePiece-based tokenizers directly from HuggingFace `tokenizer.json` format, including multilingual models such as XLM-R and MiniLM that distribute their normalizer, pre-tokenizer, and post-processor configuration in JSON.

```dart
// Auto-detect the format. HF source files use the default settings.
final tokenizer = await TokenizerJsonLoader.fromJsonFile('tokenizer.json');

// Opt in to HF encoding while retaining original source positions.
final hf = await HuggingFaceTokenizerLoader.fromJsonFile(
  'tokenizer.json',
  compatibilityMode: HfCompatibilityMode.huggingFace,
  offsetPolicy: OffsetPolicy.original,
);
```

Use `HuggingFaceTokenizerLoader` to select the two policies when loading
the original HF JSON from a file, string or map. For Flutter, see
[loading an HF asset](doc/flutter-integration.md#hugging-face-json-assets).
An explicit `config` overrides the model's special-token template.

**Supported features:**
- Unigram and BPE model types
- BPE `merges` entries in both legacy string and `[left, right]` pair formats
- Special token detection (unk, bos, eos, pad)
- Ordered `Precompiled`, `Replace` and `Prepend` operations, including nested sequences
- `WhitespaceSplit` and `Metaspace` pre-tokenizers, including current and legacy configuration fields
- The Gemma-family no-op `Split` form when the normalizer has already converted literal spaces to `▁`
- `TemplateProcessing` BOS/EOS post-processing with declared special-token IDs
- Tokenizer-level padding and truncation settings, preserving post-processor special tokens
- Unigram consecutive unknown-token fusion (`fuse_unk`)
- Independent Unigram byte fallback and decoder configuration
- Added tokens beyond base vocabulary

Ordered normalizers carry half-open original rune offsets through every edit.
For example, deleting `^A` from `AA` leaves `(1, 2)`, while deleting `A$`
leaves `(0, 1)`. Replace output inherits the final matched rune. A zero-width
match inherits the preceding rune or `(0, 0)` at the start. Prepend uses the
first surviving rune. Precompiled maps align positionally and repeat the
last input span on expansion. Native SentencePiece keeps its own boundaries.

When loading HF JSON, `dartDefault` keeps the 1.4.4 whitespace flags for
pipelines without Precompiled. Standalone replacements and prepends run in
order in `huggingFace` mode. For example, the default Llama prefix reuses a
leading space. HF mode prepends a marker and replaces every space separately.
In ordered replacements, the default uses Dart's UTF-16 regular expressions.
A dot can match each half of an emoji, and both halves keep the same source
rune span. A partial match can leave an unpaired surrogate in the output.
HF mode treats the supplementary character as one rune.

#### Choosing HF encoding and offset behavior

The HF loader takes two independent settings. Choose the encoding behavior
before caching token IDs. Choose the offset policy for the consumer of those
IDs. Snapshots and parallel workers preserve both settings. Native models
keep their own normalization and alignment.

| `compatibilityMode` | `offsetPolicy` | Use case | Pre-release `HfPrecompiledMode` |
|---|---|---|---|
| `dartDefault` | `original` | Default. Use the 1.4.4 encoding rules with updated source spans | `compatible` |
| `huggingFace` | `original` | HF encoding with source positions for highlighting | `grapheme` |
| `huggingFace` | `huggingFace` | Compare encodings and offsets with Python tokenizers 0.23.3 | `tokenizers0233` |
| `dartDefault` | `huggingFace` | Replay HF offset accounting on `dartDefault` matches while keeping existing IDs | No equivalent |

```dart
final tokenizer = HuggingFaceTokenizerLoader.fromJsonFileSync(
  'tokenizer.json',
  compatibilityMode: HfCompatibilityMode.huggingFace,
  offsetPolicy: OffsetPolicy.huggingFace,
);
```

Omitting either option uses that option's default. For example, setting
only `compatibilityMode: HfCompatibilityMode.huggingFace` keeps source
offsets. Changing only `offsetPolicy` leaves text, IDs and metadata intact.
The policy applies to Precompiled edits. When the map deletes a leading
U+0001 from the three runes U+0001, A, B, the original span of A is
`[1, 2)`. HF edit accounting returns `[0, 1)`, pointing at the deleted rune.
With `dartDefault` matches, a CR and LF mapped separately to spaces share the CR
anchor before a ` {2,}` or ` +` replacement with one space.

`HfCompatibilityMode.huggingFace` can change IDs. It follows the
[HF 0.23.3 Precompiled rule](https://github.com/huggingface/tokenizers/blob/v0.23.3/tokenizers/src/normalizers/precompiled.rs)
with Unicode 17.0 grapheme boundaries. A cluster shorter than six UTF-8 bytes
uses the first matching trie prefix, consuming the entire cluster. Otherwise,
or if the lookup fails, each rune is mapped separately. This preserves
decomposed Hangul jamo in the pinned NLLB example. The `dartDefault` pipeline uses
longest-prefix matching. Standalone NFC and NFKC operations remain unsupported.

The HF pipeline uses the model's `TemplateProcessing` instructions for
single inputs and pairs, including repeated markers, multi-ID specials and
type IDs. `addSpecialTokens: false` skips the special entries. An explicit
`SentencePieceConfig` overrides the model template. With no post-processor,
the loader inserts no special tokens. A missing normalizer means identity.
The HF pipeline also preserves Unigram unknown text and numbers added tokens
alongside pre-tokenizer segments.

In HF BPE mode, byte encoding requires `model.byte_fallback: true` and
an exact uppercase model label such as `<0xC3>` for each byte of a rune.
Registering a model label as special keeps it available for encoding.
Decoding follows the JSON decoder independently of this flag.

| HF BPE decoder | Decoding the IDs for `<0xC3>` and `<0xA9>` |
| --- | --- |
| Missing or null | `<0xC3> <0xA9>` |
| `Fuse` | `<0xC3><0xA9>` |
| `ByteFallback` | `é` |

HF BPE also supports `Metaspace`, literal string `Replace`, `Strip` and
ordered `Sequence` combinations. Unsupported decoders throw `FormatException`
when loaded in HF BPE mode. With `skipSpecialTokens: true`, the decoder
filters registered special spellings after resolving normalized added tokens.
An invalid UTF-8 run produces one U+FFFD per byte. Streaming holds a trailing
byte run until the next non-byte token or the end of the stream.

For ordered HF normalizers, the HF pipeline matches raw added tokens first,
normalizes each remaining segment once and matches normalized added tokens
inside the result. An added-only spelling cannot bypass a failed match via
the model vocabulary. A spelling already in the base model remains usable.
The default keeps the previous raw candidate search (up to 32 extra runes)
and projects the selected matches onto their source spans. This preserves IDs
but can differ from Python for anchored replacements and stripped whitespace.
In HF mode, whitespace splitting, stripping and regex `\s` and `\S` follow
the Unicode White_Space property. An unescaped regex dot outside character
classes matches any rune except LF. Line anchors follow LF boundaries.
The loader translates common Unicode word and digit classes and literal
punctuation escapes. An empty match immediately following a nonempty match
does not insert another replacement. This translation covers the tested
patterns. Other regex dialect differences can remain, including complex
character classes and word boundaries.

In HF mode, Metaspace applies `always`, `first` or `never` to each segment
after whitespace splitting. `first` requires a segment anchored at input
offset zero, even after deletions or added tokens. The matcher checks
`single_word` after selecting the longest literal. Rejection leaves that
span for ordinary tokenization. With fixed padding, HF rounds the target
to the requested multiple once. A longer encoding keeps its actual length.
The Dart default still rounds a longer single encoding to a multiple.

HF mode truncates before applying the template. Left truncation keeps
the suffix. For longest-first pair truncation, the originally longer input
gets any odd remaining token, with ties going to the second input. When
only one sequence may be truncated and it is too short, encoding throws
`ArgumentError`. A zero content budget gives empty sequences. Nonzero
truncation stride remains unsupported.

The loader still accepts `precompiledMode` alone. Combining it with either
new option throws `ArgumentError`. Read `normalizer.compatibilityMode` and
`normalizer.offsetPolicy` directly. The old `normalizer.precompiledMode`
getter throws `UnsupportedError` for the new dartDefault/HF combination.
Use `HfCompatibilityMode.dartDefault` in place of the pre-release Dart
name `legacy`. The snapshot reader accepts the serialized `legacy`
value and older default-mode policies. Re-export pre-release HF-mode
snapshots from the original model. New snapshots write
`hf_compatibility_mode` and `offset_policy` and omit default values.
Unknown values and mixed schemas throw `FormatException`. For snapshots
missing templates, ordered operations or the Metaspace `prefix_first_only`
flag, reload the original HF file to recover the corresponding settings.
Reload the source file to apply newer translations of HF regex patterns.

Install `tokenizers==0.23.3` and run `dart pub get`. Use the
[NLLB file pinned in #78](https://huggingface.co/facebook/nllb-200-distilled-600M/resolve/3045d0b0a7b9fac1fd50d7733d14205efcd12d8e/tokenizer.json)
for the Python checks. The default normalizer check permits the recorded
Hangul, flag-only and UTF-16 dot differences against exact default goldens. The extended
comparison requires both HF settings.

```bash
python scripts/hf_normalizer_parity.py tokenizer.json
python scripts/hf_normalizer_parity.py tokenizer.json --compatibility-mode huggingFace --offset-policy huggingFace --extended
```

For a strict comparison of full encodings, fetch the seven HF fixtures and
supply the pinned NLLB file. The checker verifies file hashes and compares
normalized text, IDs, offsets, tokens, type IDs, both masks, sequence IDs
and word IDs. It fails on any difference, including intentional source
offset differences after control deletions. With no policy flags this
checker selects both HF settings. Both scripts also accept a single old
`--mode` preset.

```bash
dart run tool/fixtures.dart fetch all
python scripts/hf_encoding_parity.py tokenizer.json --compatibility-mode huggingFace --offset-policy huggingFace --report encodings.json
python scripts/hf_encoding_parity.py tokenizer.json --boundaries
python scripts/hf_settings_parity.py
python scripts/hf_default_compatibility.py tokenizer.json
python scripts/hf_bpe_decoding.py tokenizer.json
python scripts/hf_edge_parity.py tokenizer.json
```

The boundary run adds disjoint Unicode inputs. The settings run compares
single and pair encodings, expected errors and snapshot round trips. The
default regression check hashes ordered inputs and all output fields except
offsets against published 1.4.4 across 12 models. The BPE decoding check
uses the same IDs with both values of `skipSpecialTokens` on Gemma, Gemma 4,
Llama, SigLIP2 and NLLB. It compares HF mode and restored snapshots with
Python and default mode with 1.4.4. Both checks require the extra
[Gemma 4 fixture](https://huggingface.co/google/gemma-4-E4B-it/resolve/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c/tokenizer.json)
saved as `.dart_tool/fixtures/91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc`.
The edge check uses the
develop `46f81c3` ID digest for 1,550 small BPE examples. It also compares the
nine HF fields against Python, checks single-item HF batches and verifies
snapshot round trips. These checks cover the pinned fixtures and inputs only.

Rebuild the generated Unicode table with `python scripts/generate_grapheme_table.py DIR`.
Place the three pinned UCD files listed in the generator in that directory.
Run `dart scripts/check_graphemes.dart DIR/GraphemeBreakTest.txt` on the
[Unicode 17 test data](https://www.unicode.org/Public/17.0.0/ucd/auxiliary/GraphemeBreakTest.txt).

For a Hugging Face BPE model, `model.vocab` must map tokens to integer IDs,
for example `{"a": 0, "b": 1, "ab": 2}`. An array such as
`[["a", -1.0], ["b", -2.0]]` is unsupported for BPE. The separate
`model.merges` field accepts both `["a b"]` and `[["a", "b"]]`.
If a BPE export uses a vocabulary array, use the original SentencePiece
protobuf or obtain a compatible export that preserves token IDs and merge
order. Relabeling the model as Unigram changes the algorithm.

In `HfCompatibilityMode.huggingFace`, BPE merges only the listed ordered ID
pairs in rank order. An empty list disables pair merges. With `ignore_merges`
enabled, a complete pre-token found in the vocabulary takes precedence.
Byte fallback requires `model.byte_fallback: true`. Unknown characters without
a fallback or configured unknown token are omitted. Nonzero dropout,
nonempty affixes, invalid merges and sparse vocabulary IDs are unsupported
and fail at load. Validate token IDs and lengths before switching an existing
embedding index to HF mode.

**Upgrading BPE indexes from 1.4.4.** The default preserves separate unknown
IDs for HF BPE. In `HfCompatibilityMode.huggingFace`, `model.fuse_unk: true`
combines adjacent unknowns. For the pinned NLLB model, `𐐀🫠` produces
`[248059, 3, 3]` by default and `[248059, 3]` in HF mode without special tokens.
Recompute cached offsets after upgrading.

Hugging Face Unigram reads `model.byte_fallback` for encoding. If omitted,
it defaults to `false`. Files that previously relied on a `ByteFallback`
decoder to enable encoding must set `model.byte_fallback` to `true`.
A fused unknown run is encoded as bytes only if every required byte is
available. Otherwise the entire run receives one unknown ID. Each emitted
byte keeps its own character's source range.

Explicit `added_tokens` separate runs. This package honors an explicit
`fuse_unk: false` for backwards compatibility, even though Hugging Face
tokenizers 0.23.3 ignores that setting for Unigram.

When decoding HF Unigram, only registered special tokens are skipped.
The `ByteFallback` decoder converts byte labels to UTF-8 even when byte
encoding is disabled. Without a decoder, vocabulary labels are joined
with spaces. New snapshots store these rules in `hf_unigram_decoder`.
Older snapshots keep their original behavior. Reload the source HF file
to apply the new rules.

As of 1.4.2, `Metaspace` replaces only literal spaces (`U+0020`) after
normalization. It preserves markers for repeated and trailing spaces. Tabs,
newlines, and non-breaking spaces stay literal unless the normalizer converts
them first.

Malformed required precompiled data and unsupported required pipeline components,
including non-equivalent `Split` configurations, fail explicitly instead of
silently falling back to identity behavior.

### Decoding

```dart
// Decode with special tokens
final text = tokenizer.decode(encoding.ids, skipSpecialTokens: false);

// Decode without special tokens (default: true)
final text = tokenizer.decode(encoding.ids);

// Batch decode
final texts = tokenizer.decodeBatch(idsBatch);
```

### Streaming API (v1.3.0+)

Real-time token decoding for LLM output, compatible with HuggingFace's TextStreamer.

```dart
// Basic streaming with default stdout output
final streamer = tokenizer.createTextStreamer();
for (final tokenId in llmOutput) {
  streamer.put(tokenId);
}
streamer.end();

// Custom callback for streaming
final streamer = tokenizer.createTextStreamer(
  onFinalizedText: (text, {required streamEnd}) {
    myTextController.append(text);
    if (streamEnd) myTextController.complete();
  },
);

// Stream-based decoding
final textStream = tokenizer.decodeStream(llmTokenStream);
await for (final chunk in textStream) {
  stdout.write(chunk);
}

// Callback-based decoding
tokenizer.decodeWithCallback(
  tokenIds,
  (chunk) => stdout.write(chunk),
);

// Skip prompt tokens (useful for chat models)
final streamer = tokenizer.createTextStreamer(
  skipPrompt: true,
  promptLength: 10, // Skip first 10 tokens
);
```

**Streaming Features:**
- Word boundary heuristics for clean text emission
- CJK character detection for immediate output
- Skip special tokens option
- Skip prompt tokens with configurable length

## ONNX Runtime Integration

Use with ONNX Runtime for on-device ML inference:

```dart
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'dart:typed_data';

final tokenizer = SentencePieceTokenizer.fromModelFileSync('model.model',
    config: SentencePieceConfig.llama)
  ..enableTruncation(maxLength: 512);

final encoding = tokenizer.encode('What is machine learning?');

// Encoding.ids is already Int32List, convert to Int64List for ONNX
final inputIds = Int64List.fromList(encoding.ids);
final attentionMask = Int64List.fromList(encoding.attentionMask);

// Pass to ONNX session
// final outputs = await session.run({
//   'input_ids': inputIds,
//   'attention_mask': attentionMask,
// });
```

## Configuration

These presets control BOS and EOS placement for native models. To select
HF encoding or offset behavior, use the [HF loader options](#choosing-hf-encoding-and-offset-behavior).

```dart
// Gemma: adds BOS and EOS tokens
final gemmaTokenizer = SentencePieceTokenizer.fromModelFileSync(
  'gemma.model',
  config: SentencePieceConfig.gemma,
);

// Llama: adds BOS token only
final llamaTokenizer = SentencePieceTokenizer.fromModelFileSync(
  'llama.model',
  config: SentencePieceConfig.llama,
);

// Custom configuration
final customTokenizer = SentencePieceTokenizer.fromModelFileSync(
  'model.model',
  config: const SentencePieceConfig(
    addBosToken: true,
    addEosToken: false,
  ),
);
```

| Config | BOS Token | EOS Token | Use Case |
|--------|-----------|-----------|----------|
| `SentencePieceConfig()` | No | No | Raw tokenization |
| `SentencePieceConfig.gemma` | Yes | Yes | Gemma models |
| `SentencePieceConfig.llama` | Yes | No | Llama models |

## API Reference

### SentencePieceTokenizer

| Method | Description |
|--------|-------------|
| `fromModelFile(path, config?)` | Load from .model file (async) |
| `fromModelFileSync(path, config?)` | Load from .model file (sync) |
| `fromBytes(bytes, config?)` | Load from byte data |
| `encode(text, addSpecialTokens?)` | Encode single text |
| `encodePair(textA, textB, ...)` | Encode text pair |
| `encodeBatch(texts, addSpecialTokens?)` | Encode multiple texts |
| `encodeBatchParallel(texts, ...)` | Parallel batch encoding |
| `encodePairBatch(pairs, ...)` | Batch encode text pairs |
| `decode(ids, skipSpecialTokens?)` | Decode IDs to text |
| `decodeBatch(idsBatch, ...)` | Batch decode |
| `enablePadding()` / `noPadding()` | Configure padding |
| `enableTruncation()` / `noTruncation()` | Configure truncation |
| `convertTokensToIds(tokens)` | Convert tokens to IDs |
| `convertIdsToTokens(ids)` | Convert IDs to tokens |
| `numSpecialTokensToAdd(isPair?)` | Get special token count |
| `tokenize(text)` | Get token strings (HuggingFace compatible) |
| `tokenizeBatch(texts)` | Batch tokenization |
| `getVocab(withAddedTokens?)` | Get vocabulary as Map |
| `addTokens(tokens)` | Add tokens to vocabulary |
| `addSpecialTokens(tokens)` | Add special tokens |
| `getAddedVocab()` | Get dynamically added tokens |
| `isAddedToken(token)` | Check if token was added |
| `toJson()` | Serialize to JSON string |
| `saveToJson(path)` | Save to JSON file (async) |
| `saveToJsonSync(path)` | Save to JSON file (sync) |
| `createTextStreamer(...)` | Create HuggingFace-compatible streamer |
| `decodeStream(tokenStream)` | Decode token stream to text stream |
| `decodeWithCallback(ids, callback)` | Decode with callback |

### TextStreamer

| Method | Description |
|--------|-------------|
| `put(tokenId)` | Add token to stream |
| `end()` | Signal end of generation |
| `reset()` | Reset internal state |

### TokenizerJsonLoader

| Method | Description |
|--------|-------------|
| `fromJsonString(json)` | Load from JSON string (auto-detects format) |
| `fromJsonFile(path)` | Load from JSON file (async, auto-detects format) |
| `fromJsonFileSync(path)` | Load from JSON file (sync, auto-detects format) |
| `isHuggingFaceFormat(data)` | Check if JSON map is HuggingFace format |

### HuggingFaceTokenizerLoader

| Method | Description |
|--------|-------------|
| `fromJsonString(json)` | Load from HuggingFace JSON string |
| `fromMap(data)` | Load from pre-parsed JSON map |
| `fromJsonFile(path)` | Load from file (async) |
| `fromJsonFileSync(path)` | Load from file (sync) |

### Encoding

| Property | Type | Description |
|----------|------|-------------|
| `tokens` | `List<String>` | Token strings |
| `ids` | `Int32List` | Token IDs |
| `attentionMask` | `Uint8List` | Attention mask (1=attend, 0=ignore) |
| `typeIds` | `Uint8List` | Token type IDs (0=first, 1=second) |
| `specialTokensMask` | `Uint8List` | Special token mask |
| `offsets` | `List<(int, int)>` | Character offsets |
| `wordIds` | `List<int?>` | Word indices |
| `sequenceIds` | `List<int?>` | Sequence indices |
| `length` | `int` | Number of tokens |

## Performance

| Metric | Value |
|--------|-------|
| Throughput | ~500K+ tokens/sec |
| Model loading | ~50ms (32K vocab) |
| Memory (vocab) | ~3MB |
| Lookup complexity | O(k) per token |
| BPE merge | O(1) per merge |
| Max input length | 500,000 chars |

### Memory Efficiency

Uses typed arrays for 50-70% memory reduction:

| Field | Type | Bytes/token |
|-------|------|-------------|
| `ids` | `Int32List` | 4 |
| `typeIds` | `Uint8List` | 1 |
| `attentionMask` | `Uint8List` | 1 |
| `specialTokensMask` | `Uint8List` | 1 |

## Model File

Download SentencePiece models from HuggingFace:

- [Llama 2](https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/tokenizer.model)
- [Gemma](https://huggingface.co/google/gemma-7b/resolve/main/tokenizer.model)

**Supported formats:**
- Binary protobuf (`.model` files from SentencePiece C++ library)
- HuggingFace `tokenizer.json` (auto-detected since v1.3.1)

### Native Unigram

Only normal and user-defined pieces match plain text. Without byte fallback,
adjacent unknown characters share one unknown ID and one source span.
Normalization and reserved-piece handling can also change IDs and offsets.
See the [Native Unigram migration guide](doc/native-unigram-migration.md)
for examples and upgrade checks.

### Native BPE whitespace and user-defined symbols

When loading a BPE protobuf, pass the original text to the tokenizer.
If you prepend a space to compensate for a missing dummy prefix, remove
that workaround. With `add_dummy_prefix` enabled and
`remove_extra_whitespaces` disabled, `" hello"` now becomes `▁▁hello`
when spaces are escaped. An extra space in application code would add a
third marker. Models with `treat_whitespace_as_suffix` enabled put the
dummy marker at the end instead. After trimming, a standalone dummy
suffix has a zero-width span at the start of the trimmed whitespace,
or at the end of the input if nothing was trimmed.

Whitespace folding only affects ASCII spaces after character mapping.
An identity map preserves tabs and newlines. Without byte fallback,
consecutive unknown characters (including an unknown CRLF pair) share
one unknown ID and one source span. The vocabulary's `UNKNOWN` entry
determines the ID even when the trainer omits `unk_id`. Its label is
still available by ID, but cannot participate in BPE merges. Check
saved IDs and token budgets for inputs containing runs of unknown
characters or the literal spelling of a custom unknown label.

A user-defined symbol counts as one normalization unit. For example, if
two spaces form a symbol, `"hello  world"` retains both internal spaces
during folding. Escaping then converts them to `▁▁`. Both markers start
at the same original rune position, so the first can have a zero-width
span.

Both BPE implementations preserve the longest model-defined `USER_DEFINED`
match. Native BPE checks for a symbol at the current position before
applying a character mapping. A mapping that starts earlier can consume
a later symbol, such as a combining accent in `e\u0301`. Whitespace
normalization still applies to the whole input, and BPE matches symbols in
the resulting normalized text. A piece containing a literal space therefore
cannot match an escaped `▁` unless the vocabulary uses that spelling.
Runtime additions and Hugging Face added tokens
keep their existing matching rules.

### JSON snapshot compatibility

HF mode writes schema 1.2 with `vocab.piece_scores`. BPE snapshots also
require the ranked merge table and the `hf_bpe_decoder` field, even when
the decoder is null. Older readers reject schema 1.2. Rebuild snapshots
that lack these fields from the original tokenizer JSON.

Native models and `dartDefault` write schema 1.1. Both 1.1 and 1.2 save
padding and truncation settings, including direction and strategy.
Schema 1.0 files still load, but require you to reapply those settings.
The 1.4.4 reader can open 1.1 files and silently ignore the saved settings.
See the [rollback example](doc/migration-1.5.0.md#snapshots-and-rollback).
Unknown schema versions fail with a `FormatException` in 1.5.0.

New JSON snapshots preserve native BPE behavior with `native_bpe`,
native Unigram matching with `native_unigram`,
and explicit Hugging Face matching rules with `added_tokens`. Snapshots
without these fields can produce different results. Reload the original model to
recover missing provenance or matching rules.

New JSON snapshots record runtime additions in `vocab.added_ids`. Older
snapshots do not distinguish them from native type 4 pieces. When loading
those files, type 4 pieces are treated as model-defined. If an older snapshot
includes runtime additions, recreate it from the original model and reapply
the additions to preserve their origin.

## Testing

### Native Unigram regression

The network job compares raw SentencePiece IDs for T5 and XLM-R against
[committed Python results](test/fixtures/native_unigram.json). Both binaries
are Unigram models, including XLM-R's `sentencepiece.bpe.model`. These IDs
exclude any Hugging Face remapping, sampling, BOS and EOS.

The publicly available [T5 file from #54](https://github.com/brody-0125/dart_sentencepiece_tokenizer/issues/54)
has the same SHA-256 as [Google T5 Small](https://huggingface.co/google-t5/t5-small/tree/df1b051c49625cf57a3d0d8d3863ed4d13564fe4)
(Apache-2.0). [FacebookAI XLM-R Base](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089)
lists MIT. The test checks both SHA-256 digests before loading the models.

Run `dart run tool/fixtures.dart fetch native-t5` and repeat with
`native-xlm-r` to populate the cache. To run the Dart checks directly,
set either model path or set both paths and `RUN_NATIVE_UNIGRAM_TESTS=1`
to require both files, then run `dart test test/native_unigram_regression_test.dart`.
With neither path set, the default suite validates the reference metadata
and required inputs offline.

### Native BPE and model integration tests

CI checks 144 native BPE configurations against Python SentencePiece on
every pull request and on pushes to `develop` and `main`. The 41,904 cases
cover normalization, IDs, source offsets, JSON restoration, parallel
encoding, optimized BPE IDs and decoding with and without special tokens.
The reference uses the library's per-rune byte spans and UNKNOWN decoding
rules. To rerun this job with Python 3.12 in a virtual environment, run

```bash
dart pub get
python -m pip install -r .github/requirements-parity.txt
python scripts/bpe_unknown_parity.py
```

### External model regressions

After `dart pub get`, plain `dart test` needs no model downloads. To reproduce
a CI failure, check out the failing commit and use the fixture ID from the
job summary. The [manifest](test/fixtures/manifest.json) lists seven Hugging
Face JSON pipelines and three native models. For example, `hf-t5` uses
tokenizer.json and `native-t5` uses the original SentencePiece binary.

```bash
dart run tool/fixtures.dart fetch native-xlm-r
dart run tool/fixtures.dart run native-xlm-r
dart run tool/fixtures.dart run hf-minilm

# Only native-t5 and native-embeddinggemma need live Python comparisons.
# Use Python 3.12 in a virtual environment with python on PATH.
python -m pip install -r .github/requirements-parity.txt
dart run tool/fixtures.dart run native-t5
dart run tool/fixtures.dart run all
```

Both commands accept one ID or `all`. The runner fetches missing files
automatically. Each file gets up to three attempts of 90 seconds each.
Only SHA-256 verified bytes enter `.dart_tool/fixtures/`. The runner
rechecks cached files, discards corrupt copies and retries the download.
To use existing files, set the manifest's `env` paths, including
`MINILM_TOKENIZER_JSON`, `T5_SPIECE_MODEL`, `XLMR_SPIECE_MODEL`,
`EMBEDDINGGEMMA_MODEL` and `EMBEDDINGGEMMA_CORPUS`. An invalid override fails
without changing the file. Unset it to use the cache again.

In Actions, choose **CI → Run workflow** and enter one ID or `all`.
PRs, pushes to main and develop, and Monday runs at 04:17 UTC cover the
full manifest. A single-model run validates only the selected entry.
For full runs, the planner checks the manifest against `requiredFixtureIds`
in `tool/fixtures/store.dart`. If an entry is missing or malformed, the
remaining valid models still run and the required CI check fails.
Each model reports its revision, counts and failing case
names. Missing or skipped checks fail the job. A download or integrity
error means the input was unavailable. For a mismatch, compare the
expected and actual values in the summary and inspect the full job log.
MiniLM also loads the verified JSON from disk and checks paired inputs,
batch padding, offsets and full-width character normalization.
EmbeddingGemma checks the 262,144-piece vocabulary and each of the 501
reference rows individually. Both EmbeddingGemma and T5 also exercise
decoding, padding, truncation, paired inputs and workers.

#### Adding a fixture or updating a pin

1. Verify public access and usage terms. Record a stable ID, source URL,
   immutable commit, and each artifact's relative path, SHA-256 and unique
   environment variable in the manifest. The URL is
   `source/revision/path`. Use the original bytes and check their digest
   independently with `sha256sum` or `Get-FileHash`.
2. Keep assertions in `test/<suite>_test.dart`. Prefix each required test
   or group with `[fixture-id]`, put a unique case ID first in
   each test name and skip without local input. List file stems in `suites`
   and required IDs in `checks`. For numbered cases use `indexed`, e.g.
   `{"single": 2}` requires `single/0` and `single/1`. Set `parity` for the live Python checks on the
   first file. CI discovers new models from the manifest. Add the ID to
   `requiredFixtureIds` to enforce its continued presence in every full run.
3. When changing a revision, recheck every digest. A changed digest
   selects a new cache entry. Run `fetch` and `run` for the ID and review
   reference changes before committing. Keep model binaries out of Git.

Native T5 and XLM-R use [committed ID arrays](test/fixtures/native_unigram.json)
with sampling, BOS and EOS disabled. To regenerate them explicitly, use
a separate Python environment and review the diff. CI never regenerates
these expectations.

```bash
dart run tool/fixtures.dart fetch native-t5
dart run tool/fixtures.dart fetch native-xlm-r
python -m pip install sentencepiece==0.2.3
python scripts/generate_native_unigram.py
git diff -- test/fixtures/native_unigram.json
```

### Other local checks

```bash
# Run the default tests
# Optionally set MINILM_TOKENIZER_JSON to the path of the multilingual
# MiniLM tokenizer.json to include the offline model check.
dart test

# Run specific test file
dart test test/sentencepiece_test.dart

# Run benchmarks
dart run benchmark/performance_benchmark.dart

# Run HuggingFace compatibility benchmark
dart run benchmark/hf_compatibility_benchmark.dart

# Run official Hugging Face tokenizer.json fetch/load coverage (38 cases)
# Set RUN_HF_NETWORK_TESTS=1 in your shell before running this command.
dart test test/huggingface_network_test.dart

# Run streaming benchmark
dart run benchmark/streaming_benchmark.dart
```

### HuggingFace Compatibility Verification

```bash
# Run HuggingFace compatibility benchmark
dart run benchmark/hf_compatibility_benchmark.dart

# Regenerate benchmark expected values (requires Python + sentencepiece)
pip install sentencepiece
python scripts/generate_hf_benchmark_data.py --model tokenizer.model
```

## License

MIT License
