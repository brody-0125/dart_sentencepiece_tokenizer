# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.5.0] - 2027-01-02

### Upgrading from 1.4.x

- Existing loaders keep their default encoding behavior from 1.4.4.
  Recompute cached source offsets for ordered HF normalizers. If upgrading
  from 1.4.0–1.4.3, also compare IDs, sequence lengths and decoded text
  before reusing an index. Earlier fixes changed these outputs.
- New snapshots restore padding and truncation. Version 1.4.4 can read
  schema 1.1 but ignores those settings, and rejects HF-mode schema 1.2.
  Keep versioned snapshots for rollback.
- See the [migration guide](doc/migration-1.5.0.md) and
  [runnable configuration example](example/migrate_1_5.dart).

### Added

- Added independent `HfCompatibilityMode` and `OffsetPolicy` loader options.
  The defaults are `dartDefault` and `original`. Select `huggingFace` for both
  to reproduce the tested Hugging Face tokenizers 0.23.3 behavior.
- HF mode respects ordered BPE pairs, including byte and unknown symbols,
  and writes schema 1.2 snapshots. Reload the original HF JSON to replace
  snapshots from earlier development builds (#82).
- Native models and default-mode HF models write schema 1.1. The reader
  still accepts schema 1.0. Reapply runtime settings after loading 1.0.

### Changed

- Added-token matching narrows candidates by initial rune and normalization
  width (#81). Template handling keeps the 1.4.4 interfaces of `Encoding`,
  `EncodingBuilder` and `SentencePieceConfig` intact.

### Fixed

- HF BPE honors `fuse_unk` only in `HfCompatibilityMode.huggingFace` (#76, #82).
  Default encoding preserves separate unknown IDs from 1.4.4.
- In HF mode, BPE byte encoding requires `model.byte_fallback: true`.
  Default mode keeps inferring a missing flag from the decoder (#83).
- HF BPE byte fallback resolves exact uppercase labels in the model
  vocabulary, including labels registered as special (#87).
- HF BPE decoding follows the configured decoder and joins labels with
  spaces when no decoder is present. Rebuild pre-release HF BPE snapshots
  missing `hf_bpe_decoder` from the original model. Default mode retains
  1.4.4 decoding (#88).
- Ordered HF normalizers now track original rune spans through deletions,
  replacements, expansions and prepends (#78). Recompute cached offsets.
- HF mode handles Unicode whitespace, normalized added tokens, pair
  truncation direction, repeated sequences and special-token templates.
  Changing the compatibility mode can change token IDs.
- Preserved default UTF-16 regular expression behavior for ordered
  replacements and older snapshots. HF mode now handles Metaspace
  prefix policies, overlapping added tokens, fixed padding with a
  multiple, and additional Unicode and zero-width regex cases.

## [1.4.4] - 2026-12-28

### Added

- Added a [Flutter asset quick start](doc/flutter-integration.md), a
  [supported models guide](doc/supported-models.md) and a
  [tokenizer comparison](doc/tokenizer-comparison.md) (#71).
- Added [Python SentencePiece parity checks](doc/python-compatibility.md)
  for EmbeddingGemma and T5 token IDs (#71). CI also checks 144 native BPE
  configurations, including snapshots, worker results and decoding (#70).

### Fixed

- Native BPE now respects dummy prefix and suffix settings, preserves
  whitespace inside user-defined symbols during folding and maps normalized
  pieces back to source offsets. Remove any leading space added to compensate
  for a missing dummy prefix. See the
  [BPE upgrade notes](README.md#native-bpe-whitespace-and-user-defined-symbols)
  for examples (#70).
- Native BPE now takes the unknown ID from the vocabulary's `UNKNOWN` entry
  and excludes its label from merges. Without byte fallback, consecutive
  unknown characters share one ID and one source span (#70).
- Native Unigram now uses the model's unknown piece and combines adjacent
  unknown characters into one token when byte fallback is off. Normalization
  respects user-defined symbols and whitespace settings. Reserved labels
  no longer match ordinary text. Token IDs, counts and source offsets can
  change. See the [Native Unigram migration guide](doc/native-unigram-migration.md)
  before updating cached counts or embedding indexes (#64).
- Hugging Face Unigram now reads `model.byte_fallback` independently of the
  decoder. Set it to `true` if you previously relied on a `ByteFallback`
  decoder to enable byte encoding. If any byte is missing, the entire fused
  unknown run receives one unknown ID (#64).
- Hugging Face Unigram decoding now skips only registered special tokens
  when requested. Without a decoder, it joins token labels with spaces (#64).
- Byte fallback now preserves large token IDs in both BPE and Unigram
  vocabularies (#64).

### Changed

- New JSON snapshots preserve native BPE and Unigram matching, Hugging Face
  added token rules and Unigram decoder settings. Older snapshots retain their
  previous behavior. To adopt the fixes, reload the original model, reapply
  runtime token additions and save a new snapshot (#64, #70).

## [1.4.3] - 2026-12-27

### Fixed

- Unigram now emits fallback bytes in UTF-8 order, which may change token IDs
  for multibyte characters. `decode()` and `TextStreamer` now reconstruct
  characters from consecutive byte tokens (#59).
- Both BPE implementations now keep the longest matching native `USER_DEFINED`
  symbol intact. The optimized implementation also discards stale merge
  candidates, so token IDs may change even for plain text (#60).
- The binary `.model` reader now preserves a literal leading `U+FEFF` in
  protobuf strings, including vocabulary pieces (#61).
- The binary `.model` reader now rejects protobuf tags with field numbers
  outside the range 1–536870911 (#62).

### Changed

- JSON snapshots now record tokens added at runtime in `vocab.added_ids`.
  Older snapshots treat all type 4 pieces as model-defined. If you added
  tokens at runtime, reload the original model, reapply the additions, and
  save a new snapshot to preserve their matching behavior (#60).

## [1.4.2] - 2026-12-27

### Fixed

- Hugging Face `Metaspace` now replaces only literal spaces (`U+0020`) after
  normalization and preserves repeated and trailing space markers. Token IDs
  may change for these inputs and for tabs, newlines, and non-breaking spaces (#42).
- Byte fallback tokens for the same Unicode code point now share its source
  span. Subsequent tokens and individual spaces retain their offsets in
  `Metaspace` and `WhitespaceSplit` pipelines (#56).
- The binary `.model` reader now rejects negative or out-of-bounds field
  lengths, mismatched or unmatched group tags, and groups nested more than
  100 levels deep (#43, #44, #51, #53).

### Changed

- Extended CI coverage through Dart 3.14.5. The minimum SDK remains 3.10.7 (#47).

## [1.4.1] - 2026-09-06

### Changed

- No-op Hugging Face `Split` pre-tokenizers preserve the 1.3.3 token IDs,
  tokens, offsets, masks, sequence IDs, and decoded text, while now assigning
  Hugging Face-compatible word ID 0 to their single pre-tokenized segment.

### Fixed

- Restored compatibility with Gemma-family Hugging Face `tokenizer.json` files that declare a no-op `Split` pre-tokenizer (#35).
  - The form is accepted only when the normalizer converts literal spaces (`U+0020`) to SentencePiece whitespace (`U+2581`) before pre-tokenization.
  - Other `Split` patterns, behaviors, and inverted matches remain rejected rather than being silently mis-tokenized.

### Added

- Added pinned Hugging Face network fixture coverage for XLM-R, E5, MiniLM, T5, Gemma, SigLIP2, and Llama tokenizer pipelines.
- Added regression coverage for the accepted normalizer-guarded `Split` form and unsupported `Split` variants.

## [1.4.0] - 2026-09-04

### Added

- Expanded Hugging Face `tokenizer.json` compatibility for SentencePiece-based BPE and Unigram tokenizers (#31).
  - Direct and nested `Precompiled` normalizers with ordered `Replace` operations.
  - `WhitespaceSplit` and `Metaspace` pre-tokenizer pipelines, including current and legacy configuration fields.
  - `TemplateProcessing` special tokens with declared BOS/EOS IDs and type IDs.
  - Tokenizer-level padding and truncation settings, including post-processor special-token preservation.
  - Unigram consecutive unknown-token fusion (`fuse_unk`) and declared added-token IDs.
- Added acceptance coverage for official Hugging Face tokenizer.json downloads and MiniLM golden IDs.

### Changed

- Exported `SpAddedToken` for tokenizer JSON metadata interoperability.
- Added configurable padding type IDs and special-token-aware truncation to `Encoding`.

### Fixed

- Malformed precompiled base64 and charsmap data now fail explicitly instead of being silently ignored.
- Corrected SentencePiece protobuf `int32` decoding without ZigZag conversion.
- Preserved BOS/EOS tokens when truncating long single, batch, and parallel-batch encodings.

## [1.3.3] - 2026-09-02

### Fixed

- Fixed loading of Hugging Face BPE `merges` entries represented as `[left, right]` pairs (#26).

### Changed

- Expanded CI matrix coverage for Dart 3.10.7, latest Dart 3.10–3.13 patch releases, and stable.
- Added contributor acknowledgements and a link to the GitHub contributors graph in the README.

## [1.3.2] - 2026-04-07

### Added

- **GitHub Actions CI Pipeline** (#9, #19)
  - `analyze` job - `dart format --set-exit-if-changed` and `dart analyze --fatal-infos`
  - `test` job - Matrix testing across Dart stable and 3.10.7 (minimum supported version)
  - Minimal permissions (`contents: read`) and concurrency group to cancel stale runs

### Changed

- Applied `dart format` to 23 files for consistent code style
- Resolved all `dart analyze --fatal-infos` issues
  - Removed deprecated `avoid_returning_null_for_future` lint rule
  - Added curly braces to if statements, `const` constructors, `final` local variables
- Added documentation comments clarifying `google/sentencepiece` proto spec compliance for default token IDs (`unkId=0, bosId=1, eosId=2, padId=-1`) (#20)

## [1.3.1] - 2026-04-03

### Added

- **HuggingFace `tokenizer.json` Format Support**
  - `HuggingFaceTokenizerLoader` class for loading HuggingFace tokenizer.json files directly
    - `fromJsonString()` / `fromMap()` - Parse from JSON string or pre-parsed map
    - `fromJsonFile()` / `fromJsonFileSync()` - Load from file (async/sync)
  - Supports both **Unigram** (Llama) and **BPE** (Gemma) model types
  - Automatic detection of special tokens (unk, bos, eos, pad) from `added_tokens` section
  - Normalizer settings inference (addDummyPrefix, escapeWhitespaces) from HuggingFace normalizer config
  - Post-processor configuration parsing (addBosToken, addEosToken) from TemplateProcessing
  - Byte fallback detection from decoder configuration
  - Added tokens handling beyond base vocabulary
  - `TokenizerJsonLoader.isHuggingFaceFormat()` - Helper to detect HuggingFace format
  - Auto-detection in `TokenizerJsonLoader` - Automatically delegates to `HuggingFaceTokenizerLoader` when HuggingFace format is detected

## [1.3.0] - 2026-02-02

### Added

- **Streaming API (HuggingFace TextStreamer Compatible)**
  - `BaseStreamer` - Abstract interface for streaming token decoders with `put()` and `end()` methods
  - `TextStreamer` - HuggingFace TextStreamer-compatible class for real-time LLM token decoding
    - `put(int tokenId)` - Add tokens as they are generated
    - `end()` - Signal end of generation and flush remaining content
    - `onFinalizedText` callback for custom text handling
    - `skipSpecialTokens` option to filter BOS/EOS/PAD tokens
    - `skipPrompt` option to skip initial prompt tokens
    - `promptLength` option to skip multiple prompt tokens
    - Word boundary heuristics for clean text emission (newlines, CJK, spaces)
  - `SentencePieceTokenizer.createTextStreamer()` - Factory for TextStreamer
  - `SentencePieceTokenizer.decodeStream()` - Stream-based token decoding
  - `SentencePieceTokenizer.decodeWithCallback()` - Callback-based token decoding

### Usage Examples

**TextStreamer (HuggingFace-compatible):**

```dart
final streamer = tokenizer.createTextStreamer();
for (final id in llmOutput) {
  streamer.put(id);
}
streamer.end();

// With custom callback
final streamer = tokenizer.createTextStreamer(
  onFinalizedText: (text, {required streamEnd}) {
    myTextController.append(text);
    if (streamEnd) myTextController.complete();
  },
);
```

**Stream-based decoding:**

```dart
final textStream = tokenizer.decodeStream(llmTokenStream);
await for (final chunk in textStream) {
  stdout.write(chunk);
}
```

**Callback-based decoding:**

```dart
tokenizer.decodeWithCallback(
  tokenIds,
  (chunk) => stdout.write(chunk),
);
```

## [1.2.2] - 2025-01-28

### Changed

- Extracted duplicate surrogate pair decoding logic in `Trie` into shared `_decodeCodePoint` helper
- Cached computed `sequenceIds` in `Encoding` to avoid O(n) recomputation on repeated access
- Added merge cache size limit (10,000 entries) to `BpeAlgorithm` and `BpeAlgorithmOptimized` to prevent unbounded memory growth
- Replaced manual loops with `fillRange` for padding initialization in `Encoding.withPadding()`

## [1.2.1] - 2025-01-28

### Changed

- Optimized batch `addTokens()` to use single typed array allocation instead of per-token expansion (O(N) instead of O(N²))
- Added input validation and defensive error handling in JSON deserialization (`TokenizerJsonLoader`)
- Consolidated duplicate `_kMaxInputLength` constant declarations

## [1.2.0] - 2025-01-17

### Added

- **JSON Serialization** - HuggingFace-compatible tokenizer.json format
  - `toJson()` - Serialize tokenizer to JSON string
  - `saveToJson()` / `saveToJsonSync()` - Save to file
  - `TokenizerJsonLoader.fromJsonString()` - Load from JSON string
  - `TokenizerJsonLoader.fromJsonFile()` / `fromJsonFileSync()` - Load from file

- **Dynamic Token Addition API**
  - `addTokens(List<String>)` - Add new tokens to vocabulary
  - `addSpecialTokens(Map<String, String>)` - Add special tokens (pad, mask, etc.)
  - `getAddedVocab()` - Get map of dynamically added tokens
  - `isAddedToken(String)` - Check if token was added dynamically
  - `getVocab({withAddedTokens})` - Get full vocabulary as Map<String, int>

- **HuggingFace-compatible Methods**
  - `tokenize(String)` - Returns List<String> of tokens
  - `tokenizeBatch(List<String>)` - Batch tokenization

- **Optimized BPE Algorithm** (`BpeAlgorithmOptimized`)
  - O(n log n) complexity using priority queue (heap)
  - ~35% faster than original algorithm on medium-length text

### Changed

- `SpVocabulary` now uses growable list for dynamic token addition support

## [1.1.0] - 2025-01-04

### Added

- Input length validation (max 500,000 characters) to prevent OOM
- Example usage file (`example/example.dart`)

### Changed

- Improved BPE algorithm efficiency
- Enhanced error messages for input validation

## [1.0.0] - 2025-01-03

### Added

- Initial release of dart_sentencepiece_tokenizer
- Pure Dart implementation with zero external dependencies
- Support for BPE (Byte Pair Encoding) algorithm used by Gemma models
- Support for Unigram algorithm used by Llama models
- Viterbi algorithm implementation for optimal Unigram segmentation
- Byte fallback support for handling unknΩown characters
- Unicode-aware Trie for efficient vocabulary lookup
- Memory-efficient typed arrays (Int32List, Uint8List) for encodings

### Features

- `SentencePieceTokenizer` - Main tokenizer class
  - `fromBytes()` - Load from protobuf bytes
  - `fromModelFile()` / `fromModelFileSync()` - Load from .model file
  - `encode()` - Encode single text
  - `encodeBatch()` - Encode multiple texts
  - `encodeBatchParallel()` - Parallel batch encoding using Isolates
  - `encodePair()` - Encode text pairs for sequence classification
  - `encodePairBatch()` - Batch encode text pairs
  - `decode()` / `decodeBatch()` - Decode token IDs back to text

- `Encoding` class with:
  - `ids` - Token IDs (Int32List)
  - `tokens` - Token strings
  - `typeIds` - Segment type IDs (Uint8List)
  - `attentionMask` - Attention mask (Uint8List)
  - `specialTokensMask` - Special token indicators (Uint8List)
  - `offsets` - Character offsets for each token
  - `withPadding()` / `withTruncation()` - Post-processing methods
  - `truncatePair()` - Static method for pair truncation

- Predefined configurations:
  - `SentencePieceConfig.llama` - Llama-style (BOS only)
  - `SentencePieceConfig.gemma` - Gemma-style (BOS + EOS)

- Truncation strategies:
  - `longestFirst` - Truncate longer sequence first
  - `onlyFirst` - Only truncate first sequence
  - `onlySecond` - Only truncate second sequence
  - `doNotTruncate` - No truncation

- Padding options:
  - Left/right padding direction
  - Fixed length or pad to longest
  - Pad to multiple of N

### Performance

- Efficient Trie-based vocabulary lookup
- Memory-optimized typed arrays reduce memory usage by ~78%
- Parallel batch processing with configurable chunk size
- Lazy evaluation where possible

### Compatibility

- Dart SDK 3.10.7+
- Compatible with Llama, Gemma, and other SentencePiece models
- HuggingFace-compatible API design
