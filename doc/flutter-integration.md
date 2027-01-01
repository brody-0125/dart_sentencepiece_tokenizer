# Offline SentencePiece tokenization in Flutter

Start with the [asset example](../README.md#quick-start). Keep the model
and the inference weights at matching revisions. An asset is packaged
with the app, so no network request is needed to fetch a separate model.

If you load before `runApp`, call `WidgetsFlutterBinding.ensureInitialized()`
first. Otherwise store the future in widget state during `initState`.
Creating it in `build` can parse the vocabulary on every rebuild.

- **Unable to load asset** — Check the case-sensitive path and YAML indentation.
  Rebuild the app after adding a new asset.
- **Unexpected token IDs** — Verify the asset hash and byte range. A
  `ByteData` view can cover a slice of a larger buffer. Compare raw IDs with
  `addSpecialTokens: false` before applying your model's prompt template.
- **Browser** — Use the byte loader. A bundled asset has no local file path
  that your Dart code can assume exists.

For an app smoke test, pin one input and its reference IDs in a Flutter
test. Load the actual asset and compare the complete ID list on every
target platform before updating weights.

## Hugging Face JSON assets

Register `assets/tokenizer.json` in the Flutter asset list. Load the original
HF file as a string so the same code can run without a filesystem path.

```dart
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:flutter/services.dart';

Future<SentencePieceTokenizer> loadHfTokenizer() async {
  final json = await rootBundle.loadString('assets/tokenizer.json');
  return HuggingFaceTokenizerLoader.fromJsonString(
    json,
    compatibilityMode: HfCompatibilityMode.dartDefault,
    offsetPolicy: OffsetPolicy.original,
  );
}
```

The two explicit settings above are the 1.5.0 defaults. To try HF encoding
with original source spans, change only `compatibilityMode` to
`HfCompatibilityMode.huggingFace`. Compare IDs and masks before switching.
If the asset was produced by `toJson()`, use
`TokenizerJsonLoader.fromJsonString(json)` to restore its saved settings.
See the [migration guide](migration-1.5.0.md) for cache and rollback checks.
