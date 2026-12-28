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
