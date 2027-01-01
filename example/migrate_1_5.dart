// ignore_for_file: avoid_print

// Run with dart run example/migrate_1_5.dart. No model download is needed.
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

// "ab" is in the vocabulary, but the model has no rule to merge "a" and "b".
const source = '''
{
  "normalizer": {"type": "Sequence", "normalizers": []},
  "model": {
    "type": "BPE",
    "unk_token": "<unk>",
    "fuse_unk": true,
    "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, "<pad>": 4},
    "merges": []
  }
}
''';

void main() {
  // Existing 1.4.4 calls keep their defaults.
  final defaults = HuggingFaceTokenizerLoader.fromJsonString(source);
  final hf = HuggingFaceTokenizerLoader.fromJsonString(
    source,
    compatibilityMode: HfCompatibilityMode.huggingFace,
    offsetPolicy: OffsetPolicy.original,
  );

  const input = 'abxx';
  print(defaults.encode(input).ids); // [3, 0, 0]
  print(hf.encode(input).ids); // [1, 2, 0]
  print(hf.encode(input).offsets); // [(0, 1), (1, 2), (2, 4)]

  // Use the pad ID and length required by your inference model.
  hf
    ..enablePadding(length: 4, padTokenId: 4, padToken: '<pad>')
    ..enableTruncation(maxLength: 4);
  final snapshot = hf.toJson();
  final restored = TokenizerJsonLoader.fromJsonString(snapshot);
  print(restored.encode(input).ids); // [1, 2, 0, 4]
  print(restored.encode('ababab').ids); // [1, 2, 1, 2]

  // Only clear these settings if the caller wants variable-length input.
  restored
    ..noPadding()
    ..noTruncation();
  print(restored.encode(input).ids); // [1, 2, 0]
  print(restored.encode('ababab').ids); // [1, 2, 1, 2, 1, 2]
}
