// Invoked by hf_settings_parity.py and hf_edge_parity.py.
import 'dart:convert';
import 'dart:io';
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

List<Object> fields(Encoding e) => [
  e.ids,
  [
    for (final (a, b) in e.offsets) [a, b],
  ],
  e.tokens,
  e.typeIds,
  e.specialTokensMask,
  e.sequenceIds,
  e.wordIds,
  e.attentionMask,
];

Object encode(SentencePieceTokenizer tokenizer, List input) {
  final String x = input[0];
  final String? y = input[1];
  final bool? add = input[2];
  try {
    final e = y == null
        ? tokenizer.encode(x, addSpecialTokens: add)
        : tokenizer.encodePair(x, y, addSpecialTokens: add);
    return [tokenizer.normalizer.normalize(x), ...fields(e)];
  } on ArgumentError catch (error) {
    if (error.message == 'Missing second sequence for truncation') {
      return 'error:missing-second';
    }
    if (error.message == 'First sequence too short to truncate' ||
        error.message == 'Second sequence too short to truncate') {
      return 'error:too-short';
    }
    rethrow;
  }
}

void main(List<String> args) {
  final hf = args.length == 1 || args[1] == 'huggingFace';
  for (final group in jsonDecode(File(args.first).readAsStringSync())) {
    final t = HuggingFaceTokenizerLoader.fromMap(
      group['spec'],
      compatibilityMode: hf
          ? HfCompatibilityMode.huggingFace
          : HfCompatibilityMode.dartDefault,
      offsetPolicy: hf ? OffsetPolicy.huggingFace : OffsetPolicy.original,
    );
    final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
    for (final input in group['inputs']) {
      final result = jsonEncode(encode(t, input));
      if (result != jsonEncode(encode(restored, input))) {
        throw StateError('Snapshot changed the encoding for $input');
      }
      if (hf && args.length > 1) {
        final batch = t.encodeBatch([input[0] as String]).single;
        if (jsonEncode(fields(batch)) !=
            jsonEncode((jsonDecode(result) as List).skip(1).toList())) {
          throw StateError('Batch changed the encoding for $input');
        }
      }
      stdout.writeln(result);
    }
  }
}
