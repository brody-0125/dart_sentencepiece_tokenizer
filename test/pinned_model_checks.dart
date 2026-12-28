import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

/// Run after the fixture's SHA-256 and reference IDs have been checked.
Future<void> checkPinnedModelRoutes(
  SentencePieceTokenizer model, {
  required List<int> fixedIds,
  required String decoded,
  required String withSpecials,
}) async {
  final inputs = [
    ' hello',
    'hello\tworld',
    'hello  world',
    'a😀b',
    'aa',
    'XYa',
    'Cafe\u0301',
    '한글 世界',
    'hello\r\nworld',
    '▁▁',
    '',
    'hello world ' * 12,
  ];
  final restored = TokenizerJsonLoader.fromJsonString(model.toJson());
  for (final t in [model, restored]) {
    expect(t.decode(fixedIds), decoded);
    expect(t.decode(fixedIds, skipSpecialTokens: false), withSpecials);
    t.enableTruncation(maxLength: 16);
    t.enablePadding(length: 16);
  }

  void compare(Encoding result, Encoding expected, String input) {
    expect(result.ids, expected.ids, reason: input);
    expect(result.offsets, expected.offsets, reason: input);
    expect(result.attentionMask, expected.attentionMask, reason: input);
    expect(result.specialTokensMask, expected.specialTokensMask, reason: input);
    expect(result.typeIds, expected.typeIds, reason: input);
    expect(result.wordIds, expected.wordIds, reason: input);
  }

  final batch = await model.encodeBatchParallel(inputs, numWorkers: 2);
  expect(batch, hasLength(inputs.length));
  for (final (i, input) in inputs.indexed) {
    final expected = model.encode(input);
    expect(expected.ids, hasLength(16));
    for (final (start, end) in expected.offsets) {
      expect(start, inInclusiveRange(0, input.runes.length), reason: input);
      expect(end, inInclusiveRange(start, input.runes.length), reason: input);
    }
    compare(batch[i], expected, input);
    compare(restored.encode(input), expected, input);
    compare(
      restored.encodePair(input, 'a😀b'),
      model.encodePair(input, 'a😀b'),
      input,
    );
  }
}
