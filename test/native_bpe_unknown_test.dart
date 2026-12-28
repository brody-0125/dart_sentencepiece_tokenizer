import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm_optimized.dart';
import 'package:test/test.dart';

// The model has five pieces, plus the complete byte alphabet when enabled.
// UNKNOWN may be at ID 3 even when the trainer omitted its unk_id field.
enum _Layout { zero, explicit, omitted }

List<int> _field(int tag, List<int> bytes) => [tag, bytes.length, ...bytes];

SentencePieceTokenizer _model(
  _Layout layout,
  String label, {
  bool bytes = false,
}) {
  final unk = layout == _Layout.zero ? 0 : 3;
  final words = [
    unk == 0 ? label : 'a',
    '<s>',
    '</s>',
    unk == 0 ? 'a' : label,
    'b',
  ];
  return SentencePieceTokenizer.fromBytes([
    for (final (i, word) in words.indexed)
      ..._field(10, [
        ..._field(10, utf8.encode(word)),
        24,
        i == unk
            ? 2
            : (i == 1 || i == 2)
            ? 3
            : 1,
      ]),
    if (bytes)
      for (var i = 0; i < 256; i++)
        ..._field(10, [
          ..._field(
            10,
            ascii.encode(
              '<0x${i.toRadixString(16).padLeft(2, '0').toUpperCase()}>',
            ),
          ),
          24,
          6,
        ]),
    ..._field(18, [
      24,
      2,
      if (bytes) ...[0x98, 2, 1],
      if (layout != _Layout.omitted) ...[0xc0, 2, unk],
      0xea,
      2,
      utf8.encode(label).length,
      ...utf8.encode(label),
    ]),
    ..._field(26, [
      ..._field(10, utf8.encode('identity')),
      24,
      0,
      32,
      1,
      40,
      1,
    ]),
  ]);
}

void main() {
  test('legacy and HF BPE still allow their configured literal merge', () {
    final snapshot =
        jsonDecode(_model(_Layout.zero, 'ab').toJson()) as Map<String, dynamic>;
    snapshot.remove('native_bpe');
    final legacy = TokenizerJsonLoader.fromJsonString(jsonEncode(snapshot));
    final hf = HuggingFaceTokenizerLoader.fromJsonString(
      jsonEncode({
        'model': {
          'type': 'BPE',
          'unk_token': 'ab',
          'vocab': {'ab': 0, 'a': 1, 'b': 2, '▁': 3},
          'merges': ['a b'],
        },
      }),
    );
    for (final t in [
      legacy,
      hf,
      TokenizerJsonLoader.fromJsonString(hf.toJson()),
    ]) {
      expect(BpeAlgorithmOptimized(vocab: t.vocab).tokenize('ab'), [0]);
      expect(t.encode('ab', addSpecialTokens: false).ids.last, 0);
    }
  });

  // Python SentencePiece 0.2.1, identity normalization, no dummy prefix.
  for (final layout in _Layout.values) {
    final a = layout == _Layout.zero ? 3 : 0;
    final u = layout == _Layout.zero ? 0 : 3;
    for (final (label, input, ids, spans) in [
      ('<unk>', '', <int>[], <(int, int)>[]),
      ('<unk>', 'ab', [a, 4], [(0, 1), (1, 2)]),
      ('<unk>', 'aa', [a, a], [(0, 1), (1, 2)]),
      ('<unk>', 'aab', [a, a, 4], [(0, 1), (1, 2), (2, 3)]),
      ('<unk>', 'a😀a', [a, u, a], [(0, 1), (1, 2), (2, 3)]),
      ('<unk>', '😀😀a', [u, a], [(0, 2), (2, 3)]),
      ('<unk>', 'a\r\nb', [a, u, 4], [(0, 1), (1, 3), (3, 4)]),
      ('X', 'Xa', [u, a], [(0, 1), (1, 2)]),
      ('XY', 'Xa', [u, a], [(0, 1), (1, 2)]),
      ('XY', 'XYa', [u, a], [(0, 2), (2, 3)]),
      ('XY', 'aXYb', [a, u, 4], [(0, 1), (1, 3), (3, 4)]),
      ('XY', 'XY😀b', [u, 4], [(0, 3), (3, 4)]),
      ('XY', 'XYXYb', [u, 4], [(0, 4), (4, 5)]),
      ('🐈🐕', '🐈🐕a', [u, a], [(0, 2), (2, 3)]),
      ('XYZ', 'XYZb', [u, 4], [(0, 3), (3, 4)]),
      ('ab', 'aab', [a, a, 4], [(0, 1), (1, 2), (2, 3)]),
    ]) {
      test([layout.name, label, jsonEncode(input)].join(' '), () async {
        final t = _model(layout, label);
        final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
        expect(t.vocab.unkId, u);
        expect(t.vocab.unkPiece, label);
        expect(t.vocab.pieceToId(label), u);
        expect(
          BpeAlgorithmOptimized(
            vocab: t.vocab,
          ).tokenize(t.normalizer.normalize(input)),
          ids,
        );
        for (final e in [
          t.encode(input),
          restored.encode(input),
          ...await t.encodeBatchParallel(List.filled(8, input), numWorkers: 2),
        ]) {
          expect(e.ids, ids);
          expect(e.offsets, spans);
        }
      });
    }
    test('byte fallback skips UNKNOWN spelling for ${layout.name}', () {
      final t = _model(layout, 'X', bytes: true);
      final e = t.encode('Xa');
      expect(e.ids, [5 + 0x58, a]);
      expect(e.offsets, [(0, 1), (1, 2)]);
      expect(
        BpeAlgorithmOptimized(
          vocab: t.vocab,
          byteFallback: true,
        ).tokenize('Xa'),
        e.ids,
      );
    });
  }
}
