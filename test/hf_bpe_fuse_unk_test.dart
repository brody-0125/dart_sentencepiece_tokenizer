import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm_optimized.dart';
import 'package:test/test.dart';

SentencePieceTokenizer _model(
  bool? fuse, {
  HfCompatibilityMode mode = HfCompatibilityMode.huggingFace,
  bool added = false,
  bool bytes = false,
  String unk = '<unk>',
}) => HuggingFaceTokenizerLoader.fromJsonString(
  jsonEncode({
    if (added)
      'added_tokens': [
        {'id': 5, 'content': '[T]', 'normalized': false},
      ],
    'normalizer': {'type': 'Sequence', 'normalizers': []},
    'model': {
      'type': 'BPE',
      'unk_token': unk,
      if (fuse != null) 'fuse_unk': fuse,
      'byte_fallback': bytes,
      'vocab': {
        'a': 0,
        'b': 1,
        '한': 2,
        unk: 3,
        '한a': 4,
        if (bytes) ...{'<0xC3>': 5, '<0xA9>': 6},
      },
      'merges': ['한 a'],
    },
  }),
  compatibilityMode: mode,
);

void main() {
  test('1.4.4 default keeps adjacent unknown IDs across routes', () async {
    final t = _model(true, mode: HfCompatibilityMode.dartDefault);
    for (final model in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
      expect(model.fuseUnknownTokens, isFalse);
      expect(model.encode('xx').ids, [3, 3]);
      expect(BpeAlgorithmOptimized(vocab: model.vocab).tokenize('xx'), [3, 3]);
      final batch = await model.encodeBatchParallel([
        'xx',
        'xxx',
      ], numWorkers: 2);
      expect(batch.last.ids, [3, 3, 3]);
    }
  });
  for (final flag in [true, false, null]) {
    test('HF BPE fuse_unk=$flag preserves rune spans across routes', () async {
      final t = _model(flag);
      final fused = flag == true;
      final cases = [
        ('🫠🫠', fused ? [3] : [3, 3], fused ? [(0, 2)] : [(0, 1), (1, 2)]),
        (
          '🫠x한a',
          fused ? [3, 4] : [3, 3, 4],
          fused ? [(0, 2), (2, 4)] : [(0, 1), (1, 2), (2, 4)],
        ),
        (
          '한axy',
          fused ? [4, 3] : [4, 3, 3],
          fused ? [(0, 2), (2, 4)] : [(0, 2), (2, 3), (3, 4)],
        ),
        (
          'a🫠🫠b',
          fused ? [0, 3, 1] : [0, 3, 3, 1],
          fused ? [(0, 1), (1, 3), (3, 4)] : [(0, 1), (1, 2), (2, 3), (3, 4)],
        ),
        ('🫠a🫠', [3, 0, 3], [(0, 1), (1, 2), (2, 3)]),
        ('한ab', [4, 1], [(0, 2), (2, 3)]),
        ('aa', [0, 0], [(0, 1), (1, 2)]),
        ('', <int>[], <(int, int)>[]),
      ];
      final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
      final optimized = BpeAlgorithmOptimized(vocab: t.vocab);
      final batch = await t.encodeBatchParallel(
        [for (final c in cases) c.$1],
        numWorkers: 2,
        addSpecialTokens: false,
      );
      for (final (i, (input, ids, offsets)) in cases.indexed) {
        for (final e in [
          t.encode(input, addSpecialTokens: false),
          restored.encode(input, addSpecialTokens: false),
          batch[i],
        ]) {
          expect(e.ids, ids, reason: input);
          expect(e.offsets, offsets, reason: input);
        }
        final spans = <(int, int)>[];
        final optimizedIds = optimized.tokenize(
          input,
          emit: fused ? (_, start, end) => spans.add((start, end)) : null,
        );
        expect(optimizedIds, ids, reason: input);
        if (fused) expect(spans, offsets, reason: input);
      }
      expect(restored.fuseUnknownTokens, fused);
    });
  }

  test('a literal UNKNOWN symbol separates two unknown runs', () {
    final e = _model(true, unk: 'X').encode('xxXyy', addSpecialTokens: false);
    expect(e.ids, [3, 3, 3]);
    expect(e.offsets, [(0, 2), (2, 3), (3, 5)]);
  });

  test('added tokens break fusion', () {
    final t = _model(true, added: true);
    for (final model in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
      final e = model.encode('xx[T]🫠🫠', addSpecialTokens: false);
      expect(e.ids, [3, 5, 3]);
      expect(e.offsets, [(0, 2), (2, 5), (5, 7)]);
    }
  });

  test('byte fallback keeps each byte aligned to its source rune', () {
    final t = _model(true, bytes: true);
    const input = 'éé🫠🫠b';
    final e = t.encode(input, addSpecialTokens: false);
    expect(e.ids, [5, 6, 5, 6, 3, 1]);
    expect(e.offsets, [(0, 1), (0, 1), (1, 2), (1, 2), (2, 4), (4, 5)]);
    expect(
      BpeAlgorithmOptimized(vocab: t.vocab, byteFallback: true).tokenize(input),
      e.ids,
    );
  });

  // With an incomplete byte alphabet, keep the library's source-order
  // contract even if a successful fallback follows an unknown run.
  test('a byte sequence separates unknown runs in source order', () {
    final t = _model(true, bytes: true);
    for (final model in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
      final e = model.encode('xxé🫠🫠b', addSpecialTokens: false);
      expect(e.ids, [3, 5, 6, 3, 1]);
      expect(e.offsets, [(0, 2), (2, 3), (2, 3), (3, 5), (5, 6)]);
    }
  });

  // facebook/nllb-200-distilled-600M @ 3045d0b0a7b9fac1fd50d7733d14205efcd12d8e
  // Raw IDs and offsets from Python tokenizers 0.23.3.
  final path = Platform.environment['NLLB_TOKENIZER_JSON'];
  test(
    'pinned NLLB BPE input parity',
    () async {
      final bytes = await File(path!).readAsBytes();
      expect(
        sha256.convert(bytes).toString(),
        'e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665',
      );
      final legacy = TokenizerJsonLoader.fromJsonString(utf8.decode(bytes));
      expect(legacy.encode('𐐀🫠', addSpecialTokens: false).ids, [
        248059,
        3,
        3,
      ]);
      final t = HuggingFaceTokenizerLoader.fromJsonString(
        utf8.decode(bytes),
        compatibilityMode: HfCompatibilityMode.huggingFace,
      );
      for (final (input, ids, offsets) in [
        ('🫠🫠', [248059, 3], [(0, 1), (0, 2)]),
        ('한글🫠🫠', [2180, 250636, 3], [(0, 1), (1, 2), (2, 4)]),
        ('a🫠🫠b', [9, 3, 248076], [(0, 1), (1, 3), (3, 4)]),
        ('🫠a🫠', [248059, 3, 248060, 3], [(0, 1), (0, 1), (1, 2), (2, 3)]),
        ('ab', [513], [(0, 2)]),
      ]) {
        final e = t.encode(input, addSpecialTokens: false);
        expect(e.ids, ids, reason: input);
        expect(e.offsets, offsets, reason: input);
      }
    },
    skip: path == null
        ? 'Set NLLB_TOKENIZER_JSON to the pinned tokenizer.json'
        : false,
  );
}
