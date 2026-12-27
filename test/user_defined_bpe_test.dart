import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm_optimized.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/model/model_proto.dart';
import 'package:test/test.dart';

import 'precompiled_charsmap_builder.dart';

// Python SentencePiece 0.2.3. A high-scoring x< competes with <a>.
// The ordinary x<a> must not absorb a frozen token either.
SentencePieceTokenizer _build({bool normalize = false, bool bytes = false}) {
  const words = [
    '<unk>',
    '<s>',
    '</s>',
    'x',
    '<',
    'a',
    '>',
    '<a>',
    'x<',
    '▁',
    'b',
    'ab',
    '<ab>',
    '<a>b',
    '<a>bc',
    'c',
    '😀한',
    'x<a>',
    '<Ａ>',
    'A',
    '<A>',
    'a b',
    'Ａ',
    '▁▁',
  ];
  const frozen = {7, 12, 13, 14, 16, 18, 20, 21, 23};
  final pieces = [
    for (final (i, word) in words.indexed)
      SentencePiece(
        piece: word,
        score: i == 8 || i == 17 ? -0.5 : -i.toDouble(),
        type: i == 0
            ? PieceType.unknown
            : i < 3
            ? PieceType.control
            : frozen.contains(i)
            ? PieceType.userDefined
            : PieceType.normal,
      ),
    if (bytes)
      for (var i = 0; i < 256; i++)
        SentencePiece(
          piece: '<0x${i.toRadixString(16).toUpperCase().padLeft(2, '0')}>',
          type: PieceType.byte,
        ),
  ];
  return SentencePieceTokenizer.fromModel(
    SentencePieceModel(
      pieces: pieces,
      trainerSpec: TrainerSpec(
        modelType: ModelType.bpe,
        vocabSize: pieces.length,
        byteFallback: bytes,
      ),
      normalizerSpec: NormalizerSpec(
        addDummyPrefix: normalize,
        removeExtraWhitespaces: normalize,
        precompiledCharsmap: normalize
            ? buildPrecompiledCharsmapBlob({'Ａ': 'A'})
            : null,
      ),
    ),
  );
}

void main() {
  test('optimized BPE discards stale pairs after overlapping merges', () {
    final ordinary = SentencePieceTokenizer.fromModel(
      SentencePieceModel(
        pieces: [
          const SentencePiece(piece: '<unk>', type: PieceType.unknown),
          for (final piece in ['a', 'b', 'c', 'ab', 'bc'])
            SentencePiece(piece: piece, score: piece == 'bc' ? 2 : 1),
        ],
        trainerSpec: const TrainerSpec(modelType: ModelType.bpe),
        normalizerSpec: const NormalizerSpec(addDummyPrefix: false),
      ),
    );
    final fast = BpeAlgorithmOptimized(vocab: ordinary.vocab);
    expect(ordinary.encode('abc', addSpecialTokens: false).ids, [1, 5]);
    expect(fast.tokenize('abc'), [1, 5]);
  });

  final t = _build();
  final opt = BpeAlgorithmOptimized(vocab: t.vocab);
  for (final row in <String, List<int>>{
    'x<a>': [3, 7],
    '<a>b': [13],
    'x<a>bc': [3, 14],
    '<ab><a>': [12, 7],
    '<a><a>': [7, 7],
    'x<': [8],
    '<ab': [4, 11],
    'x😀한ab': [3, 16, 11],
    '<Ａ>Ａ': [18, 22],
    'a b': [5, 9, 10],
    '  ': [23],
    '<a>  x': [7, 23, 3],
  }.entries) {
    test('native BPE preserves boundaries in "${row.key}"', () {
      expect(t.encode(row.key, addSpecialTokens: false).ids, row.value);
      expect(opt.tokenize(t.normalizer.normalize(row.key)), row.value);
    });
  }
  test('protect raw symbols before charsmap, then apply one dummy prefix', () {
    final mapped = _build(normalize: true);
    expect(mapped.normalizer.normalize('Ａ<Ａ>'), '▁A<Ａ>');
    expect(mapped.encode('Ａ<Ａ>', addSpecialTokens: false).ids, [9, 19, 18]);
    expect(mapped.encode('<a>  x', addSpecialTokens: false).ids, [9, 7, 9, 3]);
  });
  test('source rune spans, special tokens and byte fallback stay separate', () {
    final m = _build(bytes: true);
    final e = m.encode('x😀한é', addSpecialTokens: true);
    expect(e.ids, [1, 3, 16, 24 + 0xc3, 24 + 0xa9, 2]);
    expect(e.offsets, [(0, 0), (0, 1), (1, 3), (3, 4), (3, 4), (0, 0)]);
    expect(
      BpeAlgorithmOptimized(
        vocab: m.vocab,
        byteFallback: true,
      ).tokenize('x😀한é'),
      [3, 16, 24 + 0xc3, 24 + 0xa9],
    );
  });
  test(
    'runtime additions do not become frozen model pieces in workers',
    () async {
      final m = _build();
      m.addTokens(['<x>']);
      final batch = await m.encodeBatchParallel(
        List.filled(8, '<x><a>'),
        addSpecialTokens: false,
        numWorkers: 2,
      );
      for (final e in batch) {
        expect(e.ids, [4, 3, 6, 7]);
      }
    },
  );
  test('JSON preserves native symbols and runtime additions separately', () {
    final original = _build();
    original.addTokens(['<x>']);
    original.addSpecialTokens({'mask_token': '<mask>'});
    final restored = TokenizerJsonLoader.fromJsonString(original.toJson());
    expect(restored.getAddedVocab(), original.getAddedVocab());
    expect(restored.isAddedToken('<a>'), isFalse);
    expect(restored.isAddedToken('<x>'), isTrue);
    for (final m in [original, restored]) {
      final e = m.encode('<x><a>', addSpecialTokens: false);
      expect(e.ids, [4, 3, 6, 7]);
      expect(e.offsets, [(0, 1), (1, 2), (2, 3), (3, 6)]);
    }
    expect(
      TokenizerJsonLoader.fromJsonString(restored.toJson()).getAddedVocab(),
      original.getAddedVocab(),
    );
  });

  test('legacy JSON keeps native type 4 pieces frozen', () {
    final json = jsonDecode(_build().toJson());
    json['vocab'].remove('added_ids');
    final restored = TokenizerJsonLoader.fromJsonString(jsonEncode(json));
    expect(restored.encode('x<a>', addSpecialTokens: false).ids, [3, 7]);
  });

  test('rejects invalid runtime token metadata', () {
    final json = jsonDecode(_build().toJson());
    for (final invalid in [
      'x',
      [-1],
      [24],
      [3],
      ['7'],
    ]) {
      json['vocab']['added_ids'] = invalid;
      expect(
        () => TokenizerJsonLoader.fromJsonString(jsonEncode(json)),
        throwsFormatException,
      );
    }
  });

  test('charsmap preserves literal U+FEFF after a frozen symbol', () {
    final mapped = SentencePieceTokenizer.fromModel(
      SentencePieceModel(
        pieces: [
          const SentencePiece(piece: '<unk>', type: PieceType.unknown),
          const SentencePiece(piece: '<s>', type: PieceType.control),
          const SentencePiece(piece: '</s>', type: PieceType.control),
          const SentencePiece(piece: '<a>', type: PieceType.userDefined),
          const SentencePiece(piece: 'a'),
        ],
        trainerSpec: const TrainerSpec(modelType: ModelType.bpe),
        normalizerSpec: NormalizerSpec(
          addDummyPrefix: false,
          removeExtraWhitespaces: false,
          precompiledCharsmap: buildPrecompiledCharsmapBlob({'A': 'a'}),
        ),
      ),
    );
    final e = mapped.encode('<a>\ufeffA', addSpecialTokens: false);
    expect(e.ids, [3, 0, 4]);
    expect(e.offsets, [(0, 3), (3, 4), (4, 5)]);
    expect(
      mapped.normalizer.normalize('x<a>\ufeff\ufeffA<a>'),
      'x<a>\ufeff\ufeffa<a>',
    );
  });
  final model = Platform.environment['EMBEDDINGGEMMA_MODEL'];
  final corpus = Platform.environment['EMBEDDINGGEMMA_CORPUS'];
  test(
    'EmbeddingGemma: exact reference IDs for both BPE paths',
    () {
      final bytes = File(model!).readAsBytesSync();
      final data = File(corpus!).readAsBytesSync();
      expect(
        sha256.convert(bytes).toString(),
        'd6daa52d93d7aad10e8388bd526c4e501d914b47177398d1d9621f1fe48438c7',
      );
      expect(
        sha256.convert(data).toString(),
        'fa860bbda12945e5360c4ca050a18ecca382ceda70b0da136055148783fda99c',
      );
      final m = SentencePieceTokenizer.fromBytes(bytes);
      final fast = BpeAlgorithmOptimized(vocab: m.vocab, byteFallback: true);
      final fixture = jsonDecode(utf8.decode(data));
      expect(fixture['rows'], hasLength(501));
      for (final row in fixture['rows']) {
        final String text = fixture['prefixes'][row['prefix']] + row['text'];
        final expected = List<int>.from(row['ids']);
        // #50: before literal BOM preservation, only these lookup keys collide.
        if (m.vocab.idToPiece(237922).isEmpty) {
          if (row['name'] == 'tags/42') expected[0] = 140291;
          if (row['name'] == 'unicode/19') expected[0] = 88979;
        }
        expect(
          m.encode(text, addSpecialTokens: false).ids,
          expected,
          reason: row['name'],
        );
        expect(
          fast.tokenize(m.normalizer.normalize(text)),
          expected,
          reason: row['name'],
        );
      }
    },
    skip: model == null || corpus == null
        ? 'Set EMBEDDINGGEMMA_MODEL and EMBEDDINGGEMMA_CORPUS to the pinned files'
        : false,
  );
}
