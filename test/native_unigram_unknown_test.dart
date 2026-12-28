import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/model/model_proto.dart';
import 'package:test/test.dart';

import '../tool/fixtures/store.dart';
import 'pinned_model_checks.dart';
import 'precompiled_charsmap_builder.dart';

List<int> _field(int tag, List<int> data) => [tag, data.length, ...data];

SentencePieceTokenizer _native({
  bool spec = true,
  bool bytes = false,
  int byteStart = 6,
}) {
  final words = [
    '<unk>',
    '<s>',
    '</s>',
    '▁',
    'a',
    'b',
    if (bytes)
      for (var id = 6; id < byteStart; id++) 'word$id',
    if (bytes)
      for (var i = 0; i < 256; i++)
        '<0x${i.toRadixString(16).toUpperCase().padLeft(2, '0')}>',
  ];
  return SentencePieceTokenizer.fromBytes([
    for (final (id, word) in words.indexed)
      ..._field(10, [
        ..._field(10, utf8.encode(word)),
        24,
        id == 0
            ? 2
            : id < 3
            ? 3
            : id >= byteStart
            ? 6
            : 1,
      ]),
    if (spec)
      ..._field(18, [
        24,
        1,
        if (bytes) ...[0x98, 2, 1],
      ]),
  ], config: const SentencePieceConfig(addBosToken: true, addEosToken: true));
}

void main() {
  for (final spec in [false, true]) {
    test('native Unigram, trainer spec present: $spec', () {
      final t = _native(spec: spec);
      expect(t.fuseUnknownTokens, isTrue);
      final cases = <String, (List<int>, List<(int, int)>)>{
        '中文 文字': ([3, 0, 3, 0], [(0, 0), (0, 2), (2, 3), (3, 5)]),
        '한글😀': ([3, 0], [(0, 0), (0, 3)]),
        'a中b': ([3, 4, 0, 5], [(0, 0), (0, 1), (1, 2), (2, 3)]),
        'αβa😀日': ([3, 0, 4, 0], [(0, 0), (0, 2), (2, 3), (3, 5)]),
        '  a   中文  ': ([3, 4, 3, 0], [(2, 2), (2, 3), (3, 6), (6, 8)]),
        'a▁中文': ([3, 4, 3, 0], [(0, 0), (0, 1), (1, 2), (2, 4)]),
        '': ([], []),
      };
      for (final entry in cases.entries) {
        final e = t.encode(entry.key, addSpecialTokens: false);
        expect(e.ids, entry.value.$1, reason: entry.key);
        expect(e.offsets, entry.value.$2, reason: entry.key);
      }
    });
  }
  for (final spec in [false, true]) {
    test('native UNKNOWN piece defines the fallback ID, spec=$spec', () async {
      // SentencePiece 0.2.3 uses the piece type even when unk_id is absent.
      // ID 0 is an ordinary token and must never be fused with its neighbor.
      final native = SentencePieceTokenizer.fromBytes([
        for (final (word, type) in [
          ('a', 1),
          ('<s>', 3),
          ('</s>', 3),
          ('▁', 1),
          ('<other>', 2),
          ('b', 1),
        ])
          ..._field(10, [..._field(10, utf8.encode(word)), 24, type]),
        if (spec) ..._field(18, [24, 1]),
      ]);
      for (final t in [
        native,
        TokenizerJsonLoader.fromJsonString(native.toJson()),
      ]) {
        expect(t.vocab.unkId, 4);
        expect(t.vocab.unkPiece, '<other>');
        expect(t.convertTokensToIds(['a', 'unknown']), [0, 4]);
        const input = 'aa中😀ab';
        for (final e in [
          t.encode(input, addSpecialTokens: false),
          ...await t.encodeBatchParallel(
            List.filled(8, input),
            numWorkers: 2,
            addSpecialTokens: false,
          ),
        ]) {
          expect(e.ids, [3, 0, 0, 4, 0, 5]);
          expect(e.offsets, [(0, 0), (0, 1), (1, 2), (2, 4), (4, 5), (5, 6)]);
        }
      }
    });
  }
  test('special tokens, JSON and workers retain spans', () async {
    final t = _native();
    final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
    for (final e in [
      t.encode('中文a'),
      restored.encode('中文a'),
      ...await t.encodeBatchParallel(List.filled(8, '中文a'), numWorkers: 2),
    ]) {
      expect(e.ids, [1, 3, 0, 4, 2]);
      expect(e.offsets, [(0, 0), (0, 0), (0, 2), (2, 3), (0, 0)]);
    }
  });
  test('native byte fallback preserves every byte', () {
    final t = _native(bytes: true);
    expect(t.fuseUnknownTokens, isFalse);
    final e = t.encode('中😀a', addSpecialTokens: false);
    expect(e.ids, [3, for (final b in utf8.encode('中😀')) 6 + b, 4]);
    expect(e.offsets, [
      (0, 0),
      ...List.filled(3, (0, 1)),
      ...List.filled(4, (1, 2)),
      (2, 3),
    ]);
  });
  test('byte fallback preserves vocabulary IDs across 16-bit boundaries', () {
    // The fallback table stores vocabulary IDs, not the byte values.
    for (final start in [32766, 65534]) {
      final t = _native(bytes: true, byteStart: start);
      for (var value = 0; value < 256; value++) {
        expect(t.vocab.valueToByteToken(value), start + value);
      }
      const text = 'a中😀b';
      final result = t.encode(text, addSpecialTokens: false);
      expect(result.ids, [
        3,
        4,
        for (final b in utf8.encode('中😀')) start + b,
        5,
      ]);
      expect(t.decode(result.ids), text);
      expect(result.offsets.last, (3, 4));
    }
  });
  test('native BYTE labels are lookup keys, never input pieces', () {
    final native = _native(bytes: true);
    for (final t in [
      native,
      TokenizerJsonLoader.fromJsonString(native.toJson()),
    ]) {
      for (var value = 0; value < 256; value++) {
        final label =
            '<0x${value.toRadixString(16).toUpperCase().padLeft(2, '0')}>';
        expect(t.vocab.pieceToId(label), 6 + value);
        expect(t.vocab.valueToByteToken(value), 6 + value);
        final input = 'a${label}b';
        final e = t.encode(input, addSpecialTokens: false);
        expect(e.ids, [
          3,
          4,
          for (final b in utf8.encode(label)) 6 + b,
          5,
        ], reason: label);
        // The first byte for '<' is named <0x3C>. Even that exact input
        // must advance one scalar, not the whole six-character label.
        expect(e.offsets, [
          (0, 0),
          for (var i = 0; i < input.length; i++) (i, i + 1),
        ], reason: label);
        expect(t.decode(e.ids), input);
      }
    }
  });
  test('native Unigram matches by piece type, not marker spelling', () {
    final t = SentencePieceTokenizer.fromBytes([
      for (final (piece, type) in [
        ('<unk>', 2),
        ('<s>', 3),
        ('</s>', 3),
        ('▁', 1),
        ('<0x41>', 1),
        ('zz', 5),
        ('xx', 4),
      ])
        ..._field(10, [..._field(10, utf8.encode(piece)), 24, type]),
    ]);
    expect(t.vocab.pieceToId('zz'), 5);
    final e = t.encode('zz<0x41>xx', addSpecialTokens: false);
    expect(e.ids, [3, 0, 4, 6]);
    expect(e.offsets, [(0, 0), (0, 2), (2, 8), (8, 10)]);
  });
  test('native user-defined pieces separate unknowns before mapping', () async {
    final t = SentencePieceTokenizer.fromModel(
      SentencePieceModel(
        pieces: [
          const SentencePiece(piece: '<unk>', type: PieceType.unknown),
          const SentencePiece(piece: '▁'),
          const SentencePiece(piece: 'a'),
          for (final token in ['Ｘ', 'ＸＹ', '😀㍿', '\u030a'])
            SentencePiece(piece: token, type: PieceType.userDefined),
        ],
        trainerSpec: const TrainerSpec(nativeUnigram: true, fuseUnk: true),
        normalizerSpec: NormalizerSpec(
          precompiledCharsmap: buildPrecompiledCharsmapBlob({
            'Ｘ': 'X',
            'Ｙ': 'Y',
            '㍿': '株式会社',
            'A\u030a': 'Å',
            'Ａ': 'a',
            '!': '',
          }),
        ),
      ),
    );
    // Runtime additions are still normalized like ordinary input.
    t.addTokens(['Ａ']);
    const input = '中ＸＹ😀😀㍿!Ａ';
    for (final m in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
      expect(m.normalizer.normalize(input), '▁中ＸＹ😀😀㍿a');
      // The charsmap can consume a combining mark from an earlier position.
      expect(m.normalizer.normalize('中A\u030a😀'), '▁中Å😀');
      expect(m.encode('中A\u030a😀', addSpecialTokens: false).ids, [1, 0]);
      expect(m.encode('中\u030a😀', addSpecialTokens: false).ids, [1, 0, 6, 0]);
      for (final e in [
        m.encode(input, addSpecialTokens: false),
        ...await m.encodeBatchParallel(
          List.filled(8, input),
          numWorkers: 2,
          addSpecialTokens: false,
        ),
      ]) {
        expect(e.ids, [1, 0, 4, 0, 5, 2]);
        expect(e.offsets, [(0, 0), (0, 1), (1, 3), (3, 4), (4, 7), (7, 8)]);
      }
    }
  });
  test('HF Unigram keeps literal byte labels and per-character byte spans', () {
    // Hugging Face tokenizers 0.23.3 with the matching ByteFallback decoder.
    final t = HuggingFaceTokenizerLoader.fromJsonString(
      jsonEncode({
        'normalizer': {'type': 'Sequence', 'normalizers': []},
        'model': {
          'type': 'Unigram',
          'unk_id': 0,
          'byte_fallback': true,
          'vocab': [
            ['<unk>', 0],
            ['a', -1],
            ['b', -1],
            ['▁', -1],
            for (var i = 0; i < 256; i++)
              ['<0x${i.toRadixString(16).toUpperCase().padLeft(2, '0')}>', -1],
          ],
        },
        'decoder': {'type': 'ByteFallback'},
      }),
    );
    for (final m in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
      final literal = m.encode('a<0x41>b', addSpecialTokens: false);
      expect(literal.ids, [1, 69, 2]);
      expect(literal.offsets, [(0, 1), (1, 7), (7, 8)]);
      expect(m.decode(literal.ids), 'aAb');
      final bytes = m.encode('a中b', addSpecialTokens: false);
      expect(bytes.ids, [1, 232, 188, 177, 2]);
      expect(bytes.offsets, [(0, 1), (1, 2), (1, 2), (1, 2), (2, 3)]);
    }
  });
  test('partial fallback keeps the full unknown span and following token', () {
    // tokenizers 0.23.3. This vocabulary supports é, but has no bytes for
    // either 中 or 😀. Their single UNK still covers both source characters.
    final t = HuggingFaceTokenizerLoader.fromMap({
      'normalizer': {'type': 'Sequence', 'normalizers': []},
      'model': {
        'type': 'Unigram',
        'unk_id': 0,
        'byte_fallback': true,
        'vocab': [
          ['<unk>', 0],
          ['a', -1],
          ['b', -1],
          ['<0xC3>', -1],
          ['<0xA9>', -1],
        ],
      },
      'decoder': {'type': 'ByteFallback'},
    });
    for (final m in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
      final e = m.encode('a中😀a😀中b', addSpecialTokens: false);
      expect(e.ids, [1, 0, 1, 0, 2]);
      expect(e.offsets, [(0, 1), (1, 3), (3, 4), (4, 6), (6, 7)]);
    }
  });
  for (final fuse in [true, false]) {
    test('HF fuse_unk=$fuse survives JSON', () {
      final t = HuggingFaceTokenizerLoader.fromJsonString(
        jsonEncode({
          'normalizer': {'type': 'Sequence', 'normalizers': []},
          'model': {
            'type': 'Unigram',
            'unk_id': 0,
            'fuse_unk': fuse,
            'vocab': [
              ['<unk>', 0],
              ['a', -1],
            ],
          },
        }),
      );
      for (final m in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
        final e = m.encode('中😀a', addSpecialTokens: false);
        expect(e.ids, fuse ? [0, 1] : [0, 0, 1]);
        expect(e.offsets, fuse ? [(0, 2), (2, 3)] : [(0, 1), (1, 2), (2, 3)]);
      }
    });
  }
  test('added token separates unknown runs and preserves source positions', () {
    final t = _native();
    t.addTokens(['<sep>']);
    final e = t.encode('中文<sep>😀日', addSpecialTokens: false);
    expect(e.ids, [3, 0, 6, 0]);
    expect(e.offsets, [(0, 0), (0, 2), (2, 7), (7, 9)]);
  });
  for (final score in [0.0, double.negativeInfinity]) {
    test('charsmap boundaries survive fusion with UNK score $score', () {
      final t = SentencePieceTokenizer.fromModel(
        SentencePieceModel(
          pieces: [
            SentencePiece(
              piece: '<unk>',
              type: PieceType.unknown,
              score: score,
            ),
            for (final piece in ['▁', 'a', 'b']) SentencePiece(piece: piece),
          ],
          trainerSpec: const TrainerSpec(fuseUnk: true),
          normalizerSpec: NormalizerSpec(
            precompiledCharsmap: buildPrecompiledCharsmapBlob({
              'X': 'ab',
              'YZ': '中',
              '!': '',
            }),
          ),
        ),
      );
      final e = t.encode('X中文!aYZ😀b', addSpecialTokens: false);
      expect(e.ids, [1, 2, 3, 0, 2, 0, 3]);
      expect(e.offsets, [
        (0, 0),
        (0, 0),
        (0, 1),
        (1, 4),
        (4, 5),
        (5, 8),
        (8, 9),
      ]);
    });
  }
  for (final spec in [false, true]) {
    test(
      'native reserved labels stay out of segmentation, spec=$spec',
      () async {
        final native = _native(spec: spec);
        // Reserved IDs still work for lookup and special-token insertion.
        for (final t in [
          native,
          TokenizerJsonLoader.fromJsonString(native.toJson()),
        ]) {
          expect(t.convertTokensToIds(['<unk>', '<s>', '</s>']), [0, 1, 2]);
          const text = '中<s>😀</s>a';
          for (final e in [
            t.encode(text, addSpecialTokens: false),
            ...await t.encodeBatchParallel(
              List.filled(8, text),
              numWorkers: 2,
              addSpecialTokens: false,
            ),
          ]) {
            expect(e.ids, [3, 0, 4]);
            expect(e.offsets, [(0, 0), (0, 9), (9, 10)]);
          }
        }
      },
    );
  }
  for (final added in [false, true]) {
    test('HF literal unknown preserves added_tokens=$added after reload', () {
      final t = HuggingFaceTokenizerLoader.fromJsonString(
        jsonEncode({
          'normalizer': {'type': 'Sequence', 'normalizers': []},
          'model': {
            'type': 'Unigram',
            'unk_id': 0,
            'vocab': [
              ['<unk>', 0],
              ['a', -1],
              ['<', -1],
              ['>', -1],
            ],
          },
          if (added)
            'added_tokens': [
              {
                'id': 0,
                'content': '<unk>',
                'special': true,
                'normalized': false,
              },
            ],
        }),
      );
      for (final m in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
        final e = m.encode('中<unk>😀', addSpecialTokens: false);
        expect(e.ids, added ? [0, 0, 0] : [0]);
        expect(e.offsets, added ? [(0, 1), (1, 6), (6, 7)] : [(0, 7)]);
        expect(m.encode('<unk>', addSpecialTokens: false).ids, [0]);
      }
    });
  }
  test('a deletion ends leading whitespace trimming before dummy prefix', () {
    final t = SentencePieceTokenizer.fromModel(
      SentencePieceModel(
        pieces: [
          const SentencePiece(piece: '<unk>', type: PieceType.unknown),
          const SentencePiece(piece: '▁'),
        ],
        trainerSpec: const TrainerSpec(fuseUnk: true),
        normalizerSpec: NormalizerSpec(
          precompiledCharsmap: buildPrecompiledCharsmapBlob({'!': ''}),
        ),
      ),
    );
    for (final (text, start) in [(' !中', 1), ('! 中', 0), ('  中', 2)]) {
      final e = t.encode(text, addSpecialTokens: false);
      expect(e.offsets, [(start, 2), (2, 3)], reason: text);
    }
  });
  test('legacy snapshots keep their original matching policy', () {
    final snapshot = jsonDecode(_native().toJson()) as Map<String, dynamic>;
    expect(snapshot.remove('native_unigram'), true);
    final legacy = TokenizerJsonLoader.fromJsonString(jsonEncode(snapshot));
    expect(legacy.encode('<s>', addSpecialTokens: false).ids, [3, 1]);
  });
  test('invalid snapshot metadata fails before encoding', () {
    final snapshot = jsonDecode(_native().toJson()) as Map<String, dynamic>;
    for (final invalid in [
      {'native_unigram': 'true'},
      {
        'added_tokens': [
          {'id': -1, 'content': 'a'},
        ],
      },
      {
        'added_tokens': [
          {'id': 0, 'content': 'a'},
        ],
      },
      {
        'added_tokens': [
          {'id': 0, 'content': '<unk>', 'special': 1},
        ],
      },
    ]) {
      expect(
        () => TokenizerJsonLoader.fromJsonString(
          jsonEncode({...snapshot, ...invalid}),
        ),
        throwsFormatException,
      );
    }
  });
  test('runtime special tokens remain matchable in native workers', () async {
    final native = _native();
    native.addSpecialTokens({'sep_token': '<sep>'});
    for (final t in [
      native,
      TokenizerJsonLoader.fromJsonString(native.toJson()),
    ]) {
      const text = '中中<sep>😀日';
      for (final e in [
        t.encode(text, addSpecialTokens: false),
        ...await t.encodeBatchParallel(
          List.filled(8, text),
          addSpecialTokens: false,
          numWorkers: 2,
        ),
      ]) {
        expect(e.ids, [3, 0, 6, 0]);
        expect(e.offsets, [(0, 0), (0, 2), (2, 7), (7, 9)]);
      }
    }
  });
  test('long unknown runs consume complete scalar ranges', () {
    final e = _native().encode(
      "${'中😀' * 5000}a${'α' * 2000}",
      addSpecialTokens: false,
    );
    expect(e.ids, [3, 0, 4, 0]);
    expect(e.offsets, [(0, 0), (0, 10000), (10000, 10001), (10001, 12001)]);
  });
  final path = Platform.environment['T5_SPIECE_MODEL'];
  group(
    '[native-t5]',
    () {
      late SentencePieceTokenizer t;
      setUpAll(() {
        final file = fixtures['native-t5']!.files.single;
        t = SentencePieceTokenizer.fromBytes(file.read(File(path!)));
      });
      for (final (i, (text, ids, offsets)) in [
        ('中中<unk>', [3, 2, 6513, 3155], [(0, 0), (0, 3), (3, 6), (6, 7)]),
        ('中中<pad>', [3, 2, 5612, 3155], [(0, 0), (0, 3), (3, 6), (6, 7)]),
        ('\u0001\t中', [3, 2], [(0, 2), (2, 3)]),
        ('中文 文字', [3, 2, 3, 2], [(0, 0), (0, 2), (2, 3), (3, 5)]),
        ('日本語', [3, 2], [(0, 0), (0, 3)]),
        ('한글😀', [3, 2], [(0, 0), (0, 3)]),
        ('query: αβγ', [11417, 10, 3, 2], [(0, 5), (5, 6), (6, 7), (7, 10)]),
        ('a中b', [3, 9, 2, 115], [(0, 0), (0, 1), (1, 2), (2, 3)]),
        ('Ａ中😀a', [71, 2, 9], [(0, 1), (1, 3), (3, 4)]),
        ('中ﬁ😀', [3, 2, 89, 23, 2], [(0, 0), (0, 1), (1, 1), (1, 2), (2, 3)]),
        ('A\u030a中文', [3, 2], [(0, 0), (0, 4)]),
        ('中文\u0001a', [3, 2, 9], [(0, 0), (0, 3), (3, 4)]),
        ('中\t中', [3, 2, 3, 2], [(0, 0), (0, 1), (1, 2), (2, 3)]),
        ('中文  文字', [3, 2, 3, 2], [(0, 0), (0, 2), (2, 4), (4, 6)]),
        ('hello world', [21820, 296], [(0, 5), (5, 11)]),
      ].indexed) {
        test('offsets/$i ${jsonEncode(text)}', () {
          final e = t.encode(text, addSpecialTokens: false);
          expect(e.ids, ids, reason: text);
          expect(e.offsets, offsets, reason: text);
        });
      }
      test('routes', () async {
        await checkPinnedModelRoutes(
          t,
          fixedIds: [3, 9, 2, 115],
          decoded: 'ab',
          withSpecials: 'a<unk>b',
        );
      });
    },
    timeout: const Timeout(Duration(minutes: 2)),
    skip: path == null
        ? 'Set T5_SPIECE_MODEL to the pinned model from #54'
        : false,
  );
}
