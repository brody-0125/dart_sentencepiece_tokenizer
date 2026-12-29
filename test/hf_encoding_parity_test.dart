import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

typedef _Json = Map<String, dynamic>;

_Json _seq(String name, [int type = 0]) => {
  'Sequence': {'id': name, 'type_id': type},
};
_Json _special(String name, [int type = 0]) => {
  'SpecialToken': {'id': name, 'type_id': type},
};
_Json _bpe() => {
  'model': {
    'type': 'BPE',
    'vocab': {'<s>': 0, 'A': 1, '</s>': 2, '<unk>': 3, 'B': 4, '▁': 5},
    'unk_token': '<unk>',
    'merges': <String>[],
  },
};
_Json _template() => {
  'type': 'TemplateProcessing',
  'single': [_seq('A'), _special('tail')],
  'pair': [
    _special('start'),
    _seq('A'),
    _special('start', 1),
    _seq('B', 1),
    _special('tail', 1),
  ],
  'special_tokens': {
    'tail': {
      'id': 'tail',
      'ids': [2, 3],
      'tokens': ['</s>', '<unk>'],
    },
    'start': {
      'id': 'start',
      'ids': [0],
      'tokens': ['<s>'],
    },
  },
};

void main() {
  for (final normalized in [true, false]) {
    test(
      'longest single_word rejection leaves a gap (normalized=$normalized)',
      () {
        final spec = _bpe()
          ..['added_tokens'] = [
            {'id': 6, 'content': 'M', 'normalized': normalized},
            {
              'id': 7,
              'content': 'MN',
              'normalized': normalized,
              'single_word': true,
            },
            {'id': 8, 'content': 'N', 'normalized': normalized},
          ];
        final t = HuggingFaceTokenizerLoader.fromMap(
          spec,
          compatibilityMode: HfCompatibilityMode.huggingFace,
        );
        expect(t.encode('MNA').ids, [3, 3, 1]);
        expect(t.encode('MNA').wordIds, [0, 0, 0]);
        expect(t.encode('MNM').ids, [3, 3, 6]);
        expect(t.encode('MN').ids, [7]);
        expect(HuggingFaceTokenizerLoader.fromMap(spec).encode('MNA').ids, [
          6,
          8,
          5,
          1,
        ]);
      },
    );
  }

  for (final direction in SpPaddingDirection.values) {
    test('fixed padding is rounded once in HF mode ($direction)', () {
      for (final mode in HfCompatibilityMode.values) {
        final t =
            HuggingFaceTokenizerLoader.fromMap({
              ..._bpe(),
              'normalizer': {'type': 'Sequence', 'normalizers': <_Json>[]},
            }, compatibilityMode: mode)..enablePadding(
              length: 5,
              padToMultipleOf: 4,
              direction: direction,
              padTokenId: 3,
            );
        final batch = t.encodeBatch(['AA', 'A' * 8, 'A' * 9]);
        expect(batch.map((e) => e.length), [8, 8, 9]);
        expect(t.encode('AA').ids, batch.first.ids);
        expect(
          t.encode('A' * 9).length,
          mode == HfCompatibilityMode.dartDefault ? 12 : 9,
        );
        expect(
          t.encodePair('A' * 4, 'A' * 5).length,
          mode == HfCompatibilityMode.dartDefault ? 12 : 9,
        );
      }
    });
  }

  for (final mode in [
    HfPrecompiledMode.grapheme,
    HfPrecompiledMode.tokenizers0233,
  ]) {
    group(mode.name, () {
      SentencePieceTokenizer load(_Json data) =>
          HuggingFaceTokenizerLoader.fromMap(data, precompiledMode: mode);
      test(
        'preserves multi-ID suffix, pair placement and mask through snapshots and isolates',
        () async {
          final original = load({..._bpe(), 'post_processor': _template()});
          for (final t in [
            original,
            TokenizerJsonLoader.fromJsonString(original.toJson()),
          ]) {
            expect(t.numSpecialTokensToAdd(), 2);
            expect(t.numSpecialTokensToAdd(isPair: true), 4);
            expect(t.encode('').ids, [2, 3]);
            final e = t.encode('AB');
            expect(e.ids, [1, 4, 2, 3]);
            expect(e.tokens, ['A', 'B', '</s>', '<unk>']);
            expect(e.offsets, [(0, 1), (1, 2), (0, 0), (0, 0)]);
            expect(e.specialTokensMask, [0, 0, 1, 1]);
            expect(e.wordIds, [0, 0, null, null]);
            expect(t.encode('AB', addSpecialTokens: true).ids, e.ids);
            expect(t.encode('AB', addSpecialTokens: false).ids, [1, 4]);
            final pair = t.encodePair('A', 'B');
            expect(pair.ids, [0, 1, 0, 4, 2, 3]);
            expect(pair.typeIds, [0, 0, 1, 1, 1, 1]);
            expect(pair.sequenceIds, [null, 0, null, 1, null, null]);
            expect(pair.specialTokensMask, [1, 0, 1, 0, 1, 1]);
            expect(pair.offsets, [
              (0, 0),
              (0, 1),
              (0, 0),
              (0, 1),
              (0, 0),
              (0, 0),
            ]);
            expect(t.encodePair('A', 'B', addSpecialTokens: false).typeIds, [
              0,
              1,
            ]);
            expect(t.encodePair('AAA', 'B', maxLength: 6).ids, [
              0,
              1,
              0,
              4,
              2,
              3,
            ]);
            final batch = await t.encodeBatchParallel(
              List.filled(8, 'AB'),
              numWorkers: 2,
            );
            for (final output in batch) {
              expect(output.ids, e.ids);
              expect(output.wordIds, e.wordIds);
              expect(output.sequenceIds, e.sequenceIds);
            }
            t.enableTruncation(maxLength: 3);
            expect(t.encode('AB').ids, [1, 2, 3]);
          }
        },
      );
      test(
        'template references must resolve and have parallel IDs and spellings',
        () {
          for (final specials in [
            {},
            {
              'tail': {
                'ids': [2, 3],
                'tokens': ['</s>'],
              },
            },
          ]) {
            expect(
              () => load({
                ..._bpe(),
                'post_processor': {..._template(), 'special_tokens': specials},
              }),
              throwsFormatException,
            );
          }
        },
      );
      test('explicit config overrides the HF post processor', () {
        final t = HuggingFaceTokenizerLoader.fromMap(
          {..._bpe(), 'post_processor': _template()},
          precompiledMode: mode,
          config: const SentencePieceConfig(),
        );
        expect(t.encode('A').ids, [1]);
      });
      test(
        'ordered marker prefix and normalized matches preserve word indices',
        () {
          final t = load({
            ..._bpe(),
            'normalizer': {
              'type': 'Sequence',
              'normalizers': [
                {'type': 'Prepend', 'prepend': '▁'},
                {
                  'type': 'Replace',
                  'pattern': {'String': ' '},
                  'content': '▁',
                },
              ],
            },
            'added_tokens': [
              {'id': 0, 'content': '<s>', 'normalized': true, 'special': true},
            ],
          });
          expect(t.normalizer.normalize(' A'), '▁▁A');
          final e = t.encode(' <s> A');
          expect(e.tokens, ['▁', '▁<s>', '▁', 'A']);
          expect(e.ids, [5, 0, 5, 1]);
          expect(e.wordIds, [0, 1, 2, 2]);
          expect(e.offsets, [(0, 1), (0, 4), (4, 5), (5, 6)]);
        },
      );
      test('unigram unknowns use normalized surface forms', () {
        final t = load({
          'model': {
            'type': 'Unigram',
            'unk_id': 0,
            'vocab': [
              ['<unk>', 0.0],
              ['A', -1.0],
            ],
          },
        });
        final e = t.encode('A🫠한', addSpecialTokens: true);
        expect(e.tokens, ['A', '🫠한']);
        expect(e.ids, [1, 0]);
        expect(e.offsets, [(0, 1), (1, 3)]);
      });
      test(
        'pair truncation preserves direction, tie rules and settings after errors',
        () {
          final t = load(_bpe())
            ..enableTruncation(
              maxLength: 4,
              direction: SpTruncationDirection.left,
            );
          expect(t.encodePair('ABA', 'AB').ids, [4, 1, 1, 4]);
          expect(t.encodePairBatch([('ABA', 'AB')]).single.offsets, [
            (1, 2),
            (2, 3),
            (0, 1),
            (1, 2),
          ]);
          expect(t.encodePair('ABA', 'BAB', maxLength: 5).sequenceIds, [
            0,
            0,
            1,
            1,
            1,
          ]);
          t.enablePadding(length: 6);
          expect(
            () => t.encodePairBatch(
              [('ABA', 'AB')],
              strategy: TruncationStrategy.onlyFirst,
              maxLength: 2,
            ),
            throwsArgumentError,
          );
          expect(t.padding?.length, 6);
          expect(t.truncation?.direction, SpTruncationDirection.left);
          expect(t.encodePair('ABA', 'AB').length, 6);
          expect(t.encode('A').sequenceIds, List.filled(6, 0));
        },
      );
      test(
        'repeat templates truncate before expansion in workers and batches',
        () async {
          final t =
              load({
                  ..._bpe(),
                  'post_processor': {
                    'type': 'TemplateProcessing',
                    'single': [_seq('A'), _seq('A')],
                    'pair': [_seq('A'), _seq('B', 1), _seq('A')],
                    'special_tokens': <String, dynamic>{},
                  },
                })
                ..enableTruncation(maxLength: 2)
                ..enablePadding(length: 5);
          final inputs = List.filled(9, 'ABA');
          for (final e in [
            t.encode('ABA'),
            ...t.encodeBatch(inputs),
            ...await t.encodeBatchParallel(inputs, numWorkers: 2),
          ]) {
            expect(e.ids.take(4), [1, 4, 1, 4]);
            expect(e.sequenceIds, [null, null, 0, 0, null]);
          }
          expect(t.encodePair('A', 'B').sequenceIds, [null, 1, 0, null, null]);
        },
      );
      test('HF whitespace in splitting and stripped added tokens', () {
        final t = load({
          ..._bpe(),
          'pre_tokenizer': {'type': 'WhitespaceSplit'},
        });
        expect(t.encode('A\u0085B').ids, [1, 4]);
        expect(t.encode('A\ufeffB').ids, [1, 3, 4]);
        final added = load({
          ..._bpe(),
          'added_tokens': [
            {
              'id': 6,
              'content': '<mask>',
              'lstrip': true,
              'rstrip': true,
              'normalized': false,
              'special': true,
            },
          ],
        });
        expect(added.encode('\u0085<mask>\u0085').offsets, [(0, 8)]);
        expect(added.encode('\ufeff<mask>').offsets.last, (1, 7));
      });
      test('HF regex classes, complements, escapes and literal strings', () {
        for (final (kind, pattern, input, expected) in [
          ('Regex', r'\s+', '\u0085 \ufeff', 'A\ufeff'),
          ('Regex', r'[\s]', '\u0085\ufeff', 'A\ufeff'),
          ('Regex', r'[^\s]', '\u0085\ufeff', '\u0085A'),
          ('Regex', r'\S', '\u0085\ufeff', '\u0085A'),
          ('Regex', r'[\S]', '\u0085\ufeff', '\u0085A'),
          ('Regex', r'\\s', r'\s ', 'A '),
          ('String', r'\s', r'\s ', 'A '),
        ]) {
          final t = load({
            ..._bpe(),
            'normalizer': {
              'type': 'Replace',
              'pattern': {kind: pattern},
              'content': 'A',
            },
          });
          for (final m in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
            expect(m.normalizer.normalize(input), expected, reason: pattern);
          }
        }
      });
      test('wildcard excludes only LF and respects literal dots', () {
        for (final pattern in [r'\.', '[.]', '.']) {
          final t = load({
            ..._bpe(),
            'normalizer': {
              'type': 'Replace',
              'pattern': {'Regex': pattern},
              'content': 'A',
            },
          });
          final expected = pattern == '.' ? 'AA\nAAA' : 'A\r\n\u2028\u2029🫠';
          for (final m in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
            expect(m.normalizer.normalize('.\r\n\u2028\u2029🫠'), expected);
            expect(m.encode('.\r\n\u2028\u2029🫠').offsets, [
              for (var i = 0; i < 6; i++) (i, i + 1),
            ]);
          }
        }
      });
    });
  }
}
