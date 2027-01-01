import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm_optimized.dart';
import 'package:test/test.dart';

const _pieces = ['<unk>', 'a', 'b', 'ab', 'c', 'bc', 'abc', 'd', 'cd'];

SentencePieceTokenizer _load(
  List<dynamic> merges, [
  Map<String, dynamic> options = const {},
]) => HuggingFaceTokenizerLoader.fromMap({
  'model': {
    'type': 'BPE',
    'unk_token': '<unk>',
    'vocab': {for (final (i, p) in _pieces.indexed) p: i},
    'merges': merges,
    ...options,
  },
}, compatibilityMode: HfCompatibilityMode.huggingFace);

void main() {
  test('different pairs containing NUL cannot collide', () {
    final t = _load(
      [
        ['a', '\x00'],
        ['a\x00', 'b'],
        ['\x00', 'b'],
      ],
      {
        'vocab': {
          '<unk>': 0,
          'a': 1,
          'b': 2,
          '\x00': 3,
          'a\x00': 4,
          '\x00b': 5,
          'a\x00b': 6,
        },
      },
    );
    expect(t.encode('a\x00b').ids, [6]);
    expect(t.encode('a\x00\x00b').ids, [4, 5]);
  });
  test('ByteFallback decoder does not enable BPE encoding', () {
    final t = HuggingFaceTokenizerLoader.fromMap({
      'decoder': {'type': 'ByteFallback'},
      'model': {
        'type': 'BPE',
        'unk_token': '<unk>',
        'vocab': {'<unk>': 0, '<0xC3>': 1, '<0xA9>': 2},
        'merges': [],
      },
    }, compatibilityMode: HfCompatibilityMode.huggingFace);
    expect(t.encode('é').ids, [0]);
  });
  test('ordered eligibility and independent ranks for identical outputs', () {
    for (final (input, merges, expected) in [
      ('ab', <String>[], [1, 2]),
      ('ab', ['a b'], [3]),
      ('abc', ['a b', 'b c', 'a bc'], [3, 4]),
      ('abcd', ['a b', 'ab c', 'c d', 'b c', 'a bc'], [6, 7]),
      ('abcd', ['a b', 'ab c', 'c d', 'b c'], [6, 7]),
      ('abc', ['a b', 'b c', 'a b'], [1, 5]),
    ]) {
      final t = _load(merges);
      expect(t.encode(input).ids, expected);
      expect(
        TokenizerJsonLoader.fromJsonString(t.toJson()).encode(input).ids,
        expected,
      );
    }
  });

  test(
    '3840 encodings across both merge syntaxes, snapshots and two workers',
    () async {
      const pairs = ['a b', 'b c', 'ab c', 'a bc'];
      var level = [''];
      final inputs = <String>[];
      for (var n = 1; n <= 4; n++) {
        level = [
          for (final prefix in level)
            for (final c in ['a', 'b', 'c']) prefix + c,
        ];
        inputs.addAll(level);
      }
      expect(inputs, hasLength(120));
      for (var mask = 0; mask < 16; mask++) {
        final rules = [
          for (var i = 0; i < 4; i++)
            if (mask & (1 << i) != 0) pairs[i],
        ];
        for (final legacy in [true, false]) {
          final t = _load(
            legacy ? rules : rules.map((r) => r.split(' ')).toList(),
          );
          final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
          final batch = await restored.encodeBatchParallel(
            inputs,
            numWorkers: 2,
            addSpecialTokens: false,
          );
          final optimized = BpeAlgorithmOptimized(vocab: t.vocab);
          for (final (i, input) in inputs.indexed) {
            // For this topologically ordered corpus no rule can create a
            // higher-priority match. Apply each rule left to right in one pass.
            final tokens = input.split('');
            for (final rule in rules) {
              for (var j = 0; j + 1 < tokens.length; j++) {
                if ('${tokens[j]} ${tokens[j + 1]}' == rule) {
                  tokens[j] += tokens.removeAt(j + 1);
                }
              }
            }
            final ids = tokens.map(_pieces.indexOf).toList();
            var pos = 0;
            final offsets = [
              for (final token in tokens) (pos, pos += token.length),
            ];
            final spans = <(int, int)>[];
            expect(
              optimized.tokenize(input, emit: (_, a, b) => spans.add((a, b))),
              ids,
            );
            expect(spans, offsets);
            for (final e in [
              t.encode(input),
              restored.encode(input),
              batch[i],
            ]) {
              expect(e.ids, ids, reason: '$input $rules');
              expect(e.offsets, offsets);
              expect(e.attentionMask, List.filled(ids.length, 1));
              expect(e.specialTokensMask, List.filled(ids.length, 0));
              expect(e.typeIds, List.filled(ids.length, 0));
            }
          }
        }
      }
    },
    timeout: const Timeout(Duration(minutes: 2)),
  );

  test('ignore_merges operates on a complete match and otherwise runs BPE', () {
    final t = _load(['a b'], {'ignore_merges': true});
    expect(t.encode('abc').ids, [6]);
    expect(t.encode('abcd').ids, [3, 4, 7]);
    expect(_load([], {'unk_token': null}).encode('ax').ids, [1]);
  });

  test('unknown and byte IDs participate in ranked merges', () {
    for (final (input, pieces, pair, expected) in [
      ('xxa', ['<unk>', 'a', '<unk>a'], '<unk> a', 2),
      ('é', ['<unk>', '<0xC3>', '<0xA9>', '<0xC3><0xA9>'], '<0xC3> <0xA9>', 3),
    ]) {
      final t = _load(
        [pair],
        {
          'vocab': {for (final (id, p) in pieces.indexed) p: id},
          'byte_fallback': true,
          'fuse_unk': true,
        },
      );
      final e = t.encode(input);
      expect(e.ids, [expected]);
      expect(e.offsets, [(0, input.length)]);
    }
  });

  test('invalid rules and unsupported options fail at load', () {
    for (final pair in [
      'a',
      'a b c',
      'a d',
      'z b',
      ['a'],
      ['a', 'b', 'c'],
    ]) {
      expect(() => _load([pair]), throwsFormatException);
    }
    for (final opts in [
      {'dropout': 0.1},
      {'end_of_word_suffix': 'z'},
      {'continuing_subword_prefix': '##'},
      {
        'vocab': {'<unk>': 0, 'a': 100},
      },
      {
        'vocab': {'<unk>': 0, 'a': 0},
      },
    ]) {
      expect(() => _load([], opts), throwsFormatException);
    }
    expect(
      _load(
        ['#version: 0.2', 'a b'],
        {
          'dropout': 0.0,
          'end_of_word_suffix': '',
          'continuing_subword_prefix': '',
        },
      ).encode('ab').ids,
      [3],
    );
  });

  test('missing table cannot silently enable vocabulary merging', () {
    final data = jsonDecode(_load([]).toJson()) as Map<String, dynamic>;
    expect(data['version'], '1.2');
    expect(data['vocab'], isNot(contains('scores')));
    expect(data['hf_merges'], isEmpty);
    for (final invalid in [
      null,
      [1],
      [1, 2, 5],
      [1, 2, 99],
    ]) {
      data['hf_merges'] = invalid;
      expect(
        () => TokenizerJsonLoader.fromJsonString(jsonEncode(data)),
        throwsFormatException,
      );
    }
    data.remove('hf_merges');
    expect(
      () => TokenizerJsonLoader.fromJsonString(jsonEncode(data)),
      throwsFormatException,
    );
  });

  final file = File(
    '.dart_tool/fixtures/91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc',
  );
  test('Gemma 4 dfsonic preserves both pieces', () {
    final t = HuggingFaceTokenizerLoader.fromJsonFileSync(
      file.path,
      compatibilityMode: HfCompatibilityMode.huggingFace,
    );
    final e = t.encode('dfsonic', addSpecialTokens: false);
    expect(e.ids, [3405, 60532]);
    expect(e.offsets, [(0, 2), (2, 7)]);
  }, skip: !file.existsSync());
}
