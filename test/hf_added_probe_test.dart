import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

import 'precompiled_charsmap_builder.dart';

typedef _Rule = Map<String, dynamic>;

SentencePieceTokenizer _tokenizer(
  List<_Rule> rules, {
  List<_Rule> ops = const [],
  HfCompatibilityMode mode = HfCompatibilityMode.dartDefault,
}) => HuggingFaceTokenizerLoader.fromMap({
  'model': {
    'type': 'BPE',
    'unk_token': '<unk>',
    'merges': <String>[],
    'vocab': {'<unk>': 0, 'C': 1, 'D': 2, '▁': 3},
  },
  'normalizer': {'type': 'Sequence', 'normalizers': ops},
  'added_tokens': [
    for (final (i, rule) in rules.indexed)
      {'id': 4 + i, 'normalized': false, ...rule},
  ],
}, compatibilityMode: mode);

const _prefix = {'type': 'Prepend', 'prepend': '▁'};
const _escape = {
  'type': 'Replace',
  'pattern': {'String': ' '},
  'content': '▁',
};

void main() {
  test('flag-only normalized probes agree with exhaustive raw prefixes', () {
    for (final ops in <List<_Rule>>[
      [],
      [_prefix],
      [_escape],
      [_prefix, _escape],
    ]) {
      for (final token in ['A', ' A', 'A B', '\tA', '🫠', ' ']) {
        final t = _tokenizer([
          {'content': token, 'normalized': true},
        ], ops: ops);
        final expected = t.normalizer.normalize(token);
        for (final left in ['', ' ', '\t', '\u00a0', '▁', '🫠']) {
          for (final right in ['A', ' A', 'A B', '▁A', '🫠', 'B']) {
            final text = left + right;
            final chars = text.runes.toList();
            final spans = <(int, int)>[];
            for (var i = 0; i < chars.length;) {
              var next = i + 1;
              for (var j = i + 1; j <= chars.length; j++) {
                if (t.normalizer.normalize(String.fromCharCodes(chars, i, j)) ==
                    expected) {
                  spans.add((i, j));
                  next = j;
                  break;
                }
              }
              i = next;
            }
            final e = t.encode(text, addSpecialTokens: false);
            expect(
              [
                for (final (i, id) in e.ids.indexed)
                  // A dummy space may share the ID but consumes no input.
                  if (id == 4 && e.offsets[i].$1 < e.offsets[i].$2)
                    e.offsets[i],
              ],
              spans,
              reason: '$ops / "$token" / "$text"',
            );
          }
        }
      }
    }
  });

  for (final mode in HfCompatibilityMode.values) {
    test(
      '${mode.name} selects literal and stripped candidates across buckets',
      () {
        const literal = {'content': ' X'};
        const strip = {'content': 'X', 'lstrip': true};
        for (final reverse in [false, true]) {
          final t = _tokenizer([
            if (reverse) ...[strip, literal] else ...[literal, strip],
            {'content': '🫠'},
            {'content': '🫠X'},
            {'content': 'AX'},
          ], mode: mode);
          for (final model in [
            t,
            TokenizerJsonLoader.fromJsonString(t.toJson()),
          ]) {
            final e = model.encode(' X🫠XAX', addSpecialTokens: false);
            // Python tokenizers 0.23.3 picks the literal ' X' before
            // applying lstrip. The default compares stripped extents and
            // breaks equal-length ties by declaration order.
            final hf = mode == HfCompatibilityMode.huggingFace;
            final literalId = reverse ? 5 : 4;
            final stripId = reverse ? 4 : 5;
            expect(e.ids, [hf ? literalId : 4, 7, 8]);
            expect(e.offsets, [(0, 2), (2, 4), (4, 6)]);
            final spaces = model.encode('   X', addSpecialTokens: false);
            expect(spaces.ids, hf ? [0, 0, literalId] : [stripId]);
            expect(spaces.offsets, hf ? [(0, 1), (1, 2), (2, 4)] : [(0, 4)]);
            expect(model.encode('X', addSpecialTokens: false).ids, [stripId]);
          }
        }
      },
    );

    test('${mode.name} bounds fallback replication without dropping rules', () {
      final t = _tokenizer([
        for (final c in ['A', 'B', 'E', 'F']) {'content': c},
        for (final c in ['X', 'Y', 'Z']) {'content': c, 'lstrip': true},
      ], mode: mode);
      expect(t.encode('A  XB  Z', addSpecialTokens: false).ids, [4, 8, 5, 10]);
    });
  }

  test('a longer trie hit must not shadow a shorter normalized match', () {
    final t = _tokenizer(
      [
        {'content': '<x', 'normalized': true},
        {'content': ' y', 'normalized': true},
      ],
      ops: [
        {
          'type': 'Precompiled',
          'precompiled_charsmap': base64Encode(
            buildPrecompiledCharsmapBlob({
              'Q': '<',
              '＜': '<',
              'p': 'x',
              'pq': 'z',
              'R': '<x',
              'S': '  y',
              '\x01': '',
            }),
          ),
        },
        {
          'type': 'Replace',
          'pattern': {'Regex': ' +'},
          'content': ' ',
        },
      ],
    );
    for (final text in ['<pq', 'Qpq', '＜pq', 'R', '\x01＜x', '<\x01x']) {
      expect(
        t.encode(text, addSpecialTokens: false).ids.first,
        4,
        reason: text,
      );
    }
    expect(t.encode('S', addSpecialTokens: false).ids, [5]);
    expect(t.encode('<\x01z', addSpecialTokens: false).ids, isNot(contains(4)));
    expect(t.encode('\x01' * 8, addSpecialTokens: false).ids, isEmpty);
  });
}
