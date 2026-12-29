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
}
