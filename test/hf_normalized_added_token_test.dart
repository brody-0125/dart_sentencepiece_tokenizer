import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

import 'precompiled_charsmap_builder.dart';

typedef _Op = Map<String, dynamic>;
const _compat = HfPrecompiledMode.compatible;

_Op _replace(String pattern, [String content = '']) => {
  'type': 'Replace',
  'pattern': {'Regex': pattern},
  'content': content,
};

SentencePieceTokenizer _model(
  HfPrecompiledMode mode,
  List<_Op> ops, {
  bool unigram = false,
  bool baseX = false,
  String token = 'X',
  bool strip = false,
  bool single = false,
}) {
  final pieces = ['<unk>', 'A', 'B', '🫠', if (baseX) 'X'];
  return HuggingFaceTokenizerLoader.fromMap({
    'model': unigram
        ? {
            'type': 'Unigram',
            'unk_id': 0,
            'vocab': [
              for (final s in pieces) [s, -1.0],
            ],
          }
        : {
            'type': 'BPE',
            'unk_token': '<unk>',
            'merges': <String>[],
            'vocab': {for (final (i, s) in pieces.indexed) s: i},
          },
    'normalizer': {
      'type': 'Sequence',
      'normalizers': [
        {
          'type': 'Precompiled',
          'precompiled_charsmap': base64Encode(
            buildPrecompiledCharsmapBlob({
              'e\u0301': 'é',
              'Ａ': 'A',
              '\x01': '',
            }),
          ),
        },
        ...ops,
      ],
    },
    'added_tokens': [
      {
        'id': 4,
        'content': token,
        'normalized': true,
        'lstrip': strip,
        'rstrip': strip,
        'single_word': single,
      },
      {'id': 5, 'content': '<X>', 'normalized': false, 'special': true},
    ],
  }, precompiledMode: mode);
}

void _check(
  SentencePieceTokenizer t,
  String input,
  List<int> ids,
  List<(int, int)> offsets,
) {
  for (final m in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
    final e = m.encode(input, addSpecialTokens: false);
    expect(e.ids, ids, reason: input);
    expect(e.offsets, offsets, reason: input);
  }
}

void main() {
  test(
    'default prefix filtering retains expansions, deletions and longer trie hits',
    () {
      final map = {
        'type': 'Precompiled',
        'precompiled_charsmap': base64Encode(
          buildPrecompiledCharsmapBlob({
            'AB': 'X',
            'ABX': 'C',
            'Ｃ': 'X',
            '㍍': 'XY',
            'Ｂ': '',
            '\r': ' ',
            '\n': ' ',
          }),
        ),
      };
      final t = _model(_compat, [map, _replace(' {2,}', ' ')]);
      // Two precompiled maps intentionally force the conservative path.
      expect(t.encode('ABX').ids.first, 4);
      final direct = HuggingFaceTokenizerLoader.fromMap({
        'model': {
          'type': 'BPE',
          'vocab': {'<unk>': 0, 'Y': 1},
          'merges': <String>[],
          'unk_token': '<unk>',
        },
        'normalizer': {
          'type': 'Sequence',
          'normalizers': [map, _replace(' {2,}', ' ')],
        },
        'added_tokens': [
          {'id': 2, 'content': 'X', 'normalized': true},
        ],
      });
      for (final input in ['AB', 'Ｃ', 'ＢX', '㍍', 'ABX']) {
        expect(direct.encode(input).ids.first, 2, reason: input);
      }
      expect(direct.encode('Y🫠X').ids, [1, 0, 2]);
    },
  );

  for (final mode in HfPrecompiledMode.values) {
    group(mode.name, () {
      test('projects added matches through edits and raw boundaries', () {
        final t = _model(mode, [_replace('A')]);
        _check(t, '🫠AX<X>AX', [3, 4, 5, 4], [(0, 1), (2, 3), (3, 6), (7, 8)]);
        _check(t, 'A' * 40 + 'X', [4], [(40, 41)]);
        _check(_model(mode, [_replace('AB', 'X')]), 'AB', [4], [(1, 2)]);
        _check(_model(mode, [], token: 'é'), 'e\u0301', [4], [(0, 1)]);
        _check(
          _model(mode, []),
          '\x01X',
          [4],
          [mode == HfPrecompiledMode.tokenizers0233 ? (0, 1) : (1, 2)],
        );
      });
      test('keeps split decisions separate from source offsets', () {
        final t = _model(mode, [_replace('^A')]);
        if (mode == _compat) {
          _check(t, 'BAX', [2, 4], [(0, 1), (2, 3)]);
        } else {
          _check(t, 'BAX', [2, 1, 4], [(0, 1), (1, 2), (2, 3)]);
          _check(t, 'XAX', [4, 1, 4], [(0, 1), (1, 2), (2, 3)]);
          _check(
            _model(mode, [_replace(r'A$')]),
            'AX',
            [1, 4],
            [(0, 1), (1, 2)],
          );
          _check(
            _model(mode, [_replace('A')], strip: true),
            ' AXA ',
            [4],
            [(0, 5)],
          );
        }
      });
      if (mode == _compat) return;
      test('checks Unicode word boundaries before consuming whitespace', () {
        final t = _model(mode, [], single: true, strip: true);
        _check(t, '🫠X B', [3, 4, 2], [(0, 1), (1, 3), (3, 4)]);
        _check(t, 'X🫠', [4, 3], [(0, 1), (1, 2)]);
        _check(t, '한X', [0, 0], [(0, 1), (1, 2)]);
      });
      for (final unigram in [false, true]) {
        test(
          'unmatched spelling respects base vocabulary (unigram=$unigram)',
          () {
            const prefix = {'type': 'Prepend', 'prepend': 'B'};
            final t = _model(mode, [prefix], unigram: unigram);
            _check(t, 'AX', [2, 1, 0], [(0, 1), (0, 1), (1, 2)]);
            _check(t, 'BX', [2, 4], [(0, 1), (0, 2)]);
            _check(
              _model(mode, [prefix], unigram: unigram, baseX: true),
              'AX',
              [2, 1, 4],
              [(0, 1), (0, 1), (1, 2)],
            );
            _check(
              _model(mode, [], unigram: unigram, single: true),
              'AX',
              [1, 0],
              [(0, 1), (1, 2)],
            );
          },
        );
      }
      test('independent rune oracle for every input of length 0 through 5', () {
        final t = _model(mode, [_replace('A'), _replace('B', 'XB')]);
        var checked = 0;
        void visit(String input) {
          final spans = <(int, int)>[];
          final ids = <int>[];
          for (final (i, rune) in input.runes.indexed) {
            if (rune == 65) continue;
            if (rune == 66) {
              ids.add(4);
              spans.add((i, i + 1));
            }
            ids.add(
              rune == 66
                  ? 2
                  : rune == 88
                  ? 4
                  : 3,
            );
            spans.add((i, i + 1));
          }
          final e = t.encode(input, addSpecialTokens: false);
          expect(e.ids, ids, reason: input);
          expect(e.offsets, spans, reason: input);
          checked++;
          if (input.runes.length < 5) {
            for (final s in ['A', 'B', '🫠', 'X']) {
              visit(input + s);
            }
          }
        }

        visit('');
        expect(checked, 1365);
      });
    });
  }
}
