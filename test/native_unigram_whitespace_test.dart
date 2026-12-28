import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

List<int> _field(int tag, List<int> bytes) => [tag, bytes.length, ...bytes];

SentencePieceTokenizer _model(String flags, {bool bpe = false}) {
  const words = ['<unk>', '<s>', '</s>', 'a', 'b', '▁', ' ', 's', 'u'];
  return SentencePieceTokenizer.fromBytes([
    for (final (i, word) in words.indexed)
      ..._field(10, [
        ..._field(10, utf8.encode(word)),
        24,
        i == 0
            ? 2
            : i < 3
            ? 3
            : 1,
      ]),
    ..._field(18, [24, bpe ? 2 : 1, 32, words.length]),
    ..._field(26, [
      ..._field(10, utf8.encode('identity')),
      for (final (i, flag) in flags.split('').indexed) ...[
        (i + 3) << 3,
        int.parse(flag),
      ],
    ]),
  ]);
}

void main() {
  // Python SentencePiece 0.2.3, identity charsmap. Bits in protobuf order:
  // add_dummy_prefix, remove_extra_whitespaces, escape_whitespaces.
  const cases = <String, (String, List<int>, List<(int, int)>)>{
    '000': (' 中中▁▁', [6, 0, 5, 5], [(0, 1), (1, 3), (3, 4), (4, 5)]),
    '001': ('▁中中▁▁', [5, 0, 5, 5], [(0, 1), (1, 3), (3, 4), (4, 5)]),
    '010': ('中中▁▁', [0, 5, 5], [(1, 3), (3, 4), (4, 5)]),
    '011': ('中中', [0], [(1, 3)]),
    '100': (
      '  中中▁▁',
      [6, 6, 0, 5, 5],
      [(0, 0), (0, 1), (1, 3), (3, 4), (4, 5)],
    ),
    '101': (
      '▁▁中中▁▁',
      [5, 5, 0, 5, 5],
      [(0, 0), (0, 1), (1, 3), (3, 4), (4, 5)],
    ),
    '110': (' 中中▁▁', [6, 0, 5, 5], [(1, 1), (1, 3), (3, 4), (4, 5)]),
    '111': ('▁中中', [5, 0], [(1, 1), (1, 3)]),
  };
  for (final entry in cases.entries) {
    test('native Unigram whitespace ${entry.key}', () async {
      final native = _model(entry.key);
      final (text, ids, spans) = entry.value;
      const input = ' 中中▁▁';
      for (final t in [
        native,
        TokenizerJsonLoader.fromJsonString(native.toJson()),
      ]) {
        expect(t.normalizer.normalize(input), text);
        for (final e in [
          t.encode(input, addSpecialTokens: false),
          ...await t.encodeBatchParallel(
            List.filled(8, input),
            numWorkers: 2,
            addSpecialTokens: false,
          ),
        ]) {
          expect(e.ids, ids);
          expect(e.offsets, spans);
        }
      }
    });
  }
  test('legacy Unigram alignment API preserves text and rune spans', () {
    for (final flags in cases.keys) {
      final native = _model(flags);
      for (final t in [
        native,
        TokenizerJsonLoader.fromJsonString(native.toJson()),
      ]) {
        final (String, List<(int, int)?>) Function(String) legacy =
            t.normalizer.normalizeUnigramWithAlignment;
        for (final input in ['', '  ', ' 中中▁▁', ' a  😀\tb ']) {
          final (text, spans) = legacy(input);
          final (expected, offsets) = t.normalizer.normalizeWithAlignment(
            input,
          );
          expect(text, expected, reason: flags);
          expect(spans, offsets, reason: flags);
        }
      }
    }
  });
  test('identity folds only U+0020 after the native Unigram charsmap', () {
    for (final flags in cases.keys) {
      final t = _model(flags);
      final space = flags.endsWith('1') ? '▁' : ' ';
      final prefix = flags.startsWith('1') ? space : '';
      for (final ch in ['\t', '\n', '\r', '\u00a0', '\u2009', '\u3000']) {
        final input = '$ch中$ch中$ch';
        expect(t.normalizer.normalize(input), '$prefix$input', reason: flags);
        final e = t.encode(input, addSpecialTokens: false);
        expect(e.ids, [if (prefix.isNotEmpty) space == '▁' ? 5 : 6, 0]);
        expect(e.offsets, [if (prefix.isNotEmpty) (0, 0), (0, 5)]);
      }
    }
  });
  test(
    'unmapped whitespace stays in the unknown run before a reserved label',
    () {
      final native = _model('111');
      for (final t in [
        native,
        TokenizerJsonLoader.fromJsonString(native.toJson()),
      ]) {
        for (final ch in ['\t', '\n', '\u00a0', '\u3000']) {
          final e = t.encode('中$ch<s>', addSpecialTokens: false);
          expect(e.ids, [5, 0, 7, 0]);
          expect(e.offsets, [(0, 0), (0, 3), (3, 4), (4, 5)]);
        }
        final separated = t.encode('中  <s>', addSpecialTokens: false);
        expect(separated.ids, [5, 0, 5, 0, 7, 0]);
        expect(separated.offsets, [
          (0, 0),
          (0, 1),
          (1, 3),
          (3, 4),
          (4, 5),
          (5, 6),
        ]);
      }
    },
  );
  test('native Unigram keeps real leading spaces and a distinct dummy', () {
    final t = _model('101');
    final e = t.encode(' 中中', addSpecialTokens: false);
    expect(e.ids, [5, 5, 0]);
    expect(e.offsets, [(0, 0), (0, 1), (1, 3)]);
    expect(t.normalizer.normalize('  '), '▁▁▁');
    expect(t.normalizer.normalize(''), '');
  });
  test('native Unigram trims only the escaped suffix and its spans', () {
    final t = _model('111');
    final e = t.encode('中<s>▁', addSpecialTokens: false);
    expect(e.ids, [5, 0, 7, 0]);
    expect(e.offsets, [(0, 0), (0, 2), (2, 3), (3, 4)]);
    expect(t.encode('▁▁', addSpecialTokens: false).ids, isEmpty);
    expect(t.normalizer.normalize('a▁ b'), '▁a▁▁b');
    expect(t.normalizer.normalize('a▁ '), '▁a');
  });
  // The same whitespace flags on protobuf BPE now follow SentencePiece.
  for (final flags in cases.keys) {
    test('native BPE whitespace $flags', () {
      final bpe = _model(flags, bpe: true);
      final (text, ids, spans) = cases[flags]!;
      const input = ' 中中▁▁';
      expect(bpe.normalizer.normalize(input), text);
      final e = bpe.encode(input, addSpecialTokens: false);
      expect(e.ids, ids);
      expect(e.offsets, spans);
      expect(bpe.normalizer.normalize('a\tb'), endsWith('a\tb'));
    });
  }
  for (final type in ['Unigram', 'BPE']) {
    test('HF $type keeps existing space and marker handling', () {
      final hf = HuggingFaceTokenizerLoader.fromJsonString(
        jsonEncode({
          'model': {
            'type': type,
            if (type == 'Unigram') ...{
              'unk_id': 0,
              'vocab': [
                ['<unk>', 0],
                ['▁', -1],
                ['a', -1],
              ],
            } else ...{
              'unk_token': '<unk>',
              'vocab': {'<unk>': 0, '▁': 1, 'a': 2},
              'merges': [],
            },
          },
        }),
      );
      for (final t in [hf, TokenizerJsonLoader.fromJsonString(hf.toJson())]) {
        expect(t.normalizer.normalize(' a▁'), '▁a▁');
        expect(t.encode(' a▁', addSpecialTokens: false).ids, [1, 2, 1]);
      }
    });
  }
}
