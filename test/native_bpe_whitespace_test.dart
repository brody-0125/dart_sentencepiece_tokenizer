import 'dart:convert';
import 'dart:typed_data';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm_optimized.dart';
import 'package:test/test.dart';

import 'precompiled_charsmap_builder.dart';

List<int> _field(int tag, List<int> bytes) {
  var length = bytes.length;
  final header = [tag];
  while (length >= 128) {
    header.add((length & 127) | 128);
    length >>= 7;
  }
  return [...header, length, ...bytes];
}

// Recreate the merge ranks from #68 without shipping a full NFKC table.
// Only the mappings exercised below are needed.
SentencePieceTokenizer _model(
  String name, {
  bool suffix = false,
  String? flags,
}) {
  final symbols = name == 'udspace';
  final ranks = switch (name) {
    'dummy' =>
      'he ▁t ▁the az br ck do er fo ju ld ll mp or ov ow qu ▁l ▁w azy dog fox ick llo mps own ▁br ▁he ▁ju ▁ov',
    'collapse' =>
      'he the az br ck do er fo ju ld ll mp or ov ow qu ▁l ▁w azy dog fox ick llo mps own ▁br ▁ov ▁qu orld ▁dog',
    _ =>
      'he ▁t ▁the az br ck do er fo ju ld ll mp or ov ow qu ▁l ▁w azy dog fox ick llo mps own ▁br ▁he ▁ju',
  };
  final words = [
    '<unk>',
    '<s>',
    '</s>',
    if (symbols) '  ',
    ...ranks.split(' '),
    ...'▁oelhrdtuwabcfgijkmnpqsvxyz'.split(''),
    ' ',
    if (symbols) '\u0301',
  ];
  final bits =
      flags ??
      switch (name) {
        'dummy' => '101',
        'collapse' => '011',
        _ => '111',
      };
  return SentencePieceTokenizer.fromBytes([
    for (final (i, word) in words.indexed)
      ..._field(10, [
        ..._field(10, utf8.encode(word)),
        21,
        ...(ByteData(
          4,
        )..setFloat32(0, -i.toDouble(), Endian.little)).buffer.asUint8List(),
        24,
        i == 0
            ? 2
            : i < 3
            ? 3
            : word == '  ' || word == '\u0301'
            ? 4
            : 1,
      ]),
    ..._field(18, [
      24,
      2,
      32,
      words.length,
      if (suffix) ...[0xc0, 1, 1],
    ]),
    ..._field(26, [
      if (symbols)
        ..._field(
          18,
          buildPrecompiledCharsmapBlob({
            '\t': ' ',
            'Ａ': 'A',
            'ﬁ': 'fi',
            'e\u0301': 'é',
            '\u0001': '',
          }),
        ),
      for (final (i, b) in bits.split('').indexed) ...[
        (i + 3) << 3,
        int.parse(b),
      ],
    ]),
  ]);
}

void main() {
  for (final suffix in [false, true]) {
    for (var i = 0; i < 8; i++) {
      final flags = i.toRadixString(2).padLeft(3, '0');
      test('BPE suffix=$suffix with whitespace flags $flags', () {
        final t = _model('dummy', flags: flags, suffix: suffix);
        final dummy = flags[0] == '1';
        final fold = flags[1] == '1';
        final space = flags[2] == '1' ? '▁' : ' ';
        final content = fold ? 'a' : '${space}a$space';
        final expected = !dummy
            ? content
            : suffix
            ? '$content$space'
            : '$space$content';
        final lo = fold ? 1 : 0;
        final hi = fold ? 2 : 3;
        for (final tk in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
          expect(tk.normalizer.normalize(' a '), expected);
          final e = tk.encode(' a ');
          expect(e.ids, expected.split('').map(tk.vocab.pieceToId));
          expect(e.offsets, [
            if (dummy && !suffix) (lo, lo),
            if (!fold) (0, 1),
            (1, 2),
            if (!fold) (2, 3),
            if (dummy && suffix) (hi, hi),
          ]);
          expect(tk.encode('').ids, isEmpty);
          if (fold) expect(tk.encode('  ').ids, isEmpty);
        }
      });
    }
  }
  test('suffix follows trimming and survives worker reconstruction', () async {
    final t = _model('udspace', suffix: true);
    expect(t.normalizer.normalize('a  '), 'a▁');
    expect(t.encode('a  ').offsets, [(0, 1), (1, 1)]);
    expect(t.encode('\u0001').offsets, [(1, 1)]);
    expect(t.encode('  ').offsets, [(2, 2)]);
    final batch = await t.encodeBatchParallel(
      List.filled(8, 'a  '),
      numWorkers: 2,
    );
    for (final e in batch) {
      expect(e.ids, t.encode('a  ').ids);
      expect(e.offsets, [(0, 1), (1, 1)]);
    }
  });
  test('a charsmap match may consume a later user-defined mark', () {
    final t = _model('udspace');
    for (final tk in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
      expect(tk.normalizer.normalize('e\u0301'), '▁é');
      expect(tk.encode('e\u0301').offsets, [(0, 0), (0, 2)]);
      expect(tk.normalizer.normalize('\u0301'), '▁\u0301');
    }
  });
  // sentencepiece 0.2.1 encode_as_immutable_proto, original rune offsets.
  for (final (name, input, text, ids, offsets) in [
    ('dummy', ' hello', '▁▁hello', [33, 30, 26], [(0, 0), (0, 3), (3, 6)]),
    (
      'collapse',
      'hello\tworld',
      'hello\tworld',
      [3, 25, 0, 42, 31],
      [(0, 2), (2, 5), (5, 6), (6, 7), (7, 11)],
    ),
    (
      'udspace',
      'hello  world',
      '▁hello▁▁world',
      [31, 27, 33, 22, 17, 14],
      [(0, 2), (2, 5), (5, 5), (5, 8), (8, 10), (10, 12)],
    ),
  ]) {
    test('#68 $name preserves IDs and source offsets', () async {
      final source = _model(name);
      for (final t in [
        source,
        TokenizerJsonLoader.fromJsonString(source.toJson()),
      ]) {
        expect(t.normalizer.normalize(input), text);
        expect(BpeAlgorithmOptimized(vocab: t.vocab).tokenize(text), ids);
        for (final e in [
          t.encode(input),
          ...await t.encodeBatchParallel(List.filled(8, input), numWorkers: 2),
        ]) {
          expect(e.ids, ids);
          expect(e.offsets, offsets);
        }
      }
    });
  }
  test('native BPE folds ASCII spaces after mapping, across units only', () {
    final t = _model('udspace');
    for (var i = 2; i <= 5; i++) {
      final input = 'hello${' ' * i}world';
      expect(t.normalizer.normalize(input), '▁hello▁▁world');
      expect(t.encode(input).offsets[3], (5, 6 + i));
    }
    expect(t.normalizer.normalize('hello\t\tworld'), '▁hello▁world');
    expect(t.normalizer.normalize('  hello  '), '▁hello');
    expect(t.encode('  hello  ').offsets, [(0, 4), (4, 7)]);
    expect(t.encode('ﬁ').offsets, [(0, 0), (0, 0), (0, 1)]);
    expect(t.normalizer.normalize('  '), '');
    expect(_model('dummy').normalizer.normalize(' '), '▁▁');
    expect(
      _model('collapse').normalizer.normalize('a\r\n\u00a0\u3000b'),
      'a\r\n\u00a0\u3000b',
    );
  });
  test('unknown whitespace runs keep their full source range', () {
    final t = _model('collapse');
    for (final gap in ['\r\n', '\t\t', '😀\t']) {
      final x = 'hello${gap}world';
      final e = t.encode(x);
      expect(e.ids, [3, 25, 0, 42, 31]);
      expect(e.offsets, [(0, 2), (2, 5), (5, 7), (7, 8), (8, 12)]);
      expect(BpeAlgorithmOptimized(vocab: t.vocab).tokenize(x), e.ids);
    }
    expect(t.encode('<unk>').offsets.first, (0, 1));
  });
  test('worker and JSON preserve the original CRLF span', () async {
    final t = TokenizerJsonLoader.fromJsonString(_model('collapse').toJson());
    final batch = await t.encodeBatchParallel(
      List.filled(8, 'hello\r\nworld'),
      numWorkers: 2,
    );
    for (final e in batch) {
      expect(e.ids, [3, 25, 0, 42, 31]);
      expect(e.offsets[2], (5, 7));
    }
  });
  test('snapshots without BPE provenance keep legacy behavior', () {
    final json = jsonDecode(_model('dummy').toJson()) as Map<String, dynamic>;
    expect(json.remove('native_bpe'), true);
    expect(
      TokenizerJsonLoader.fromJsonString(jsonEncode(json)).encode(' hello').ids,
      [30, 26],
    );
    final legacy =
        jsonDecode(_model('collapse').toJson()) as Map<String, dynamic>;
    legacy.remove('native_bpe');
    final t = TokenizerJsonLoader.fromJsonString(jsonEncode(legacy));
    expect(t.normalizer.normalize('hello\tworld'), 'hello▁world');
    expect(t.encode('😀😀').ids, [0, 0]);
    for (final value in [true, 'true']) {
      json['treat_whitespace_as_suffix'] = value;
      expect(
        () => TokenizerJsonLoader.fromJsonString(jsonEncode(json)),
        throwsFormatException,
      );
    }
    json.remove('treat_whitespace_as_suffix');
    json['native_bpe'] = 'true';
    expect(
      () => TokenizerJsonLoader.fromJsonString(jsonEncode(json)),
      throwsFormatException,
    );
  });
}
