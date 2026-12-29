import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

import 'precompiled_charsmap_builder.dart';

typedef _Op = Map<String, dynamic>;

final _map = <String, dynamic>{
  'type': 'Precompiled',
  'precompiled_charsmap': base64Encode(
    buildPrecompiledCharsmapBlob({
      'Ａ': 'A',
      'ﬃ': 'ffi',
      'e\u0301': 'é',
      '\x01': '',
    }),
  ),
};

_Op _replace(String pattern, [String content = '']) => {
  'type': 'Replace',
  'pattern': {'Regex': pattern},
  'content': content,
};

SentencePieceTokenizer _model(
  List<_Op> ops, {
  _Op? pre,
  bool added = false,
  OffsetPolicy policy = OffsetPolicy.original,
  HfCompatibilityMode mode = HfCompatibilityMode.dartDefault,
}) => HuggingFaceTokenizerLoader.fromMap(
  {
    'normalizer': {'type': 'Sequence', 'normalizers': ops},
    'pre_tokenizer': pre,
    if (added)
      'added_tokens': [
        {'id': 4, 'content': '<X>', 'normalized': false, 'special': true},
      ],
    'model': {
      'type': 'BPE',
      'unk_token': '<unk>',
      'vocab': {'A': 0, 'B': 1, '🫠': 2, '<unk>': 3},
      'merges': <String>[],
    },
  },
  compatibilityMode: mode,
  offsetPolicy: policy,
);

void main() {
  test('escaped punctuation loads directly and from 1.0 snapshots', () {
    for (final c in '- #:_!%,;a'.split('')) {
      final ops = [_map, _replace('\\$c', 'B')];
      final t = _model(ops);
      final old = jsonDecode(t.toJson()) as Map<String, dynamic>;
      old['version'] = '1.0';
      final restored = TokenizerJsonLoader.fromJsonString(jsonEncode(old));
      final input = 'A${c}A';
      for (final tokenizer in [t, restored]) {
        expect(tokenizer.encode(input).ids, [0, 1, 0]);
      }
      final hf = _model(ops, mode: HfCompatibilityMode.huggingFace);
      expect(hf.normalizer.normalize(input), c == 'a' ? 'AaA' : 'ABA');
    }
  });

  test('HF regex preserves escaped backslashes, ranges and bell', () {
    final t = _model([
      _replace(r'\\-', 'Y'),
      _replace(r'[A-C\-]', 'X'),
      _replace(r'\a', 'Z'),
    ], mode: HfCompatibilityMode.huggingFace);
    expect(t.normalizer.normalize('BC-\\-\x07'), 'XXXYZ');
  });

  test('HF word, digit and escaped character classes are Unicode aware', () {
    for (final (pattern, input, expected) in [
      (r'\w+', '한́_١!', 'B!'),
      (r'[\w.]', '한. A', 'BB B'),
      (r'\W', '한 ١', '한B١'),
      (r'\d', '한١９', '한BB'),
      (r'\D', '한١９', 'B١９'),
      (r'[\^$]', r'A^$B', 'ABBB'),
      (r'\\w', r'\w한', 'B한'),
      (r'^', 'A\nB\n', 'BA\nBB\n'),
      (r'$', 'A\nB\n', 'AB\nBB\nB'),
      (r'^', 'A\rB\u2028C', 'BA\rB\u2028C'),
      (r'A*', 'AB', 'BBB'),
      (r'A?', 'AA', 'BB'),
    ]) {
      final t = _model([
        _replace(pattern, 'B'),
      ], mode: HfCompatibilityMode.huggingFace);
      for (final tokenizer in [
        t,
        TokenizerJsonLoader.fromJsonString(t.toJson()),
      ]) {
        expect(
          tokenizer.normalizer.normalize(input),
          expected,
          reason: pattern,
        );
        final (text, spans) = tokenizer.normalizer.normalizeWithAlignment(
          input,
        );
        expect(text, expected, reason: pattern);
        expect(spans.length, text.runes.length, reason: pattern);
      }
    }
  });

  // Independent goldens for the surviving rune indices in issue #78.
  const inputs = ['AA', '🫠AA', 'BAAB', 'A🫠A', 'A', ''];
  const survivors = <String, List<List<int>>>{
    '^A': [
      [1],
      [0, 1, 2],
      [0, 1, 2, 3],
      [1, 2],
      [],
      [],
    ],
    r'A$': [
      [0],
      [0, 1],
      [0, 1, 2, 3],
      [0, 1],
      [],
      [],
    ],
    '^🫠A': [
      [0, 1],
      [2],
      [0, 1, 2, 3],
      [0, 1, 2],
      [0],
      [],
    ],
    'A': [
      [],
      [0],
      [0, 3],
      [1],
      [],
      [],
    ],
    'B': [
      [0, 1],
      [0, 1, 2],
      [1, 2],
      [0, 1, 2],
      [0],
      [],
    ],
  };
  for (final rule in survivors.keys) {
    test('ordered deletion $rule preserves surviving rune positions', () async {
      final t = _model([_map, _replace(rule)]);
      final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
      final batch = t.encodeBatch(inputs, addSpecialTokens: false);
      final workers = await t.encodeBatchParallel(
        // Repeat to exceed the eight-input isolate threshold.
        [...inputs, ...inputs],
        numWorkers: 2,
        addSpecialTokens: false,
      );
      for (final (i, text) in inputs.indexed) {
        final runes = text.runes.toList();
        final indices = survivors[rule]![i];
        final expected = String.fromCharCodes(indices.map((j) => runes[j]));
        final spans = [for (final j in indices) (j, j + 1)];
        expect(t.normalizer.normalize(text), expected);
        for (final e in [
          t.encode(text, addSpecialTokens: false),
          restored.encode(text, addSpecialTokens: false),
          batch[i],
          workers[i],
          workers[i + inputs.length],
        ]) {
          expect(e.ids, [
            for (final r in expected.runes) 'AB🫠'.runes.toList().indexOf(r),
          ], reason: text);
          expect(e.offsets, spans, reason: text);
        }
      }
    });
  }
  const prepend = {'type': 'Prepend', 'prepend': '🫠B'};
  void check(
    String name,
    List<_Op> ops,
    String input,
    String expected,
    List<(int, int)> spans, {
    HfCompatibilityMode mode = HfCompatibilityMode.dartDefault,
  }) {
    test(name, () {
      final t = _model(ops, mode: mode);
      for (final model in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
        final (text, alignment) = model.normalizer.normalizeWithAlignment(
          input,
        );
        expect(text, expected);
        expect(model.normalizer.normalize(input), text);
        expect(alignment, spans);
        expect(alignment, hasLength(text.runes.length));
        expect(model.encode(input, addSpecialTokens: false).offsets, spans);
      }
    });
  }

  check(
    'same final string can have different source positions',
    [_map, _replace('AB', 'AB')],
    'AB',
    'AB',
    [(1, 2), (1, 2)],
  );
  check(
    'replacement and expansion inherit the last matched source',
    [_map, _replace('🫠A', 'A🫠B')],
    'B🫠AB',
    'BA🫠BB',
    [(0, 1), (2, 3), (2, 3), (2, 3), (3, 4)],
  );
  check(
    'an HF regex dot consumes a complete supplementary rune',
    [_map, _replace('^.', 'B')],
    '🫠A',
    'BA',
    [(0, 1), (1, 2)],
    mode: HfCompatibilityMode.huggingFace,
  );
  check(
    'dartDefault dot consumes one UTF-16 unit per match',
    [_map, _replace('.', 'B')],
    '🫠A',
    'BBB',
    [(0, 1), (0, 1), (1, 2)],
  );
  check(
    'dartDefault keeps the unmatched half of a supplementary rune',
    [_map, _replace('^.', 'B')],
    '🫠A',
    'B\udee0A',
    [(0, 1), (0, 1), (1, 2)],
  );
  check(
    'dartDefault insertion between surrogate halves preserves both spans',
    [_map, _replace('A?', 'B')],
    '🫠A',
    'B\ud83eB\udee0BB',
    [(0, 0), (0, 1), (0, 1), (0, 1), (1, 2), (1, 2)],
  );
  check(
    'prepend anchors after deletion',
    [_map, _replace('^A'), prepend],
    'AB',
    '🫠BB',
    [(1, 2), (1, 2), (1, 2)],
  );
  check(
    'empty intermediate text stays empty',
    [_map, _replace('A'), prepend],
    'AA',
    '',
    [],
  );
  check(
    'zero-width matches use the preceding source or the initial boundary',
    [_map, _replace(r'^|(?=B)|$', 'A')],
    '🫠B',
    'A🫠ABA',
    [(0, 0), (0, 1), (0, 1), (1, 2), (1, 2)],
  );
  check(
    'precompiled contraction, expansion, deletion and suffix',
    [_map],
    'e\u0301ﬃ\x01Ａ🫠',
    'éffiA🫠',
    [(0, 1), (2, 3), (2, 3), (2, 3), (4, 5), (5, 6)],
  );
  check(
    'nested operations and multiple maps compose prior offsets',
    [
      _replace('A', 'ＡＢ'),
      {
        'type': 'Sequence',
        'normalizers': [_map, _replace('Ｂ'), _map],
      },
    ],
    '🫠AB',
    '🫠AB',
    [(0, 1), (1, 2), (2, 3)],
  );
  check(
    'literal punctuation and replacement-only sequences',
    [
      {
        'type': 'Replace',
        'pattern': {'String': '.'},
        'content': '',
      },
      _replace('B', 'AA'),
    ],
    '🫠.B',
    '🫠AA',
    [(0, 1), (2, 3), (2, 3)],
    mode: HfCompatibilityMode.huggingFace,
  );
  test('default preserves flag-only 1.4.4 behavior without Precompiled', () {
    const prependX = {'type': 'Prepend', 'prepend': 'B'};
    for (final op in [_replace('A', 'B'), prependX]) {
      final t = _model([op]);
      expect(t.encode('AB').ids, [0, 1]);
      expect(TokenizerJsonLoader.fromJsonString(t.toJson()).encode('AB').ids, [
        0,
        1,
      ]);
      final hf = _model([op], mode: HfCompatibilityMode.huggingFace);
      expect(hf.encode('AB').ids, op == prependX ? [1, 0, 1] : [1, 1]);
    }
  });
  check(
    'a deleted leading control leaves a gap in original rune positions',
    [_map],
    '\x01AB',
    'AB',
    [(1, 2), (2, 3)],
  );
  test('legacy Llama prefix reuses existing leading whitespace', () {
    final t = _model([
      {'type': 'Prepend', 'prepend': '▁'},
      {
        'type': 'Replace',
        'pattern': {'String': ' '},
        'content': '▁',
      },
    ]);
    for (final model in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
      expect(model.normalizer.normalize(' A'), '▁A');
      expect(model.encode(' A', addSpecialTokens: false).ids, [3, 0]);
    }
  });
  test('added-token segments keep their base after deletions', () {
    final t = _model([_map, _replace('A')], added: true);
    final e = t.encode('A🫠<X>AB', addSpecialTokens: false);
    expect(e.ids, [2, 4, 1]);
    expect(e.offsets, [(1, 2), (2, 5), (6, 7)]);
  });
  const first = {
    'type': 'Metaspace',
    'replacement': '▁',
    'prepend_scheme': 'first',
    'split': true,
  };
  test('Metaspace first survives raw splits, snapshots and workers', () async {
    final t = _model(
      [_replace('^A')],
      pre: {
        'type': 'Sequence',
        'pretokenizers': [
          {'type': 'WhitespaceSplit'},
          first,
        ],
      },
      added: true,
      mode: HfCompatibilityMode.huggingFace,
    );
    const cases = {
      'AB': [1],
      '<X>B': [4, 1],
      'B B': [3, 1, 1],
      ' B': [1],
      'B▁B': [3, 1, 3, 1],
      '▁B': [3, 1],
      'B<X>B': [3, 1, 4, 1],
      'B  B': [3, 1, 1],
      '<X>AB': [4, 1],
    };
    final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
    expect(t.encode('B▁B').wordIds, [0, 0, 1, 1]);
    for (final model in [t, restored]) {
      final batch = await model.encodeBatchParallel(
        cases.keys.toList(),
        numWorkers: 2,
      );
      for (final (i, text) in cases.keys.indexed) {
        expect(batch[i].ids, cases[text], reason: text);
        expect(model.encode(text).ids, cases[text], reason: text);
      }
    }
  });

  test('Metaspace first uses HF origins independently of returned offsets', () {
    for (final policy in OffsetPolicy.values) {
      final t = _model(
        [_map],
        pre: first,
        mode: HfCompatibilityMode.huggingFace,
        policy: policy,
      );
      final e = t.encode('\x01B');
      expect(e.ids, [3, 1]);
      final span = policy == OffsetPolicy.original ? (1, 2) : (0, 1);
      expect(e.offsets, [span, span]);
    }
  });

  test(
    'Metaspace first follows an expansion across normalized token splits',
    () {
      final t = HuggingFaceTokenizerLoader.fromMap({
        'normalizer': _replace('A', 'XB'),
        'pre_tokenizer': first,
        'added_tokens': [
          {'id': 3, 'content': 'X', 'normalized': true},
        ],
        'model': {
          'type': 'BPE',
          'unk_token': '<unk>',
          'vocab': {'<unk>': 0, 'B': 1, '▁': 2, 'X': 3},
          'merges': <String>[],
        },
      }, compatibilityMode: HfCompatibilityMode.huggingFace);
      expect(t.encode('A').ids, [3, 2, 1]);
      expect(t.encode('XB').ids, [3, 1]);
    },
  );

  test('Metaspace prefix inherits the first surviving rune of each word', () {
    final t = _model(
      [_map, _replace('A')],
      pre: {
        'type': 'Sequence',
        'pretokenizers': [
          {'type': 'WhitespaceSplit'},
          {
            'type': 'Metaspace',
            'replacement': '▁',
            'prepend_scheme': 'always',
            'split': true,
          },
        ],
      },
    );
    final e = t.encode('AB A🫠', addSpecialTokens: false);
    expect(e.offsets, [(1, 2), (1, 2), (4, 5), (4, 5)]);
  });
}
