import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

import 'precompiled_charsmap_builder.dart';

const _legacy = HfPrecompiledMode.compatible;
const _source = HfPrecompiledMode.grapheme;
const _ref = HfPrecompiledMode.tokenizers0233;

Map<String, dynamic> _spec({
  String? fold,
  Map<String, String> extra = const {},
  bool before = false,
}) => {
  'normalizer': {
    'type': 'Sequence',
    'normalizers': [
      if (before)
        {
          'type': 'Replace',
          'pattern': {'Regex': '^A'},
          'content': '',
        },
      {
        'type': 'Precompiled',
        'precompiled_charsmap': base64Encode(
          buildPrecompiledCharsmapBlob({
            '가': '가',
            '한': '한',
            'e\u0301': 'é',
            'Ａ': 'A',
            'Ａ\u0301': 'Á',
            '\r': ' ',
            '\n': ' ',
            '\x01': '',
            '\x02': '',
            'ﬃ': 'ffi',
            ...extra,
          }),
        ),
      },
      if (fold != null)
        {
          'type': 'Replace',
          'pattern': {'Regex': fold},
          'content': ' ',
        },
    ],
  },
  'model': {
    'type': 'BPE',
    'unk_token': '<unk>',
    'merges': <String>[],
    'vocab': {
      '<unk>': 0,
      'A': 1,
      'B': 2,
      ' ': 3,
      '가': 4,
      'ᄀ': 5,
      'ᅡ': 6,
      '🫠': 7,
    },
  },
};

SentencePieceTokenizer _load(HfPrecompiledMode mode, {String? fold}) =>
    HuggingFaceTokenizerLoader.fromMap(
      _spec(fold: fold),
      precompiledMode: mode,
    );

void main() {
  test('default CRLF anchors survive a following space fold only', () {
    final t = HuggingFaceTokenizerLoader.fromMap(_spec());
    expect(t.normalizer.precompiledMode, _legacy);
    expect(t.normalizer.normalize('A\r\nB'), 'A  B');
    expect(t.encode('A\r\nB').offsets, [(0, 1), (1, 2), (2, 3), (3, 4)]);
    for (final pattern in [' +', ' {2,}']) {
      final folded = _load(_legacy, fold: pattern);
      expect(folded.encode('A\r\nB').ids, [1, 3, 2]);
      expect(folded.encode('A\r\nB').offsets, [(0, 1), (1, 2), (3, 4)]);
      expect(folded.encode('🫠 \r\nB').offsets, [(0, 1), (2, 3), (4, 5)]);
      expect(folded.encode('A\r\n B').offsets, [(0, 1), (3, 4), (4, 5)]);
      expect(folded.encode('\r\n\r\n').offsets, [(2, 3)]);
      expect(folded.encode('A  B').offsets, [(0, 1), (2, 3), (3, 4)]);
      expect(folded.encode('\r\x01\n').offsets, [(2, 3)]);
    }
  });

  test(
    'unrelated Replace, explicit CRLF and non-space mappings retain provenance',
    () {
      expect(_load(_legacy, fold: ' {3,}').encode('\r\n').offsets, [
        (0, 1),
        (1, 2),
      ]);
      final other = HuggingFaceTokenizerLoader.fromMap(
        _spec(fold: ' +', extra: {'\r': 'A'}),
      );
      expect(other.encode('\r\n').offsets, [(0, 1), (1, 2)]);
      final pair = HuggingFaceTokenizerLoader.fromMap(
        _spec(fold: ' +', extra: {'\r\n': 'B'}),
      );
      expect(pair.encode('\r\n').ids, [2]);
      expect(pair.encode('\r\n').offsets, [(0, 1)]);
    },
  );

  test(
    'short cluster consumes the first trie hit, six bytes use rune lookup',
    () {
      final legacy = _load(_legacy);
      expect(legacy.normalizer.normalize('가한Ａ\u0301'), '가한Á');
      for (final mode in [_source, _ref]) {
        final t = _load(mode);
        expect(t.normalizer.normalize('가한Ａ\u0301'), '가한A');
        expect(t.normalizer.normalize('e\u0301'), 'é');
        expect(t.normalizer.normalize('Ａ\u0301\u0301'), 'A\u0301\u0301');
        expect(t.encode('가').ids, [5, 6]);
        expect(t.encode('가').offsets, [(0, 1), (1, 2)]);
        expect(t.encode('\r\nB').offsets, [(0, 1), (2, 3)]);
        expect(t.normalizer.normalize('🫠\u200d🫠'), '🫠\u200d🫠');
      }
    },
  );

  test('only reference offsets emulate leading deletion accounting', () {
    for (final mode in HfPrecompiledMode.values) {
      final t = _load(mode);
      expect(
        t.encode('\x01\x02🫠B').offsets,
        mode == _ref ? [(0, 1), (1, 2)] : [(2, 3), (3, 4)],
      );
      expect(t.encode('A\x01\x02B').offsets, [(0, 1), (3, 4)]);
      expect(t.encode('\x01\x02').offsets, isEmpty);
      expect(
        t.encode('ﬃ\x01B').offsets,
        mode == _ref
            ? [(0, 1), (0, 1), (1, 2), (2, 3)]
            : [(0, 1), (0, 1), (0, 1), (2, 3)],
      );
      final mapped = HuggingFaceTokenizerLoader.fromMap(
        _spec(before: true),
        precompiledMode: mode,
      );
      expect(
        mapped.encode('A\x01B').offsets,
        mode == _ref ? [(1, 2)] : [(2, 3)],
      );
    }
  });

  for (final mode in HfPrecompiledMode.values) {
    test('$mode survives snapshots and real isolate workers', () async {
      final t = HuggingFaceTokenizerLoader.fromJsonString(
        jsonEncode(_spec(fold: ' +')),
        precompiledMode: mode,
      );
      final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
      expect(restored.normalizer.precompiledMode, mode);
      const inputs = [
        '',
        '가',
        '한',
        'Ａ\u0301',
        '\x01B',
        'B\r\nA',
        'e\u0301',
        '🫠',
        'ﬃ\x01B',
      ];
      final batch = await restored.encodeBatchParallel(
        inputs,
        numWorkers: 2,
        addSpecialTokens: false,
      );
      for (final (i, text) in inputs.indexed) {
        final e = t.encode(text, addSpecialTokens: false);
        expect(batch[i].ids, e.ids, reason: text);
        expect(batch[i].offsets, e.offsets, reason: text);
        final (value, spans) = restored.normalizer.normalizeWithAlignment(text);
        expect(value, t.normalizer.normalize(text));
        expect(spans.length, value.runes.length);
      }
    });
  }
  test('legacy snapshots omit the mode and unknown modes fail closed', () {
    final snapshot = jsonDecode(_load(_legacy).toJson());
    expect(snapshot['normalizer'], isNot(contains('hf_precompiled_mode')));
    snapshot['normalizer']['hf_precompiled_mode'] = 'future';
    expect(
      () => TokenizerJsonLoader.fromJsonString(jsonEncode(snapshot)),
      throwsFormatException,
    );
  });
}
