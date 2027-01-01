import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

import 'precompiled_charsmap_builder.dart';

final _spec = {
  'normalizer': {
    'type': 'Sequence',
    'normalizers': [
      {
        'type': 'Precompiled',
        'precompiled_charsmap': base64Encode(
          buildPrecompiledCharsmapBlob({
            '가': '가',
            '\x01': '',
            '\x02': '',
            'ﬃ': 'ffi',
            '\r': ' ',
            '\n': ' ',
            'Ａ': 'A',
          }),
        ),
      },
      {
        'type': 'Replace',
        'pattern': {'Regex': ' {2,}'},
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
      '가': 2,
      'ᄀ': 3,
      'ᅡ': 4,
      ' ': 5,
      '🫠': 6,
      'f': 7,
      'i': 8,
    },
  },
};

const _inputs = [
  '',
  '가',
  '\x01A',
  '\x01\x02🫠',
  '\x01가',
  'A\r\n🫠',
  'ﬃ\x01A',
  '\x01\r\nＡ',
  'Ａ🫠',
];
const _defaultMode = HfCompatibilityMode.dartDefault;
const _hf = HfCompatibilityMode.huggingFace;
const _source = OffsetPolicy.original;
const _edits = OffsetPolicy.huggingFace;
typedef _Json = Map<String, dynamic>;

void _same(Encoding a, Encoding b, {bool checkOffsets = true}) {
  expect(a.ids, b.ids);
  expect(a.tokens, b.tokens);
  expect(a.typeIds, b.typeIds);
  expect(a.attentionMask, b.attentionMask);
  expect(a.specialTokensMask, b.specialTokensMask);
  expect(a.wordIds, b.wordIds);
  expect(a.sequenceIds, b.sequenceIds);
  if (checkOffsets) expect(a.offsets, b.offsets);
}

void main() {
  test('each omitted option defaults independently', () {
    final defaults = HuggingFaceTokenizerLoader.fromMap(_spec);
    expect(defaults.normalizer.compatibilityMode, _defaultMode);
    expect(defaults.normalizer.offsetPolicy, _source);
    final n = jsonDecode(defaults.toJson())['normalizer'] as Map;
    expect(n.keys, isNot(contains('hf_compatibility_mode')));
    expect(n.keys, isNot(contains('offset_policy')));
    final textOnly = HuggingFaceTokenizerLoader.fromMap(
      _spec,
      compatibilityMode: _hf,
    );
    expect(textOnly.normalizer.offsetPolicy, _source);
    expect(textOnly.encode('\x01가').ids, [3, 4]);
    expect(textOnly.encode('\x01가').offsets, [(1, 2), (2, 3)]);
    final offsetsOnly = HuggingFaceTokenizerLoader.fromMap(
      _spec,
      offsetPolicy: _edits,
    );
    expect(offsetsOnly.normalizer.compatibilityMode, _defaultMode);
    expect(
      () => offsetsOnly.normalizer.precompiledMode,
      throwsUnsupportedError,
    );
    expect(offsetsOnly.encode('\x01가').ids, [2]);
    expect(offsetsOnly.encode('\x01가').offsets, [(0, 1)]);
  });

  for (final mode in HfCompatibilityMode.values) {
    for (final policy in OffsetPolicy.values) {
      test(
        '$mode and $policy are preserved by loaders, snapshots and workers',
        () async {
          final dir = await Directory.systemTemp.createTemp('hf-policy');
          addTearDown(() => dir.delete(recursive: true));
          final file = await File.fromUri(
            dir.uri.resolve('tokenizer.json'),
          ).writeAsString(jsonEncode(_spec));
          final t = HuggingFaceTokenizerLoader.fromMap(
            _spec,
            compatibilityMode: mode,
            offsetPolicy: policy,
          );
          final json = jsonEncode(_spec);
          final models = [
            t,
            HuggingFaceTokenizerLoader.fromJsonString(
              json,
              compatibilityMode: mode,
              offsetPolicy: policy,
            ),
            await HuggingFaceTokenizerLoader.fromJsonFile(
              file.path,
              compatibilityMode: mode,
              offsetPolicy: policy,
            ),
            HuggingFaceTokenizerLoader.fromJsonFileSync(
              file.path,
              compatibilityMode: mode,
              offsetPolicy: policy,
            ),
            TokenizerJsonLoader.fromJsonString(t.toJson()),
          ];
          for (final m in models) {
            expect(m.normalizer.compatibilityMode, mode);
            expect(m.normalizer.offsetPolicy, policy);
            expect(m.encode('가').ids, mode == _hf ? [3, 4] : [2]);
            expect(
              m.encode('\x01A').offsets,
              policy == _source ? [(1, 2)] : [(0, 1)],
            );
            expect(
              m.encode('\x01\r\nＡ').offsets,
              policy == _source ? [(1, 2), (3, 4)] : [(0, 1), (2, 3)],
            );
          }
          final parallel = await models.last.encodeBatchParallel(
            _inputs,
            numWorkers: 2,
          );
          expect(parallel.length, _inputs.length);
          for (final (i, s) in _inputs.indexed) {
            _same(t.encode(s), parallel[i]);
          }
        },
      );
    }
    test('$mode changing offsets leaves every other field unchanged', () {
      final original = HuggingFaceTokenizerLoader.fromMap(
        _spec,
        compatibilityMode: mode,
      );
      final hf = HuggingFaceTokenizerLoader.fromMap(
        _spec,
        compatibilityMode: mode,
        offsetPolicy: _edits,
      );
      for (final x in _inputs) {
        expect(hf.normalizer.normalize(x), original.normalizer.normalize(x));
        for (final y in _inputs) {
          _same(
            hf.encodePair(x, y),
            original.encodePair(x, y),
            checkOffsets: false,
          );
        }
      }
    });
  }

  for (final (old, mode, policy) in [
    (HfPrecompiledMode.compatible, _defaultMode, _source),
    (HfPrecompiledMode.grapheme, _hf, _source),
    (HfPrecompiledMode.tokenizers0233, _hf, _edits),
  ]) {
    test('V4 $old calls migrate and only default snapshots remain valid', () {
      final oldCall = HuggingFaceTokenizerLoader.fromMap(
        _spec,
        precompiledMode: old,
      );
      final split = HuggingFaceTokenizerLoader.fromMap(
        _spec,
        compatibilityMode: mode,
        offsetPolicy: policy,
      );
      final data = jsonDecode(oldCall.toJson()) as _Json;
      data['version'] = '1.0';
      (data['normalizer'] as Map)
        ..remove('hf_compatibility_mode')
        ..remove('offset_policy')
        ..['hf_precompiled_mode'] = old.name;
      if (mode == _hf) {
        expect(oldCall.toJson(), split.toJson());
        expect(
          () => TokenizerJsonLoader.fromJsonString(jsonEncode(data)),
          throwsFormatException,
        );
        return;
      }
      final restored = TokenizerJsonLoader.fromJsonString(jsonEncode(data));
      expect(restored.normalizer.precompiledMode, old);
      expect(restored.toJson(), split.toJson());
      expect(oldCall.toJson(), split.toJson());
      for (final x in _inputs) {
        _same(restored.encode(x), split.encode(x));
      }
    });
  }
  test('V5 serialized legacy name maps to dartDefault', () {
    final data = jsonDecode(HuggingFaceTokenizerLoader.fromMap(_spec).toJson());
    data['normalizer']['hf_compatibility_mode'] = 'legacy';
    final t = TokenizerJsonLoader.fromJsonString(jsonEncode(data));
    expect(t.normalizer.compatibilityMode, HfCompatibilityMode.dartDefault);
    expect(HfCompatibilityMode.values.map((e) => e.name), [
      'dartDefault',
      'huggingFace',
    ]);
    expect(
      jsonDecode(t.toJson())['normalizer'].containsKey('hf_compatibility_mode'),
      isFalse,
    );
  });
  test(
    'snapshot 1.2 restores runtime settings, dynamic padding and disabled options',
    () async {
      final t =
          HuggingFaceTokenizerLoader.fromMap(
              _spec,
              compatibilityMode: _hf,
              offsetPolicy: _edits,
            )
            ..enablePadding(
              direction: SpPaddingDirection.left,
              padToMultipleOf: 4,
              padTokenId: 42,
              padToken: '<P>',
              padTypeId: 7,
            )
            ..enableTruncation(
              maxLength: 3,
              direction: SpTruncationDirection.left,
              strategy: TruncationStrategy.onlyFirst,
            );
      final r = TokenizerJsonLoader.fromJsonString(t.toJson());
      expect(jsonDecode(t.toJson())['version'], '1.2');
      expect(r.toJson(), t.toJson());
      expect(r.padding?.length, isNull);
      expect(r.truncation?.strategy, TruncationStrategy.onlyFirst);
      _same(t.encodePair('AAA', 'A'), r.encodePair('AAA', 'A'));
      final workers = await r.encodeBatchParallel(_inputs, numWorkers: 2);
      for (final (i, e) in t.encodeBatch(_inputs).indexed) {
        _same(e, workers[i]);
      }
      r
        ..noPadding()
        ..noTruncation();
      final cleared = TokenizerJsonLoader.fromJsonString(r.toJson());
      expect(cleared.padding, isNull);
      expect(cleared.truncation, isNull);
    },
  );
  test('reject invalid settings and unknown schema versions', () {
    for (final change in [
      {'version': '2.0'},
      {
        'padding': {'direction': 'right', 'pad_to_multiple_of': 0},
      },
      {
        'padding': {'direction': 'center'},
      },
      {
        'padding': {'direction': 'left', 'pad_type_id': 256},
      },
      {
        'truncation': {
          'max_length': -1,
          'direction': 'left',
          'strategy': 'onlyFirst',
        },
      },
      {
        'truncation': {
          'max_length': 2,
          'direction': 'right',
          'strategy': 'future',
        },
      },
    ]) {
      final data =
          jsonDecode(HuggingFaceTokenizerLoader.fromMap(_spec).toJson())
              as _Json;
      data.addAll(change);
      expect(
        () => TokenizerJsonLoader.fromJsonString(jsonEncode(data)),
        throwsFormatException,
      );
    }
  });
  test('reject mixed inputs and malformed snapshots', () {
    for (final usePolicy in [true, false]) {
      expect(
        () => HuggingFaceTokenizerLoader.fromMap(
          _spec,
          precompiledMode: HfPrecompiledMode.compatible,
          offsetPolicy: usePolicy ? _source : null,
          compatibilityMode: usePolicy ? null : _defaultMode,
        ),
        throwsArgumentError,
      );
    }
    for (final fields in [
      {'hf_compatibility_mode': 'future'},
      {'offset_policy': 42},
      {'offset_policy': null},
      {'hf_precompiled_mode': 'grapheme', 'offset_policy': 'original'},
      {'hf_precompiled_mode': 'compatible', 'hf_compatibility_mode': 'legacy'},
    ]) {
      final data = jsonDecode(
        HuggingFaceTokenizerLoader.fromMap(_spec).toJson(),
      );
      data['version'] = '1.0';
      (data['normalizer'] as Map).addAll(fields);
      expect(
        () => TokenizerJsonLoader.fromJsonString(jsonEncode(data)),
        throwsFormatException,
      );
    }
  });
}
