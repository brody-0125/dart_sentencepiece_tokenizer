import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

const _required = {
  'korean_emoji': '한글😀',
  'japanese': '日本語',
  'chinese': '中文',
  'chinese_spans': '中文 文字',
  'greek_query': 'query: αβγ',
  'english': 'hello world',
  'english_punctuation': 'Hello, world!',
  'empty': '',
  'spaces': '  hello   world  ',
  'hangul_nfc': '한글',
  'hangul_nfd': '\u1112\u1161\u11ab\u1100\u1173\u11af',
};

void main() {
  final file = File('test/fixtures/native_unigram.json');
  if (!file.existsSync()) fail('Missing Unigram golden fixture: ${file.path}');
  final golden = jsonDecode(file.readAsStringSync()) as Map<String, dynamic>;
  final cases = golden['cases'] as Map<String, dynamic>;

  test('native Unigram reference metadata and required inputs', () {
    expect(golden['sentencepiece'], '0.2.3');
    expect(golden['options'], {
      'enable_sampling': false,
      'add_bos': false,
      'add_eos': false,
    });
    expect(cases, isNotEmpty, reason: 'Empty Unigram corpus');
    for (final entry in _required.entries) {
      final id = entry.key;
      expect(cases, contains(id), reason: 'Missing required case: $id');
      expect(cases[id]['input'], entry.value, reason: 'Changed input: $id');
    }
    for (final model in ['T5', 'XLMR']) {
      for (final entry in cases.entries) {
        expect(
          entry.value[model],
          allOf(isA<List>(), everyElement(isA<int>())),
          reason: 'Invalid IDs: $model ${entry.key}',
        );
      }
    }
  });

  final env = Platform.environment;
  final required = env['RUN_NATIVE_UNIGRAM_TESTS'] == '1';
  for (final model in ['T5', 'XLMR']) {
    final variable = '${model}_SPIECE_MODEL';
    final path = env[variable];
    group('native Unigram $model', () {
      late SentencePieceTokenizer tokenizer;
      setUpAll(() {
        if (path == null || path.isEmpty) fail('Missing model path: $variable');
        final modelFile = File(path);
        if (!modelFile.existsSync()) fail('Missing $model fixture: $path');
        final bytes = modelFile.readAsBytesSync();
        expect(
          sha256.convert(bytes).toString(),
          golden['sha256'][model],
          reason: '$model SHA-256 mismatch: $path',
        );
        tokenizer = SentencePieceTokenizer.fromBytes(bytes);
        expect(tokenizer.modelType, ModelType.unigram);
      });
      for (final entry in cases.entries) {
        test(entry.key, () {
          final input = entry.value['input'] as String;
          final actual = tokenizer.encode(input, addSpecialTokens: false).ids;
          expect(
            actual,
            entry.value[model],
            reason: '$model ${entry.key} input=${jsonEncode(input)}',
          );
        });
      }
    }, skip: !required && path == null ? 'Set $variable' : false);
  }
}
