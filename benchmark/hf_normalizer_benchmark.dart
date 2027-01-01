// Compile the same driver on both revisions and alternate process order.
// Pass the NLLB tokenizer.json pinned in issue #78 as the only argument.
import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

void main(List<String> args) {
  final spec = jsonDecode(File(args.single).readAsStringSync());
  final map = spec['normalizer']['normalizers'][0];
  final nllb = HuggingFaceTokenizerLoader.fromMap(spec);
  SentencePieceTokenizer tiny(String pattern, String content) =>
      HuggingFaceTokenizerLoader.fromMap({
        'model': {
          'type': 'BPE',
          'unk_token': '<unk>',
          'merges': <String>[],
          'vocab': {'A': 0, 'B': 1, '🫠': 2, '<unk>': 3},
        },
        'normalizer': {
          'type': 'Sequence',
          'normalizers': [
            map,
            {
              'type': 'Replace',
              'pattern': {'Regex': pattern},
              'content': content,
            },
          ],
        },
      });

  final deletion = tiny('A', '');
  for (final (name, t, text, calls) in [
    ('short', deletion, 'BAAB', 120000),
    ('identity', deletion, 'BB🫠B' * 128, 1200),
    ('delete', deletion, 'BAAB' * 128, 1400),
    ('expand', tiny('A', 'B🫠'), 'BAAB' * 128, 700),
    ('unicode', tiny('A', 'B'), 'Ａﬃe\u0301🫠' * 80, 1000),
    ('nllb', nllb, 'Hello  world 한글 🫠 e\u0301cole ' * 2, 30),
  ]) {
    int run(int n) {
      var checksum = 0;
      for (var i = 0; i < n; i++) {
        final e = t.encode(text, addSpecialTokens: false);
        checksum += e.ids.length + e.offsets.last.$2;
      }
      return checksum;
    }

    run(calls ~/ 10);
    final timer = Stopwatch()..start();
    final checksum = run(calls);
    timer.stop();
    print(
      jsonEncode({
        'name': name,
        'runes': text.runes.length,
        'calls': calls,
        'us_per_call': timer.elapsedMicroseconds / calls,
        'checksum': checksum,
      }),
    );
  }
}
