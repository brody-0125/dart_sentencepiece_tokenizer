// Invoked by scripts/bpe_unknown_parity.py with a temporary fixture directory.
import 'dart:convert' show jsonDecode, jsonEncode;
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm_optimized.dart';

void main(List<String> args) {
  var models = 0;
  var checked = 0;
  for (final file in Directory(args.single).listSync().whereType<File>()) {
    if (!file.path.endsWith('.json')) continue;
    final path = file.path.replaceFirst(RegExp(r'\.json$'), '.model');
    final t = SentencePieceTokenizer.fromModelFileSync(path);
    final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
    final optimized = BpeAlgorithmOptimized(
      vocab: t.vocab,
      byteFallback: t.vocab.hasByteFallback,
    );
    models++;
    for (final row in jsonDecode(file.readAsStringSync()) as List) {
      final input = row[0] as String;
      final normalized = t.normalizer.normalize(input);
      final expected = jsonEncode(row);
      for (final (route, tokenizer) in [
        ('native', t),
        ('snapshot', restored),
      ]) {
        final e = tokenizer.encode(input, addSpecialTokens: false);
        final actual = jsonEncode([
          input,
          tokenizer.normalizer.normalize(input),
          e.ids,
          _spans(e),
        ]);
        if (actual != expected) {
          throw StateError('$path $route\nExpected $expected\nGot $actual');
        }
      }
      if (jsonEncode(optimized.tokenize(normalized)) != jsonEncode(row[2])) {
        throw StateError('$path optimized BPE mismatch for $expected');
      }
      checked++;
    }
  }
  if (models != 144 || checked != 41904) {
    throw StateError('Incomplete matrix ($models models, $checked cases)');
  }
  print('Passed $checked cases across $models native BPE models.');
}

List<List<int>> _spans(Encoding e) => [
  for (final (start, end) in e.offsets) [start, end],
];
