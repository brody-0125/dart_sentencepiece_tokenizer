// Invoked by scripts/bpe_unknown_parity.py with a temporary fixture directory.
import 'dart:convert' show jsonDecode, jsonEncode;
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm_optimized.dart';

Future<void> main(List<String> args) async {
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
    final rows = jsonDecode(file.readAsStringSync()) as List;
    final inputs = [for (final row in rows) row[0] as String];
    final batch = await t.encodeBatchParallel(
      inputs,
      addSpecialTokens: false,
      numWorkers: 2,
    );
    if (rows.length != 291 || batch.length != rows.length) {
      throw StateError('$path incomplete input or batch');
    }
    for (final (index, row) in rows.indexed) {
      final input = row[0] as String;
      final normalized = t.normalizer.normalize(input);
      final expected = jsonEncode(row);
      for (final (route, tokenizer, e) in [
        ('native', t, t.encode(input, addSpecialTokens: false)),
        ('snapshot', restored, restored.encode(input, addSpecialTokens: false)),
        ('parallel', t, batch[index]),
      ]) {
        final actual = jsonEncode([
          input,
          tokenizer == t ? normalized : tokenizer.normalizer.normalize(input),
          e.ids,
          _spans(e),
          tokenizer.decode(e.ids),
          tokenizer.decode(e.ids, skipSpecialTokens: false),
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
  print(
    'Passed $checked cases across $models native BPE models '
    '(normalization, IDs, source spans, both decode modes, JSON, workers and optimized IDs).',
  );
}

List<List<int>> _spans(Encoding e) => [
  for (final (start, end) in e.offsets) [start, end],
];
