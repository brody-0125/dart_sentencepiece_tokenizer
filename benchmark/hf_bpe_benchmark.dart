// dart compile exe benchmark/hf_bpe_benchmark.dart -o bpe
// Run each mode in a fresh process with bpe <tokenizer.json> <mode> [workers].
import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

Future<void> main(List<String> args) async {
  final mode = HfCompatibilityMode.values.byName(args[1]);
  final workers = args.length > 2 ? int.parse(args[2]) : 0;
  final watch = Stopwatch()..start();
  final t = HuggingFaceTokenizerLoader.fromJsonFileSync(
    args.first,
    compatibilityMode: mode,
  );
  final load = watch.elapsedMilliseconds;
  final rss = ProcessInfo.maxRss;
  final ids = t.encode('dfsonic', addSpecialTokens: false).ids;
  watch.reset();
  const cases = ['dfsonic', 'qttrvm', 'hello world', '한글🫠', 'abcd'];
  final batch = [for (var i = 0; i < 200; i++) ...cases];
  final result = workers > 0
      ? await t.encodeBatchParallel(
          batch,
          numWorkers: workers,
          addSpecialTokens: false,
        )
      : t.encodeBatch(batch, addSpecialTokens: false);
  final elapsed = watch.elapsedMilliseconds;
  final batchRss = ProcessInfo.maxRss;
  if (result.length != batch.length ||
      result.first.ids.join(',') != ids.join(',')) {
    throw StateError('Inconsistent batch output');
  }
  final bytes = utf8.encode(t.toJson(pretty: false)).length;
  stdout.writeln(
    jsonEncode({
      'mode': mode.name,
      'requested_workers': workers,
      'uses_isolates': workers > 0 && t.addedTokenRules.isEmpty,
      'load_ms': load,
      'load_peak_bytes': rss,
      'batch_ms': elapsed,
      'batch_peak_bytes': batchRss,
      'snapshot_bytes': bytes,
      'dfsonic': ids,
    }),
  );
}
