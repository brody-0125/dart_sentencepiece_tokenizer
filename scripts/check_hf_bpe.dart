// Run via scripts/hf_bpe_parity.py with tokenizers==0.23.3.
import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm_optimized.dart';

Future<void> main(List<String> args) async {
  var count = 0;
  for (final file in Directory(args.first).listSync().whereType<File>()) {
    final data = jsonDecode(file.readAsStringSync()) as Map<String, dynamic>;
    final spec =
        (data['tokenizer'] ?? jsonDecode(File(args.last).readAsStringSync()))
            as Map<String, dynamic>;
    if (data['tokenizer'] == null) spec['model']['fuse_unk'] = data['flag'];
    final t = HuggingFaceTokenizerLoader.fromMap(spec);
    final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
    final rows = data['rows'] as List;
    final batch = await t.encodeBatchParallel(
      [for (final row in rows) row[0] as String],
      addSpecialTokens: false,
      numWorkers: 2,
    );
    final optimized = BpeAlgorithmOptimized(
      vocab: t.vocab,
      byteFallback: t.vocab.hasByteFallback,
    );
    for (final (i, row) in rows.indexed) {
      final text = row[0] as String;
      void verify(String route, List<int> ids, List<(int, int)>? spans) {
        final expected = jsonEncode([row[1], if (spans != null) row[2]]);
        final actual = jsonEncode([
          ids,
          if (spans != null)
            [
              for (final (a, b) in spans) [a, b],
            ],
        ]);
        if (actual != expected) {
          throw StateError(
            '${file.uri.pathSegments.last} $route "$text": expected $expected, got $actual',
          );
        }
      }

      for (final (route, e) in [
        ('standard', t.encode(text, addSpecialTokens: false)),
        ('snapshot', restored.encode(text, addSpecialTokens: false)),
        ('batch', batch[i]),
      ]) {
        verify(route, e.ids, e.offsets);
      }
      // Direct algorithm calls use normalized text. Only the synthetic
      // models have identity alignment and one chunk for every input.
      if (data['tokenizer'] != null) {
        final spans = <(int, int)>[];
        final ids = optimized.tokenize(
          text,
          emit: t.fuseUnknownTokens ? (_, a, b) => spans.add((a, b)) : null,
        );
        verify('optimized', ids, t.fuseUnknownTokens ? spans : null);
      }
      count++;
    }
    stdout.writeln('${file.uri.pathSegments.last}: ${rows.length} passed');
  }
  // 3 flags × 3 vocabularies × all strings of length 0..4 over six
  // symbols, plus 224 distinct NLLB inputs for each explicit flag.
  final expectedCount = 9 * 1555 + (args.length == 2 ? 2 * 224 : 0);
  if (count != expectedCount) {
    throw StateError('Incomplete matrix: $count of $expectedCount');
  }
  stdout.writeln('$count input/model pairs passed');
}
