// Run via hf_normalizer_parity.py.
import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

Future<void> main(List<String> args) async {
  final mode = HfPrecompiledMode.values.byName(args[1]);
  final data = jsonDecode(File(args.first).readAsStringSync()) as List;
  for (final group in data) {
    final spec =
        group['spec'] ?? jsonDecode(File(args.last).readAsStringSync());
    final t = HuggingFaceTokenizerLoader.fromMap(spec, precompiledMode: mode);
    final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
    final inputs = List<String>.from(group['inputs']);
    final batch = t.encodeBatch(inputs, addSpecialTokens: false);
    final workers = await t.encodeBatchParallel(
      inputs.length < 8 ? [...inputs, ...inputs] : inputs,
      addSpecialTokens: false,
      numWorkers: 2,
    );
    for (final (i, input) in inputs.indexed) {
      final direct = t.encode(input, addSpecialTokens: false);
      final norm = t.normalizer.normalize(input);
      if (restored.normalizer.normalize(input) != norm) {
        throw StateError('Snapshot normalization changed for "$input"');
      }
      for (final other in [
        batch[i],
        workers[i],
        restored.encode(input, addSpecialTokens: false),
      ]) {
        if (other.ids.toString() != direct.ids.toString() ||
            other.offsets.toString() != direct.offsets.toString()) {
          throw StateError('Snapshot or batch mismatch for "$input"');
        }
      }
      stdout.writeln(
        jsonEncode([
          norm,
          direct.ids,
          [
            for (final (a, b) in direct.offsets) [a, b],
          ],
        ]),
      );
    }
  }
}
