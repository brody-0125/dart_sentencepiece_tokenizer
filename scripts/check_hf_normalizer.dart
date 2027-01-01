// Run via hf_normalizer_parity.py.
import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

import 'hf_options.dart';

bool _same(List<Object?> a, List<Object?> b) {
  if (a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

void _checkEncoding(Encoding a, Encoding b, String input) {
  if (!_same(a.ids, b.ids) ||
      !_same(a.tokens, b.tokens) ||
      !_same(a.offsets, b.offsets) ||
      !_same(a.typeIds, b.typeIds) ||
      !_same(a.attentionMask, b.attentionMask) ||
      !_same(a.specialTokensMask, b.specialTokensMask) ||
      !_same(a.wordIds, b.wordIds) ||
      !_same(a.sequenceIds, b.sequenceIds)) {
    throw StateError('Snapshot or batch mismatch for "$input"');
  }
}

Future<void> main(List<String> args) async {
  final (mode, policy) = parseOptions(args[1]);
  final data = jsonDecode(File(args.first).readAsStringSync()) as List;
  for (final group in data) {
    final spec =
        group['spec'] ?? jsonDecode(File(args.last).readAsStringSync());
    final t = HuggingFaceTokenizerLoader.fromMap(
      spec,
      compatibilityMode: mode,
      offsetPolicy: policy,
    );
    final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
    final inputs = List<String>.from(group['inputs']);
    if (inputs.isEmpty) throw StateError('Empty comparison group');
    final parallelInputs = [...inputs];
    while (parallelInputs.length < 8) {
      parallelInputs.addAll(inputs);
    }
    final batch = t.encodeBatch(inputs, addSpecialTokens: false);
    final workers = await t.encodeBatchParallel(
      parallelInputs,
      addSpecialTokens: false,
      numWorkers: 2,
    );
    if (workers.length != parallelInputs.length ||
        batch.length != inputs.length) {
      throw StateError('Incomplete batch output');
    }
    for (final (i, input) in inputs.indexed) {
      final direct = t.encode(input, addSpecialTokens: false);
      final norm = t.normalizer.normalize(input);
      if (restored.normalizer.normalize(input) != norm) {
        throw StateError('Snapshot normalization changed for "$input"');
      }
      final (text, spans) = t.normalizer.normalizeWithAlignment(input);
      final length = input.runes.length;
      if (text != norm || spans.length != text.runes.length) {
        throw StateError('Incorrect rune count or normalization for "$input"');
      }
      var previous = (0, 0);
      for (final span in spans) {
        if (span == null ||
            span.$1 < previous.$1 ||
            span.$2 < previous.$2 ||
            span.$1 > span.$2 ||
            span.$2 > length) {
          throw StateError('Invalid source mapping $span for "$input"');
        }
        previous = span;
      }
      _checkEncoding(direct, batch[i], input);
      _checkEncoding(
        direct,
        restored.encode(input, addSpecialTokens: false),
        input,
      );
      for (var k = i; k < workers.length; k += inputs.length) {
        _checkEncoding(direct, workers[k], input);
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
