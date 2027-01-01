// Invoked by hf_encoding_parity.py, using pinned fixture paths.
import 'dart:convert';
import 'dart:io';
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

import 'hf_options.dart';

void main(List<String> args) {
  final options = args.first == 'default' ? null : parseOptions(args.first);
  final cases = jsonDecode(File(args[1]).readAsStringSync()) as List;
  for (final path in args.skip(2)) {
    final t = path.startsWith("native:")
        ? SentencePieceTokenizer.fromModelFileSync(path.substring(7))
        : options == null
        ? HuggingFaceTokenizerLoader.fromJsonFileSync(path)
        : HuggingFaceTokenizerLoader.fromJsonFileSync(
            path,
            compatibilityMode: options.$1,
            offsetPolicy: options.$2,
          );
    for (final c in cases) {
      final String x = c[1];
      final String? y = c[2];
      final bool? add = c[3];
      final e = y == null
          ? t.encode(x, addSpecialTokens: add)
          : t.encodePair(x, y, addSpecialTokens: add);
      stdout.writeln(
        jsonEncode([
          t.normalizer.normalize(x),
          e.ids,
          [
            for (final (a, b) in e.offsets) [a, b],
          ],
          e.tokens,
          e.typeIds,
          e.specialTokensMask,
          e.sequenceIds,
          e.wordIds,
          e.attentionMask,
        ]),
      );
    }
  }
}
