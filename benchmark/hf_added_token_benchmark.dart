// Compile this driver against both revisions, then alternate the order.
// Usage: <exe> <llama|nllb> <tokenizer.json> [dartDefault|huggingFace]
import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

void main(List<String> args) {
  final model = args[0];
  final mode = args.length == 3
      ? HfCompatibilityMode.values.byName(args[2])
      : HfCompatibilityMode.dartDefault;
  final inputs = <String, (String, int)>{
    'mask': ('A<mask>Ｂ🫠' * 5, model == 'llama' ? 60 : 1000),
    'plain': ('AB한🫠' * 12, 100),
    'english': ('The quick brown fox jumps over the lazy dog.', 100),
    'mixed': ('AB한🫠\x01<mask>\r\n가' * 6, 40),
    'long': ('A한🫠Ｂa' * 64, 12),
    if (model == 'nllb') ...{
      'near': ('<' * 256, 12),
      'full': ('＜' * 256, 12),
      'deleted': ('\x01' * 256, 12),
    },
  };
  final timer = Stopwatch()..start();
  final t = HuggingFaceTokenizerLoader.fromJsonFileSync(
    args[1],
    compatibilityMode: mode,
    offsetPolicy: mode == HfCompatibilityMode.huggingFace
        ? OffsetPolicy.huggingFace
        : OffsetPolicy.original,
  );
  final load = timer.elapsedTicks;
  int encode(String input) {
    final e = t.encode(input, addSpecialTokens: false);
    return e.length +
        (e.isEmpty ? 0 : e.ids.first + e.ids.last + e.offsets.last.$2);
  }

  final first = encode(inputs['mask']!.$1);
  final firstTicks = timer.elapsedTicks - load;
  final warm = Stopwatch()..start();
  while (warm.elapsedMilliseconds < 300) {
    encode(inputs['mask']!.$1);
  }
  final samples = <String, List<int>>{};
  final checksums = <String, int>{};
  for (final entry in inputs.entries) {
    final (text, n) = entry.value;
    for (var i = 0; i < 5; i++) {
      encode(text);
    }
    var sum = 0;
    final times = List<int>.filled(n, 0);
    for (var i = 0; i < n; i++) {
      timer
        ..reset()
        ..start();
      sum += encode(text);
      timer.stop();
      times[i] = timer.elapsedTicks;
    }
    samples[entry.key] = times;
    checksums[entry.key] = sum;
  }
  print(
    jsonEncode({
      'model': model,
      'mode': mode.name,
      'hz': timer.frequency,
      'load': load,
      'first': firstTicks,
      'firstChecksum': first,
      'samples': samples,
      'checksums': checksums,
      'peakRss': ProcessInfo.maxRss,
    }),
  );
}
