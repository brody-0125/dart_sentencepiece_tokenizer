import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

/// Retain the positional V4 command line used by external regression scripts.
(HfCompatibilityMode, OffsetPolicy) parseOptions(String value) {
  final parts = value.split('/');
  if (parts.length == 1) {
    final preset = HfPrecompiledMode.values.byName(value);
    return (preset.compatibilityMode, preset.offsetPolicy);
  }
  if (parts.length != 2) throw ArgumentError.value(value);
  return (
    parts.first == 'legacy'
        ? HfCompatibilityMode.dartDefault
        : HfCompatibilityMode.values.byName(parts.first),
    OffsetPolicy.values.byName(parts.last),
  );
}
