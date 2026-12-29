import '../model/model_proto.dart';

// The loader validates the same expression that the normalizer executes.
// Snapshots store the translated pattern. 1.0 snapshots use Dart's original
// code-unit semantics, including identity escapes.
RegExp compileReplacePattern(String pattern, HfCompatibilityMode mode) =>
    RegExp(pattern, unicode: mode == HfCompatibilityMode.huggingFace);

// The HF regex wildcard excludes only LF. Dart also excludes CR and
// Unicode line separators. Use Unicode whitespace even inside classes.
// Read escape pairs atomically so a literal backslash stays literal.
String translateHfRegex(String pattern) {
  if (!pattern.contains('.') && !pattern.contains('\\')) return pattern;
  var inClass = false;
  final result = StringBuffer();
  for (var i = 0; i < pattern.length; i++) {
    final c = pattern[i];
    if (c == '\\' && i + 1 < pattern.length) {
      final escaped = pattern[++i];
      switch (escaped) {
        case 'a':
          result.write(r'\x07');
        case '-' || ' ' || '#' || ':' || '_' || '!' || '%' || ',' || ';':
          // ECMAScript Unicode mode rejects these identity escapes.
          // Hex escapes also remain literal inside character classes.
          result.write(r'\x' + escaped.codeUnitAt(0).toRadixString(16));
        case 's':
          result.write(r'\p{White_Space}');
        case 'S':
          result.write(r'\P{White_Space}');
        default:
          result
            ..write(c)
            ..write(escaped);
      }
      continue;
    }
    if (c == '[') inClass = true;
    if (c == ']') inClass = false;
    result.write(c == '.' && !inClass ? r'[^\n]' : c);
  }
  return result.toString();
}
