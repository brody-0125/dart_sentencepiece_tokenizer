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
  const word = r'\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\xb2\xb3\xb9\xbc-\xbe';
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
        case 'w':
          result.write(inClass ? word : '[$word]');
        case 'W' when !inClass:
          result.write('[^$word]');
        case 'd':
          result.write(r'\p{Nd}');
        case 'D':
          result.write(r'\P{Nd}');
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
    // HF line anchors use LF alone. A trailing LF does not begin
    // another line, but it does give '$' two distinct positions.
    result.write(
      inClass
          ? c
          : switch (c) {
              '.' => r'[^\n]',
              '^' => r'(?:^|(?<=\n)(?!$))',
              r'$' => r'(?=\n|$)',
              _ => c,
            },
    );
  }
  return result.toString();
}
