import 'dart:convert';

/// A protobuf string or fallback byte run is text, not a standalone file.
/// Dart removes one UTF-8 signature, so restore that literal U+FEFF.
String decodeLiteralUtf8(List<int> bytes) {
  final decoded = utf8.decode(bytes, allowMalformed: true);
  if (bytes.length >= 3 &&
      bytes[0] == 0xef &&
      bytes[1] == 0xbb &&
      bytes[2] == 0xbf) {
    return '\uFEFF$decoded';
  }
  return decoded;
}
