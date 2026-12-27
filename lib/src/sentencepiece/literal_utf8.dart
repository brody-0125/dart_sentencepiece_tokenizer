import 'dart:convert';

/// Preserve leading U+FEFF in protobuf strings, charsmap output and byte runs.
/// Dart removes one UTF-8 signature, so restore that literal U+FEFF.
String decodeLiteralUtf8(List<int> bytes, {bool allowMalformed = true}) {
  final decoded = utf8.decode(bytes, allowMalformed: allowMalformed);
  if (bytes.length >= 3 &&
      bytes[0] == 0xef &&
      bytes[1] == 0xbb &&
      bytes[2] == 0xbf) {
    return '\uFEFF$decoded';
  }
  return decoded;
}
