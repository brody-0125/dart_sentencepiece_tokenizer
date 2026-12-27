import 'dart:convert';
import 'dart:typed_data';

import '../literal_utf8.dart';

/// Decoder for SentencePiece's precompiled character normalization map.
///
/// The precompiled charsmap is a binary blob containing a DARTS
/// (Double-ARray Trie System) trie and a normalized string pool.
/// It encodes string-to-string mappings used for NFKC-like normalization.
///
/// Binary format:
/// - Bytes 0-3: trie blob size (little-endian uint32)
/// - Bytes 4..(4+trieBlobSize-1): DARTS double-array trie (uint32 units)
/// - Remaining bytes: null-terminated UTF-8 normalized string pool
class PrecompiledCharsmap {
  final Uint32List _array;
  final Uint8List _normalized;

  PrecompiledCharsmap._(this._array, this._normalized);

  /// Parse a precompiled charsmap from its binary representation.
  factory PrecompiledCharsmap.fromBytes(Uint8List data) {
    if (data.length < 4) {
      throw FormatException(
        'Precompiled charsmap too short: ${data.length} bytes',
      );
    }

    final byteData = ByteData.sublistView(data);
    final trieBlobSize = byteData.getUint32(0, Endian.little);

    if (4 + trieBlobSize > data.length) {
      throw FormatException(
        'Trie blob size ($trieBlobSize) exceeds data length (${data.length - 4})',
      );
    }

    if (trieBlobSize % 4 != 0) {
      throw FormatException(
        'Trie blob size ($trieBlobSize) is not a multiple of 4',
      );
    }

    // Parse DARTS double-array (little-endian uint32 units)
    final numUnits = trieBlobSize ~/ 4;
    final array = Uint32List(numUnits);
    final trieByteData = ByteData.sublistView(data, 4, 4 + trieBlobSize);
    for (var i = 0; i < numUnits; i++) {
      array[i] = trieByteData.getUint32(i * 4, Endian.little);
    }

    // Copy normalized string pool to an owned buffer so the original
    // model file data can be garbage-collected.
    final normalized = data.sublist(4 + trieBlobSize);

    return PrecompiledCharsmap._(array, normalized);
  }

  /// Apply the precompiled charsmap normalization to [input].
  ///
  /// Uses leftmost-longest matching via the DARTS trie.
  /// Characters not matched by the trie pass through unchanged.
  /// Invalid UTF-8 bytes are replaced with U+FFFD.
  String normalize(String input, {List<(int, int)?>? alignment}) {
    if (input.isEmpty || _array.isEmpty) {
      if (alignment != null) {
        final length = input.runes.length;
        for (var i = 0; i < length; i++) {
          alignment.add((i, i + 1));
        }
      }
      return input;
    }

    final inputBytes = utf8.encode(input);
    final output = BytesBuilder(copy: false);

    var source = 0;
    var pos = 0;
    while (pos < inputBytes.length) {
      final match = _longestPrefixMatch(inputBytes, pos);

      if (match != null) {
        final (matchLength, normalizedOffset) = match;
        final replacement = _normalizedString(normalizedOffset);
        output.add(replacement);
        if (alignment != null) {
          final end = source + _runeCount(inputBytes, pos, pos + matchLength);
          final count = _runeCount(replacement, 0, replacement.length);
          // Keep deletions as source gaps until leading whitespace has
          // been identified. Expansion boundaries stay at the source start.
          for (var i = 0; i < count; i++) {
            alignment.add((source, i == count - 1 ? end : source));
          }
          source = end;
        }
        pos += matchLength;
      } else {
        if (alignment != null) {
          alignment.add((source, source + 1));
          source++;
        }
        // Unmatched characters pass through for lossless preservation
        final charLen = _utf8CharLength(inputBytes[pos]);
        if (charLen > 0 && pos + charLen <= inputBytes.length) {
          for (var i = 0; i < charLen; i++) {
            output.addByte(inputBytes[pos + i]);
          }
          pos += charLen;
        } else {
          // U+FFFD: Unicode standard replacement for malformed sequences
          output.add(const [0xEF, 0xBF, 0xBD]);
          pos++;
        }
      }
    }

    return decodeLiteralUtf8(output.takeBytes());
  }

  /// Find the longest prefix match starting at [start] in [input].
  ///
  /// Returns (matchLength, normalizedStringOffset) or null if no match.
  (int, int)? _longestPrefixMatch(Uint8List input, int start) {
    final arrayLen = _array.length;
    var nodePos = 0;
    var unit = _array[0];
    nodePos ^= _offset(unit);

    var longestLength = 0;
    var longestValue = 0;

    for (var i = start; i < input.length; i++) {
      final c = input[i];

      nodePos ^= c;
      if (nodePos >= arrayLen) break;

      unit = _array[nodePos];
      if (_label(unit) != c) break;

      nodePos ^= _offset(unit);

      if (_hasLeaf(unit)) {
        if (nodePos >= arrayLen) break;
        longestValue = _value(_array[nodePos]);
        longestLength = i - start + 1;
      }
    }

    return longestLength > 0 ? (longestLength, longestValue) : null;
  }

  // Count UTF-8 leading bytes in a complete sequence.
  int _runeCount(Uint8List bytes, int start, int end) {
    var count = 0;
    for (var i = start; i < end; i++) {
      if ((bytes[i] & 0xc0) != 0x80) count++;
    }
    return count;
  }

  Uint8List _normalizedString(int offset) {
    if (offset >= _normalized.length) return Uint8List(0);
    var end = offset;
    while (end < _normalized.length && _normalized[end] != 0) {
      end++;
    }
    return Uint8List.sublistView(_normalized, offset, end);
  }

  // ---- DARTS double-array unit field accessors ----

  /// Whether this unit has a leaf (value) node at its base offset.
  bool _hasLeaf(int unit) => ((unit >> 8) & 1) == 1;

  /// Extract the value from a leaf unit (bits 0-30).
  int _value(int unit) => unit & 0x7FFFFFFF;

  /// Extract the label from a unit (bit 31 + bits 0-7).
  /// For internal nodes, bit 31 is 0 so this returns the byte label (0-255).
  /// For leaf units, bit 31 is set, preventing false label matches.
  int _label(int unit) => unit & 0x800000FF;

  /// Extract the offset (base address) from a unit.
  /// Uses a two-level encoding: bit 9 selects between 22-bit and 30-bit offsets.
  int _offset(int unit) {
    return (unit >> 10) << ((unit & (1 << 9)) >> 6);
  }

  /// Serialize this charsmap back to its binary representation.
  ///
  /// The output is byte-identical to the original input passed to [fromBytes],
  /// enabling lossless round-trip serialization without storing raw bytes.
  Uint8List toBytes() {
    final trieBlobSize = _array.length * 4;
    final totalSize = 4 + trieBlobSize + _normalized.length;
    final data = ByteData(totalSize);

    // Header: trie blob size
    data.setUint32(0, trieBlobSize, Endian.little);

    // Trie array (little-endian uint32 units)
    for (var i = 0; i < _array.length; i++) {
      data.setUint32(4 + i * 4, _array[i], Endian.little);
    }

    // Normalized string pool
    final bytes = data.buffer.asUint8List();
    bytes.setRange(4 + trieBlobSize, totalSize, _normalized);

    return bytes;
  }

  /// Returns the byte length of a UTF-8 character starting with [byte].
  /// Returns 0 for invalid lead bytes.
  static int _utf8CharLength(int byte) {
    if (byte < 0x80) return 1;
    if ((byte & 0xE0) == 0xC0) return 2;
    if ((byte & 0xF0) == 0xE0) return 3;
    if ((byte & 0xF8) == 0xF0) return 4;
    return 0;
  }
}
