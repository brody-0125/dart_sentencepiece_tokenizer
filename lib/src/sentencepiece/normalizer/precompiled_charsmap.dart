import 'dart:convert';
import 'dart:typed_data';

import '../../trie.dart';
import '../literal_utf8.dart';
import 'grapheme.dart';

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

  final TrieMatch? Function(String, int)? _userDefinedPrefix;

  PrecompiledCharsmap._(this._array, this._normalized, this._userDefinedPrefix);

  /// Parse a precompiled charsmap from its binary representation.
  factory PrecompiledCharsmap.fromBytes(
    Uint8List data, {
    TrieMatch? Function(String, int)? userDefinedPrefix,
  }) {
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

    return PrecompiledCharsmap._(array, normalized, userDefinedPrefix);
  }

  /// Apply the precompiled charsmap normalization to [input].
  ///
  /// Uses leftmost-longest matching via the DARTS trie.
  /// Characters not matched by the trie pass through unchanged.
  /// Invalid UTF-8 bytes are replaced with U+FFFD.
  /// When supplied, [hfSource] maps input runes to the original text.
  /// Native SentencePiece uses different boundaries for expansions.
  String normalize(
    String input, {
    List<(int, int)?>? alignment,
    List<(int, int)?>? hfSource,
    bool foldCrLf = false,
    bool referenceOffsets = false,
  }) {
    if (input.isEmpty || _array.isEmpty) {
      if (alignment != null) {
        final length = input.runes.length;
        for (var i = 0; i < length; i++) {
          alignment.add(hfSource == null ? (i, i + 1) : hfSource[i]);
        }
      }
      return input;
    }

    final inputBytes = utf8.encode(input);
    final output = BytesBuilder(copy: false);

    var source = 0;
    var pos = 0;
    var utf16 = 0;
    final edits = referenceOffsets && hfSource != null ? _HfEdits() : null;
    var mappedCrEnd = -1;
    while (pos < inputBytes.length) {
      final match = _prefixMatch(
        inputBytes,
        pos,
        _userDefinedPrefix?.call(input, utf16),
      );
      if (match != null) {
        final (matchLength, replacement) = match;
        output.add(replacement);
        final start = source;
        if (alignment != null || _userDefinedPrefix != null) {
          // One trie indexes UTF-16, the other UTF-8. Alignment uses runes.
          for (var i = pos; i < pos + matchLength; i++) {
            final byte = inputBytes[i];
            if ((byte & 0xc0) == 0x80) continue;
            source++;
            utf16 += byte >= 0xf0 ? 2 : 1;
          }
        }
        if (alignment != null) {
          final count = _runeCount(replacement);
          // UAX #29 GB3 joins CR and LF. When a later space fold consumes
          // both outputs, let the last space inherit CR's source position.
          var anchor = start;
          if (foldCrLf &&
              matchLength == 1 &&
              replacement.length == 1 &&
              replacement.first == 0x20) {
            if (inputBytes[pos] == 0x0d) mappedCrEnd = pos + 1;
            if (inputBytes[pos] == 0x0a && pos == mappedCrEnd) anchor--;
          }
          if (edits != null) {
            edits.record(source - start, count, sharePrevious: anchor != start);
          } else {
            // Keep deletions as source gaps until leading whitespace has
            // been identified. Expansion boundaries stay at the source start.
            for (var i = 0; i < count; i++) {
              if (hfSource == null) {
                alignment.add((start, i == count - 1 ? source : start));
              } else {
                // HF maps positionally, then repeats the last consumed rune.
                // A contraction drops trailing inputs, including combining marks.
                alignment.add(
                  hfSource[anchor + i < source ? anchor + i : source - 1],
                );
              }
            }
          }
        }
        pos += matchLength;
      } else {
        if (alignment != null) {
          if (edits != null) {
            edits.record(1, 1);
          } else {
            alignment.add(
              hfSource == null ? (source, source + 1) : hfSource[source],
            );
          }
          source++;
        }
        // Unmatched characters pass through for lossless preservation
        final charLen = _utf8CharLength(inputBytes[pos]);
        utf16 += charLen == 4 ? 2 : 1;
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

    edits?.project(hfSource!, alignment!);
    return decodeLiteralUtf8(output.takeBytes());
  }

  /// Rule out mismatches in the first two ASCII bytes. A single-rune
  /// mapping is shared by every prefix containing that rune. A longer
  /// trie hit may hide a different match on a shorter prefix, so defer.
  bool mayStartWithAscii(String window, List<int> target) {
    if (_array.isEmpty) return true;
    final bytes = utf8.encode(window);
    // A subsequent space fold may change what follows a leading space.
    final count = target.length > 1 && target.first != 0x20 && target[1] < 0x80
        ? 2
        : 1;
    var matched = 0;
    for (var pos = 0; pos < bytes.length;) {
      final width = _utf8CharLength(bytes[pos]);
      final hit = _prefixMatch(bytes, pos, null);
      if (hit == null) {
        if (bytes[pos] != target[matched++]) return false;
        if (matched == count) return true;
      } else {
        if (hit.$1 != width) return true;
        for (final byte in hit.$2) {
          if (byte != target[matched++]) return false;
          if (matched == count) return true;
        }
      }
      pos += width;
    }
    return false;
  }

  /// HF probes the first trie leaf in a grapheme shorter than six UTF-8
  /// bytes. If that fails, or for longer clusters, it probes individual
  /// runes. A short-cluster hit consumes the whole cluster, even if the
  /// trie matched only a prefix (e.g. CR in CRLF).
  String normalizeGraphemes(
    String input, {
    required List<(int, int)?>? alignment,
    required List<(int, int)?>? source,
    required bool referenceOffsets,
  }) {
    if (_array.isEmpty || input.isEmpty) {
      if (source != null) alignment!.addAll(source);
      return input;
    }
    final bytes = utf8.encode(input);
    final output = BytesBuilder(copy: false);
    final edits = referenceOffsets && source != null ? _HfEdits() : null;
    var pos = 0;
    var index = 0;
    void emit(int end, int consumed, Uint8List? mapped) {
      if (mapped == null) {
        for (var i = pos; i < end; i++) {
          output.addByte(bytes[i]);
        }
      } else {
        output.add(mapped);
      }
      if (source != null) {
        final count = mapped == null ? 1 : _runeCount(mapped);
        if (edits == null) {
          for (var i = 0; i < count; i++) {
            alignment!.add(source[index + (i < consumed ? i : consumed - 1)]);
          }
        } else {
          edits.record(consumed, count);
        }
      }
      pos = end;
      index += consumed;
    }

    for (final stop in graphemeEnds(input)) {
      var end = pos;
      for (var i = index; i < stop; i++) {
        end += _utf8CharLength(bytes[end]);
      }
      if (stop - index > 1 && end - pos < 6) {
        final hit = _prefixMatch(bytes, pos, null, firstBefore: end);
        if (hit != null) {
          emit(end, stop - index, hit.$2);
          continue;
        }
      }
      while (pos < end) {
        final next = pos + _utf8CharLength(bytes[pos]);
        final hit = _prefixMatch(bytes, pos, null, firstBefore: next);
        emit(next, 1, hit?.$2);
      }
    }
    edits?.project(source!, alignment!);
    return decodeLiteralUtf8(output.takeBytes());
  }

  /// Longest prefix for SentencePiece. HF can request the first leaf
  /// within a bounded rune or grapheme using [firstBefore].
  ///
  /// Returns the consumed byte length and the replacement bytes.
  (int, Uint8List)? _prefixMatch(
    Uint8List input,
    int start,
    TrieMatch? symbol, {
    int? firstBefore,
  }) {
    // Protect a symbol only at the current cursor. A charsmap rule starting
    // earlier can already have consumed part of it (e.g. a combining mark).
    if (symbol != null) {
      final bytes = utf8.encode(symbol.token);
      return (bytes.length, bytes);
    }
    final arrayLen = _array.length;
    var nodePos = 0;
    var unit = _array[0];
    nodePos ^= _offset(unit);

    var longestLength = 0;
    var longestValue = 0;

    final limit = firstBefore ?? input.length;
    for (var i = start; i < limit; i++) {
      final c = input[i];
      if (firstBefore != null && c == 0) break;

      nodePos ^= c;
      if (nodePos >= arrayLen) break;

      unit = _array[nodePos];
      if (_label(unit) != c) break;

      nodePos ^= _offset(unit);

      if (_hasLeaf(unit)) {
        if (nodePos >= arrayLen) break;
        longestValue = _value(_array[nodePos]);
        longestLength = i - start + 1;
        if (firstBefore != null) break;
      }
    }

    return longestLength > 0
        ? (longestLength, _normalizedString(longestValue))
        : null;
  }

  // Count UTF-8 leading bytes in a complete sequence.
  int _runeCount(Uint8List bytes) {
    var count = 0;
    for (final byte in bytes) {
      if ((byte & 0xc0) != 0x80) count++;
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

// HF records removals on the preceding output. Leading removals have no
// preceding output and leave the initial cursor unchanged. This projection
// is independent of which trie matches produced the edits.
class _HfEdits {
  final _changes = <int>[];
  List<int>? _shared;

  void record(int consumed, int emitted, {bool sharePrevious = false}) {
    if (sharePrevious) (_shared ??= []).add(_changes.length);
    for (var i = 0; i < emitted; i++) {
      _changes.add(i < consumed ? 0 : 1);
    }
    if (emitted < consumed && _changes.isNotEmpty) {
      _changes.last += emitted - consumed;
    }
  }

  void project(List<(int, int)?> source, List<(int, int)?> alignment) {
    var cursor = 0;
    for (final edit in _changes) {
      if (edit > 0) {
        alignment.add(cursor == 0 ? (0, 0) : source[cursor - 1]);
      } else {
        alignment.add(source[cursor]);
        cursor += 1 - edit;
      }
    }
    // In the legacy pipeline a following space fold consumes both outputs.
    for (final i in _shared ?? const <int>[]) {
      alignment[i] = alignment[i - 1];
    }
  }
}
