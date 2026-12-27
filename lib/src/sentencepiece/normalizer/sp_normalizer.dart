import 'dart:typed_data';

import '../../trie.dart';
import '../model/model_proto.dart';
import 'precompiled_charsmap.dart';

/// SentencePiece whitespace replacement character.
const String kSpaceSymbol = '\u2581'; // ▁ (Lower One Eighth Block)

class SpNormalizer {
  final bool addDummyPrefix;
  final bool removeExtraWhitespaces;
  final bool escapeWhitespaces;
  final String normalizerName;
  final bool _nativeUnigram;
  final PrecompiledCharsmap? _charsmap;
  final Iterable<TrieMatch> Function(String)? _userDefinedMatches;
  final List<NormalizerOperation> _operations;
  final Map<int, PrecompiledCharsmap> _compiledOperations = {};

  SpNormalizer({
    this.addDummyPrefix = true,
    this.removeExtraWhitespaces = true,
    this.escapeWhitespaces = true,
    this.normalizerName = '',
    bool nativeUnigram = false,
    PrecompiledCharsmap? charsmap,
    Iterable<TrieMatch> Function(String)? userDefinedMatches,
    List<NormalizerOperation> operations = const [],
  }) : _nativeUnigram = nativeUnigram,
       _charsmap = charsmap,
       _userDefinedMatches = userDefinedMatches,
       _operations = operations;

  factory SpNormalizer.fromSpec(
    NormalizerSpec spec, {
    bool nativeUnigram = false,
    Iterable<TrieMatch> Function(String)? userDefinedMatches,
  }) {
    PrecompiledCharsmap? charsmap;
    final charsmapBytes = spec.operations.isEmpty
        ? spec.precompiledCharsmap
        : null;
    if (charsmapBytes != null && charsmapBytes.isNotEmpty) {
      charsmap = PrecompiledCharsmap.fromBytes(charsmapBytes);
    }
    final normalizer = SpNormalizer(
      addDummyPrefix: spec.addDummyPrefix,
      removeExtraWhitespaces: spec.removeExtraWhitespaces,
      escapeWhitespaces: spec.escapeWhitespaces,
      normalizerName: spec.name,
      nativeUnigram: nativeUnigram,
      charsmap: charsmap,
      userDefinedMatches: userDefinedMatches,
      operations: spec.operations,
    );
    for (var i = 0; i < spec.operations.length; i++) {
      final operation = spec.operations[i];
      if (operation.type == 'Precompiled') {
        final bytes = operation.precompiledCharsmap;
        if (bytes == null || bytes.isEmpty) {
          throw const FormatException(
            'Precompiled normalizer is missing charsmap data',
          );
        }
        normalizer._compiledOperations[i] = PrecompiledCharsmap.fromBytes(
          bytes,
        );
      }
    }
    return normalizer;
  }

  /// Whether this normalizer has a precompiled charsmap.
  bool get hasCharsmap =>
      _charsmap != null ||
      _operations.any((operation) => operation.type == 'Precompiled');

  /// Ordered Hugging Face normalizer operations, when present.
  List<NormalizerOperation> get operations => List.unmodifiable(_operations);

  /// Precompiled charsmap bytes for serialization.
  ///
  /// Reconstructed on demand from the parsed trie via [PrecompiledCharsmap.toBytes],
  /// avoiding duplicate storage of both raw bytes and parsed structures.
  Uint8List? get precompiledCharsmapBytes {
    if (_charsmap != null) return _charsmap.toBytes();
    for (final operation in _operations) {
      if (operation.type == 'Precompiled') {
        return operation.precompiledCharsmap;
      }
    }
    return null;
  }

  String normalize(String text) {
    if (text.isEmpty) return text;

    if (_operations.isNotEmpty) {
      var result = text;
      for (var i = 0; i < _operations.length; i++) {
        final operation = _operations[i];
        switch (operation.type) {
          case 'Precompiled':
            result = _compiledOperations[i]!.normalize(result);
          case 'Prepend':
            result = '${operation.replacement ?? ''}$result';
          case 'Replace':
            final pattern = operation.pattern;
            final replacement = operation.replacement;
            if (pattern == null || replacement == null) {
              throw const FormatException(
                'Replace normalizer is missing pattern or replacement',
              );
            }
            result = result.replaceAll(RegExp(pattern), replacement);
          default:
            throw UnsupportedError(
              'Unsupported normalizer operation: ${operation.type}',
            );
        }
      }
      return result;
    }

    return _normalizeNative(text, null);
  }

  /// Track native Unigram source rune spans before escaping spaces.
  /// The synthetic prefix is anchored after any trimmed leading whitespace.
  (String, List<(int, int)?>) normalizeUnigramWithAlignment(String text) {
    assert(_operations.isEmpty);
    final alignment = <(int, int)?>[];
    return (_normalizeNative(text, alignment), alignment);
  }

  String _normalizeNative(String text, List<(int, int)?>? alignment) {
    var result = text;

    // Step 1: Apply precompiled charsmap normalization (NFKC-like)
    if (_charsmap case final charsmap?) {
      // Protect native user-defined symbols from character substitutions.
      // Apply whitespace rules and dummy prefix once to the whole string.
      // Only BPE uses frozen symbols. Unigram alignment covers the entire
      // input in one pass through the charsmap.
      final matches = alignment == null
          ? _userDefinedMatches?.call(text)
          : null;
      var start = 0;
      final buffer = StringBuffer();
      for (final match in matches ?? const <TrieMatch>[]) {
        buffer.write(charsmap.normalize(text.substring(start, match.start)));
        buffer.write(match.token);
        start = match.end;
      }
      if (start == 0) {
        result = charsmap.normalize(text, alignment: alignment);
      } else {
        buffer.write(charsmap.normalize(text.substring(start)));
        result = buffer.toString();
      }
    }

    if (alignment != null && _charsmap == null) {
      final length = text.runes.length;
      for (var i = 0; i < length; i++) {
        alignment.add((i, i + 1));
      }
    }

    var prefixStart = 0;
    // Step 2: Remove extra whitespaces
    if (alignment != null && removeExtraWhitespaces) {
      for (final (i, rune) in result.runes.indexed) {
        final span = alignment[i]!;
        // A deleted source character stops the leading-space scan.
        if (!_isWhitespace(rune) || span.$1 != prefixStart) break;
        prefixStart = span.$2;
      }
    }
    if (alignment != null && _charsmap != null && alignment.isNotEmpty) {
      // Deleted input belongs to the preceding piece, including the
      // dummy prefix. Resolve gaps before collapsing intervening spaces.
      for (var i = 0; i < alignment.length; i++) {
        final span = alignment[i]!;
        final end = i + 1 < alignment.length
            ? alignment[i + 1]!.$1
            : text.runes.length;
        if (span.$2 != end) alignment[i] = (span.$1, end);
      }
    }
    if (removeExtraWhitespaces) {
      result = _collapseWhitespaces(result, alignment);
    }

    // Native Unigram adds a separate dummy even when a real leading
    // space survives. Other pipelines reuse an existing leading space.
    if (addDummyPrefix &&
        result.isNotEmpty &&
        (_nativeUnigram || !_isWhitespace(result.codeUnitAt(0)))) {
      if (alignment != null) {
        alignment.insert(0, (prefixStart, alignment.first!.$1));
      }
      result = ' $result';
    }

    // Step 4: Escape whitespaces (replace space with ▁)
    if (escapeWhitespaces) {
      result = result.replaceAll(' ', kSpaceSymbol);
      // SentencePiece trims after escaping. A literal trailing marker
      // therefore disappears too, along with its source span.
      if (_nativeUnigram && removeExtraWhitespaces) {
        var end = result.length;
        while (end > 0 &&
            result.codeUnitAt(end - 1) == kSpaceSymbol.codeUnitAt(0)) {
          end--;
        }
        if (end < result.length) {
          // Each removed marker is one UTF-16 unit and one rune.
          if (alignment != null) alignment.length -= result.length - end;
          result = result.substring(0, end);
        }
      }
    }

    return result;
  }

  String denormalize(String text) {
    if (text.isEmpty) return text;

    var result = text;

    // Step 1: Unescape whitespaces (replace ▁ with space)
    if (escapeWhitespaces) {
      result = result.replaceAll(kSpaceSymbol, ' ');
    }

    // Step 2: Remove dummy prefix
    if (addDummyPrefix && result.startsWith(' ')) {
      result = result.substring(1);
    }

    return result;
  }

  String _collapseWhitespaces(String text, List<(int, int)?>? alignment) {
    final buffer = StringBuffer();
    var read = 0;
    var write = 0;
    var spaceStart = -1;
    for (final rune in text.runes) {
      if (_isWhitespace(rune)) {
        if (write > 0 && spaceStart < 0) spaceStart = read;
      } else {
        // Emit a pending run only between two non-whitespace characters.
        if (spaceStart >= 0) {
          buffer.write(' ');
          if (alignment != null) {
            alignment[write] = (
              alignment[spaceStart]!.$1,
              alignment[read - 1]!.$2,
            );
          }
          write++;
          spaceStart = -1;
        }
        buffer.writeCharCode(rune);
        if (alignment != null) alignment[write] = alignment[read];
        write++;
      }
      read++;
    }
    alignment?.length = write;
    return buffer.toString();
  }

  bool _isWhitespace(int codeUnit) {
    // Native Unigram folds only the spaces produced by the charsmap.
    // Identity models must preserve tabs, NBSP and other non-ASCII spaces.
    if (_nativeUnigram) return codeUnit == 0x20;
    return codeUnit == 0x0009 || // Tab
        codeUnit == 0x000A || // LF
        codeUnit == 0x000B || // VT
        codeUnit == 0x000C || // FF
        codeUnit == 0x000D || // CR
        codeUnit == 0x0020 || // Space
        codeUnit == 0x00A0 || // NBSP
        codeUnit == 0x1680 || // Ogham space
        (codeUnit >= 0x2000 && codeUnit <= 0x200A) || // Various spaces
        codeUnit == 0x202F || // Narrow NBSP
        codeUnit == 0x205F || // Medium mathematical space
        codeUnit == 0x3000; // Ideographic space
  }

  @override
  String toString() =>
      'SpNormalizer('
      'addDummyPrefix: $addDummyPrefix, '
      'removeExtraWhitespaces: $removeExtraWhitespaces, '
      'escapeWhitespaces: $escapeWhitespaces, '
      'normalizerName: $normalizerName, '
      'hasCharsmap: $hasCharsmap)';
}
