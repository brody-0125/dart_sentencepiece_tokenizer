import 'dart:typed_data';

import '../../trie.dart';
import '../model/model_proto.dart';
import 'hf_regex.dart';
import 'precompiled_charsmap.dart';

/// SentencePiece whitespace replacement character.
const String kSpaceSymbol = '\u2581'; // ▁ (Lower One Eighth Block)

class SpNormalizer {
  final bool addDummyPrefix;
  final bool removeExtraWhitespaces;
  final bool escapeWhitespaces;
  final String normalizerName;
  final HfCompatibilityMode compatibilityMode;
  final OffsetPolicy offsetPolicy;
  final bool _nativeUnigram;
  final bool nativeBpe;
  final bool treatWhitespaceAsSuffix;
  final PrecompiledCharsmap? _charsmap;
  final Iterable<TrieMatch> Function(String)? _userDefinedMatches;

  /// The old presets cannot express dartDefault matching with HF offsets.
  /// Read [compatibilityMode] and [offsetPolicy] for all four combinations.
  HfPrecompiledMode get precompiledMode => HfPrecompiledMode.values.firstWhere(
    (m) =>
        m.compatibilityMode == compatibilityMode &&
        m.offsetPolicy == offsetPolicy,
    orElse: () => throw UnsupportedError(
      'No old preset for dartDefault matching with HF offsets',
    ),
  );

  /// HF modes also treat a missing normalizer as an identity operation.
  bool get matchNormalizedTokens =>
      compatibilityMode == HfCompatibilityMode.huggingFace;
  bool get usesOrderedPipeline =>
      operations.isNotEmpty || matchNormalizedTokens;

  /// Ordered Hugging Face normalizer operations, when present.
  final List<NormalizerOperation> operations;
  final Map<int, PrecompiledCharsmap> _compiledOperations = {};
  final Map<int, RegExp> _patterns = {};

  SpNormalizer({
    this.addDummyPrefix = true,
    this.removeExtraWhitespaces = true,
    this.escapeWhitespaces = true,
    this.normalizerName = '',
    this.compatibilityMode = HfCompatibilityMode.dartDefault,
    this.offsetPolicy = OffsetPolicy.original,
    bool nativeUnigram = false,
    this.nativeBpe = false,
    this.treatWhitespaceAsSuffix = false,
    PrecompiledCharsmap? charsmap,
    Iterable<TrieMatch> Function(String)? userDefinedMatches,
    List<NormalizerOperation> operations = const [],
  }) : _nativeUnigram = nativeUnigram,
       _charsmap = charsmap,
       _userDefinedMatches = userDefinedMatches,
       operations = List.unmodifiable(operations);

  factory SpNormalizer.fromSpec(
    NormalizerSpec spec, {
    bool nativeUnigram = false,
    Iterable<TrieMatch> Function(String)? userDefinedMatches,
    bool nativeBpe = false,
    bool treatWhitespaceAsSuffix = false,
    TrieMatch? Function(String, int)? unigramPrefix,
    TrieMatch? Function(String, int)? bpePrefix,
  }) {
    PrecompiledCharsmap? charsmap;
    final charsmapBytes = spec.operations.isEmpty
        ? spec.precompiledCharsmap
        : null;
    if (charsmapBytes != null && charsmapBytes.isNotEmpty) {
      charsmap = PrecompiledCharsmap.fromBytes(
        charsmapBytes,
        userDefinedPrefix: nativeBpe ? bpePrefix : unigramPrefix,
      );
    }
    final normalizer = SpNormalizer(
      addDummyPrefix: spec.addDummyPrefix,
      removeExtraWhitespaces: spec.removeExtraWhitespaces,
      escapeWhitespaces: spec.escapeWhitespaces,
      normalizerName: spec.name,
      compatibilityMode: spec.compatibilityMode,
      offsetPolicy: spec.offsetPolicy,
      nativeUnigram: nativeUnigram,
      nativeBpe: nativeBpe,
      treatWhitespaceAsSuffix: treatWhitespaceAsSuffix,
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
      operations.any((operation) => operation.type == 'Precompiled');

  /// Precompiled charsmap bytes for serialization.
  ///
  /// Reconstructed on demand from the parsed trie via [PrecompiledCharsmap.toBytes],
  /// avoiding duplicate storage of both raw bytes and parsed structures.
  Uint8List? get precompiledCharsmapBytes {
    if (_charsmap != null) return _charsmap.toBytes();
    for (final operation in operations) {
      if (operation.type == 'Precompiled') {
        return operation.precompiledCharsmap;
      }
    }
    return null;
  }

  // A space fold preserves the first output rune. Other regexes or
  // prepends could change it, so retain the complete search for those.
  late final PrecompiledCharsmap? _prefixProbe =
      compatibilityMode == HfCompatibilityMode.dartDefault &&
          operations.isNotEmpty &&
          operations.first.type == 'Precompiled' &&
          operations.skip(1).every(_foldsSpaces)
      ? _compiledOperations[0]
      : null;

  static bool _foldsSpaces(NormalizerOperation op) =>
      op.type == 'Replace' &&
      op.replacement == ' ' &&
      (op.pattern == ' {2,}' || op.pattern == ' +');

  /// With only prefix and escape flags, every input rune contributes one
  /// output rune. A dummy prefix depends only on the first input rune.
  /// Return null when edits could change the length of a nonempty prefix.
  int? rawProbeLength(int first, int normalizedLength) {
    if (usesOrderedPipeline ||
        nativeBpe ||
        _nativeUnigram ||
        _charsmap != null ||
        removeExtraWhitespaces) {
      return null;
    }
    return addDummyPrefix && !_isWhitespace(first)
        ? normalizedLength - 1
        : normalizedLength;
  }

  bool mayStartWith(List<int> input, int start, int end, int first) {
    if (first > 0x7f || input[start] == first) return true;
    return _prefixProbe?.mayStartWithAscii(
          String.fromCharCodes(input, start, end),
          first,
        ) ??
        true;
  }

  String normalize(String text) {
    if (text.isEmpty) return text;

    if (!usesOrderedPipeline) return _normalizeNative(text, null);
    return _normalizeOrdered(text, null).$1;
  }

  // Each stage reads the previous stage's original rune spans. A null list
  // keeps normalize() and added-token probes on a text-only path.
  (String, List<(int, int)?>?) _normalizeOrdered(
    String text,
    List<(int, int)?>? spans, {
    bool forceHfOffsets = false,
  }) {
    for (var i = 0; i < operations.length && text.isNotEmpty; i++) {
      final op = operations[i];
      switch (op.type) {
        case 'Precompiled':
          final output = spans == null ? null : <(int, int)?>[];
          final map = _compiledOperations[i]!;
          if (compatibilityMode == HfCompatibilityMode.dartDefault) {
            final next = i + 1 < operations.length ? operations[i + 1] : null;
            // Only share a CRLF anchor when both mapped spaces will be
            // collapsed by the very next step. Keep all model input intact.
            text = map.normalize(
              text,
              alignment: output,
              hfSource: spans,
              referenceOffsets: offsetPolicy == OffsetPolicy.huggingFace,
              foldCrLf: next != null && _foldsSpaces(next),
            );
          } else {
            text = map.normalizeGraphemes(
              text,
              alignment: output,
              source: spans,
              referenceOffsets:
                  forceHfOffsets || offsetPolicy == OffsetPolicy.huggingFace,
            );
          }
          spans = output;
        case 'Prepend':
          final prefix = op.replacement ?? '';
          if (spans != null && prefix.isNotEmpty) {
            spans.insertAll(0, List.filled(prefix.runes.length, spans.first));
          }
          text = prefix + text;
        case 'Replace':
          final pattern = op.pattern;
          final replacement = op.replacement;
          if (pattern == null || replacement == null) {
            throw const FormatException(
              'Replace normalizer is missing pattern or replacement',
            );
          }
          final regex = _patterns[i] ??= compileReplacePattern(
            pattern,
            compatibilityMode,
          );
          if (spans == null && !matchNormalizedTokens) {
            text = text.replaceAll(regex, replacement);
          } else {
            (text, spans) = _replace(text, spans, regex, replacement);
          }
        default:
          throw UnsupportedError(
            'Unsupported normalizer operation: ${op.type}',
          );
      }
    }
    return (text, spans);
  }

  (String, List<(int, int)?>?) _replace(
    String text,
    List<(int, int)?>? spans,
    RegExp regex,
    String replacement,
  ) {
    if (!regex.isUnicode && spans != null && text.length != spans.length) {
      return _replaceCodeUnits(text, spans, regex, replacement);
    }
    // RegExp reports UTF-16 indices. Walk forward once, even for adjacent
    // matches and zero-width insertions around supplementary characters.
    late final runes = text.runes.iterator;
    var unit = 0;
    var cursor = 0;
    var previousEnd = -1;
    late final output = <(int, int)?>[];
    late final count = replacement.runes.length;
    final result = text.replaceAllMapped(regex, (match) {
      // Oniguruma suppresses an empty match immediately after a nonempty
      // match. Keep text-only normalization and source projection in sync.
      if (regex.isUnicode &&
          match.start == previousEnd &&
          match.start == match.end) {
        return '';
      }
      previousEnd = match.end;
      if (spans == null) return replacement;
      while (unit < match.end) {
        runes.moveNext();
        if (unit < match.start) output.add(spans[cursor]);
        cursor++;
        unit += runes.currentSize;
      }
      // HF Replace attaches every emitted rune to the last consumed rune.
      // At an empty match this is the previous rune, or the start boundary.
      final anchor = cursor == 0 ? (0, 0) : spans[cursor - 1];
      for (var i = 0; i < count; i++) {
        output.add(anchor);
      }
      return replacement;
    });
    if (spans == null) return (result, null);
    if (cursor == 0 && output.isEmpty) return (text, spans);
    while (cursor < spans.length) {
      output.add(spans[cursor++]);
    }
    return (result, output);
  }

  // A Dart code-unit match can split a surrogate pair, including when a
  // zero-width match inserts text between its halves. Preserve the original
  // String.replaceAll result. Both units point back to the same input rune.
  (String, List<(int, int)?>) _replaceCodeUnits(
    String text,
    List<(int, int)?> spans,
    RegExp regex,
    String replacement,
  ) {
    final units = <(int, int)?>[];
    for (final (i, rune) in text.runes.indexed) {
      units.add(spans[i]);
      if (rune > 0xffff) units.add(spans[i]);
    }
    final output = <(int, int)?>[];
    var cursor = 0;
    final result = text.replaceAllMapped(regex, (match) {
      while (cursor < match.start) {
        output.add(units[cursor++]);
      }
      cursor = match.end;
      final anchor = cursor == 0 ? (0, 0) : units[cursor - 1];
      for (var i = 0; i < replacement.length; i++) {
        output.add(anchor);
      }
      return replacement;
    });
    if (cursor == 0 && output.isEmpty) return (text, spans);
    while (cursor < units.length) {
      output.add(units[cursor++]);
    }
    // Compact in place, including pairs reunited by a later deletion.
    var unit = 0;
    var count = 0;
    for (final rune in result.runes) {
      final first = output[unit++];
      if (rune <= 0xffff) {
        output[count++] = first;
      } else {
        final last = output[unit++];
        output[count++] = first == null || last == null
            ? first ?? last
            : (first.$1, last.$2);
      }
    }
    output.length = count;
    return (result, output);
  }

  /// Number of leading normalized runes anchored to source offset zero.
  /// Metaspace 'first' depends on HF's projection, even when the caller
  /// requests original offsets. Only that combination with a Precompiled
  /// step needs a separate projection.
  int hfPrefixLength(String input, List<(int, int)?> source) {
    if (source.isEmpty) return 0;
    if (offsetPolicy != OffsetPolicy.huggingFace &&
        _compiledOperations.isNotEmpty) {
      source = _normalizeOrdered(input, [
        for (final (i, _) in input.runes.indexed) (i, i + 1),
      ], forceHfOffsets: true).$2!;
    }
    var end = 0;
    while (end < source.length && source[end]?.$1 == 0) {
      end++;
    }
    return end;
  }

  /// Backward-compatible Unigram entry point for [normalizeWithAlignment].
  (String, List<(int, int)?>) normalizeUnigramWithAlignment(String text) =>
      normalizeWithAlignment(text);

  /// Track source rune spans before escaping spaces.
  /// The synthetic prefix is anchored after any trimmed leading whitespace.
  (String, List<(int, int)?>) normalizeWithAlignment(String text) {
    if (usesOrderedPipeline) {
      final (result, spans) = _normalizeOrdered(text, [
        for (final (i, _) in text.runes.indexed) (i, i + 1),
      ]);
      return (result, spans!);
    }
    final alignment = <(int, int)?>[];
    return (_normalizeNative(text, alignment), alignment);
  }

  String _normalizeNative(String text, List<(int, int)?>? alignment) {
    if (nativeBpe) return _normalizeBpe(text, alignment);
    var result = text;

    // Step 1: Apply precompiled charsmap normalization (NFKC-like)
    if (_charsmap case final charsmap?) {
      // Legacy BPE snapshots freeze whole segments before mapping.
      final matches = _userDefinedMatches?.call(text);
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

  // SentencePiece folds spaces between normalization units. A matched
  // symbol or a charsmap replacement is one unit, even if it expands to
  // several runes. Each output rune starts at that unit's source position.
  String _normalizeBpe(String text, List<(int, int)?>? alignment) {
    if (text.isEmpty) return '';
    final marker = escapeWhitespaces ? kSpaceSymbol.codeUnitAt(0) : 0x20;
    final output = StringBuffer();
    var prefixStart = 0;
    var leading = removeExtraWhitespaces;
    var skipSpaces = removeExtraWhitespaces;
    var trailing = 0;

    // Consume one mapped rune. A zero-width span means that the next
    // rune still belongs to this unit.
    void consume(int rune, int start, int end) {
      // Only a unit containing exactly one space moves the dummy anchor.
      if (leading && start == prefixStart && rune == 0x20 && end > start) {
        prefixStart = end;
        return;
      }
      leading = false;
      if (rune == 0x20 && skipSpaces) return;
      final value = rune == 0x20 ? marker : rune;
      output.writeCharCode(value);
      alignment?.add((start, start));
      trailing = value == marker ? trailing + 1 : 0;
      skipSpaces = removeExtraWhitespaces && rune == 0x20 && end > start;
    }

    if (_charsmap case final map?) {
      // A rule at the current cursor can consume a later symbol. Cutting
      // the input at every symbol first would prevent e + acute -> é.
      final spans = <(int, int)?>[];
      final mapped = map.normalize(text, alignment: spans);
      for (final (i, rune) in mapped.runes.indexed) {
        final (start, end) = spans[i]!;
        consume(rune, start, end);
      }
    } else {
      // Identity models have no charsmap to supply unit boundaries.
      var cursor = 0;
      var base = 0;
      void plainUntil(int end) {
        for (final rune in text.substring(cursor, end).runes) {
          consume(rune, base, base + 1);
          base++;
        }
      }

      for (final match
          in _userDefinedMatches?.call(text) ?? const <TrieMatch>[]) {
        plainUntil(match.start);
        final length = match.token.runes.length;
        for (final (i, rune) in match.token.runes.indexed) {
          consume(rune, base, i + 1 == length ? base + length : base);
        }
        base += length;
        cursor = match.end;
      }
      plainUntil(text.length);
    }

    final trim = removeExtraWhitespaces ? trailing : 0;
    final keep = output.length - trim;
    final suffix = addDummyPrefix && treatWhitespaceAsSuffix;
    // A suffix is added after trimming, unless the initial scan consumed
    // the entire input as individual spaces.
    if (removeExtraWhitespaces &&
        keep == 0 &&
        (!suffix || prefixStart == text.runes.length)) {
      alignment?.clear();
      return '';
    }
    if (alignment != null) {
      if (addDummyPrefix && !suffix) {
        alignment.insert(0, (prefixStart, prefixStart));
      }
      final count = alignment.length - trim;
      final boundary = trim > 0 ? alignment[count]!.$1 : text.runes.length;
      alignment.length = count;
      // Each next start closes the preceding span, including deleted input.
      for (var i = 0; i < count; i++) {
        final end = i + 1 < count ? alignment[i + 1]!.$1 : boundary;
        alignment[i] = (alignment[i]!.$1, end);
      }
      if (suffix) alignment.add((boundary, boundary));
    }
    final content = output.toString().substring(0, keep);
    if (!addDummyPrefix) return content;
    final dummy = String.fromCharCode(marker);
    return suffix ? content + dummy : dummy + content;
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
