import 'dart:convert';
import 'dart:typed_data';

import '../vocabulary/sp_vocabulary.dart';
import 'tokenization_algorithm.dart';

/// Unigram tokenization algorithm using Viterbi decoding.
///
/// Finds the optimal segmentation by maximizing the sum of log probabilities.
/// Used by Llama and other models trained with SentencePiece Unigram.
class UnigramAlgorithm implements TokenizationAlgorithm {
  final SpVocabulary vocab;
  final bool byteFallback;
  final bool fuseUnk;

  // HF chooses a path of vocabulary pieces first. Byte fallback applies
  // afterwards to each complete unknown run, without changing path scores.
  bool get _hfBytes => byteFallback && vocab.hfUnigramDecoder != null;
  late final double _hfUnknownScore =
      vocab.scores.reduce((a, b) => a < b ? a : b) - 10.0;

  UnigramAlgorithm({
    required this.vocab,
    this.byteFallback = false,
    this.fuseUnk = false,
  });

  @override
  List<int> tokenize(String text) {
    final ids = <int>[];
    tokenizeWithOffsets(text, (id, _, _) => ids.add(id));
    return ids;
  }

  /// Emit each ID with its half-open rune range in the normalized text.
  /// The selected path knows how much text was consumed, even for a literal
  /// byte label, a missing byte, or a run of unknown characters.
  void tokenizeWithOffsets(
    String text,
    void Function(int id, int start, int end) emit,
  ) {
    if (text.isEmpty) return;

    final path = _bestPath(text);
    var pendingStart = -1;
    var pendingEnd = 0;
    var unitStart = 0;
    var unitEnd = 0;
    final hfBytes = _hfBytes;

    void flushUnknown() {
      if (pendingStart < 0) return;
      if (hfBytes) {
        _emitHfRun(
          text.substring(unitStart, unitEnd),
          pendingStart,
          pendingEnd,
          emit,
        );
      } else {
        emit(vocab.unkId, pendingStart, pendingEnd);
      }
      pendingStart = -1;
    }

    var rune = 0;
    void append(int token, int first, int start, int end) {
      if (token == vocab.unkId && (fuseUnk || hfBytes)) {
        if (pendingStart < 0) {
          pendingStart = first;
          unitStart = start;
        }
        pendingEnd = rune;
        unitEnd = end;
        if (!fuseUnk) flushUnknown();
      } else {
        flushUnknown();
        emit(token, first, rune);
      }
    }

    for (var start = 0; start < text.length;) {
      final int end;
      final int id;
      if (path == null) {
        // An incomplete byte vocabulary can leave no scored path.
        final match = vocab.findLongestPrefix(text, start);
        end = match?.end ?? _getNextCharEnd(text, start);
        id =
            match?.tokenId ??
            (byteFallback && !hfBytes && vocab.hasByteFallback
                ? -1
                : vocab.unkId);
      } else {
        end = path.next[start];
        id = path.ids[end];
      }

      // Trie and Viterbi indices are UTF-16. The alignment uses runes.
      final first = rune;
      for (var i = start; i < end; i = _getNextCharEnd(text, i)) {
        rune++;
      }
      if (id < 0) {
        for (final byte in utf8.encode(text.substring(start, end))) {
          append(
            vocab.valueToByteToken(byte) ?? vocab.unkId,
            first,
            start,
            end,
          );
        }
      } else {
        append(id, first, start, end);
      }
      start = end;
    }
    flushUnknown();
  }

  void _emitHfRun(
    String run,
    int start,
    int end,
    void Function(int, int, int) emit,
  ) {
    // A literal unknown label is itself a valid vocabulary entry.
    if (vocab.modelPieceId(run) case final id?) {
      emit(id, start, end);
      return;
    }
    final bytes = utf8.encode(run);
    // Validate before emitting. One missing byte invalidates the whole run.
    if (bytes.any((b) => vocab.valueToByteToken(b) == null)) {
      emit(vocab.unkId, start, end);
      return;
    }
    var rune = start - 1;
    for (final byte in bytes) {
      if ((byte & 0xc0) != 0x80) rune++;
      emit(vocab.valueToByteToken(byte)!, rune, rune + 1);
    }
  }

  ({Int32List next, Int32List ids})? _bestPath(String text) {
    final n = text.length;

    // Index 0 is reachable with score 0. Other cells only need a
    // predecessor and token ID once a candidate improves their score.
    final bestScore = Float64List(n + 1)
      ..fillRange(1, n + 1, double.negativeInfinity);
    final bestPrev = Int32List(n + 1)..[0] = -1;
    final bestTokenId = Int32List(n + 1);

    final hfBytes = _hfBytes;
    final scoreBytes = !hfBytes && byteFallback && vocab.hasByteFallback;
    // Forward pass
    for (var i = 0; i < n; i++) {
      if (bestScore[i] == double.negativeInfinity) continue;

      // Find all matching tokens at position i
      final matches = vocab.findAllPrefixes(text, i);

      final charEnd = _getNextCharEnd(text, i);
      var hasSingle = false;
      for (final match in matches) {
        if (match.end == charEnd) hasSingle = true;
        final j = match.end;
        final score = bestScore[i] + vocab.getScore(match.tokenId);

        if (score > bestScore[j]) {
          bestScore[j] = score;
          bestPrev[j] = i;
          bestTokenId[j] = match.tokenId;
        }
      }
      // HF considers an unknown scalar even when a longer prefix matches.
      if (hfBytes ? hasSingle : matches.isNotEmpty) continue;
      if (scoreBytes) {
        // No matches, try byte fallback
        final byteTokens = _scoreBytes(text, i);
        if (byteTokens != null) {
          final (endPos, totalScore) = byteTokens;
          final score = bestScore[i] + totalScore;

          if (score > bestScore[endPos]) {
            bestScore[endPos] = score;
            bestPrev[endPos] = i;
            // Reconstruct bytes only on the winning path.
            bestTokenId[endPos] = -1;
          }
        }
      } else {
        // Fallback to single character as UNK
        final score =
            bestScore[i] +
            (hfBytes ? _hfUnknownScore : vocab.getScore(vocab.unkId));

        if (score > bestScore[charEnd]) {
          bestScore[charEnd] = score;
          bestPrev[charEnd] = i;
          bestTokenId[charEnd] = vocab.unkId;
        }
      }
    }

    if (bestScore[n] == double.negativeInfinity) return null;

    // Reuse the predecessor array as forward links on the winning path.
    var next = n;
    var pos = bestPrev[n];
    while (pos >= 0) {
      final prev = bestPrev[pos];
      bestPrev[pos] = next;
      next = pos;
      pos = prev;
    }
    return (next: bestPrev, ids: bestTokenId);
  }

  /// Encode a character at position as byte tokens.
  /// Returns (endPosition, totalScore) or null if a byte is missing.
  (int, double)? _scoreBytes(String text, int startIndex) {
    // Get the character at position (handle surrogate pairs)
    final charEnd = _getNextCharEnd(text, startIndex);
    final char = text.substring(startIndex, charEnd);
    final bytes = utf8.encode(char);

    var totalScore = 0.0;

    for (final byte in bytes) {
      final tokenId = vocab.valueToByteToken(byte);
      if (tokenId == null) {
        return null;
      }
      totalScore += vocab.getScore(tokenId);
    }

    return (charEnd, totalScore);
  }

  /// Get the end index of the next character (handling surrogate pairs).
  int _getNextCharEnd(String text, int start) {
    if (start >= text.length) return text.length;

    final codeUnit = text.codeUnitAt(start);
    // Check for high surrogate
    if (codeUnit >= 0xD800 && codeUnit <= 0xDBFF && start + 1 < text.length) {
      final low = text.codeUnitAt(start + 1);
      // Check for low surrogate
      if (low >= 0xDC00 && low <= 0xDFFF) {
        return start + 2;
      }
    }
    return start + 1;
  }
}
