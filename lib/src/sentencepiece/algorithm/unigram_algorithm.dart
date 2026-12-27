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

  UnigramAlgorithm({
    required this.vocab,
    this.byteFallback = false,
    this.fuseUnk = false,
  });

  @override
  List<int> tokenize(String text) => _tokenize(text, null);

  /// Return one normalized rune length per fused UNK, in token order.
  (List<int>, List<int>) tokenizeWithUnknownLengths(String text) {
    assert(fuseUnk && !byteFallback);
    final lengths = <int>[];
    return (_tokenize(text, lengths), lengths);
  }

  List<int> _tokenize(String text, List<int>? unknownLengths) {
    if (text.isEmpty) return [];

    final n = text.length;

    // Viterbi DP arrays
    final bestScore = Float64List(n + 1);
    final bestPrev = Int32List(n + 1);
    final bestTokenId = Int32List(n + 1);

    // Initialize with negative infinity (using min finite value)
    for (var i = 0; i <= n; i++) {
      bestScore[i] = double.negativeInfinity;
      bestPrev[i] = -1;
      bestTokenId[i] = -1;
    }
    bestScore[0] = 0.0;

    // Forward pass
    for (var i = 0; i < n; i++) {
      if (bestScore[i] == double.negativeInfinity) continue;

      // Find all matching tokens at position i
      final matches = vocab.findAllPrefixes(text, i);

      if (matches.isNotEmpty) {
        for (final match in matches) {
          final j = match.end;
          final score = bestScore[i] + vocab.getScore(match.tokenId);

          if (score > bestScore[j]) {
            bestScore[j] = score;
            bestPrev[j] = i;
            bestTokenId[j] = match.tokenId;
          }
        }
      } else if (byteFallback && vocab.hasByteFallback) {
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
        final charEnd = _getNextCharEnd(text, i);
        final score = bestScore[i] + vocab.getScore(vocab.unkId);

        if (score > bestScore[charEnd]) {
          bestScore[charEnd] = score;
          bestPrev[charEnd] = i;
          bestTokenId[charEnd] = vocab.unkId;
        }
      }
    }

    // Check if we reached the end
    if (bestScore[n] == double.negativeInfinity) {
      return _fallbackTokenize(text, unknownLengths);
    }

    // Backtrack to get tokens
    return _backtrack(text, bestPrev, bestTokenId, n, unknownLengths);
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

  /// Backtrack through the DP arrays to reconstruct the token sequence.
  List<int> _backtrack(
    String text,
    Int32List bestPrev,
    Int32List bestTokenId,
    int n,
    List<int>? unknownLengths,
  ) {
    // Reuse the predecessor array as forward links on the winning path.
    // Both paths now emit in input order without reversed token/width lists.
    var next = n;
    var pos = bestPrev[n];
    while (pos >= 0) {
      final prev = bestPrev[pos];
      bestPrev[pos] = next;
      next = pos;
      pos = prev;
    }

    final tokens = <int>[];
    for (var start = 0; start < n; start = bestPrev[start]) {
      final end = bestPrev[start];
      _emit(tokens, unknownLengths, text, start, end, bestTokenId[end]);
    }
    return tokens;
  }

  /// Fall back to longest prefixes when the scored path cannot reach the end.
  List<int> _fallbackTokenize(String text, List<int>? unknownLengths) {
    final tokens = <int>[];
    var start = 0;
    while (start < text.length) {
      final best = vocab.findLongestPrefix(text, start);
      final end = best?.end ?? _getNextCharEnd(text, start);
      final id =
          best?.tokenId ??
          (byteFallback && vocab.hasByteFallback ? -1 : vocab.unkId);
      _emit(tokens, unknownLengths, text, start, end, id);
      start = end;
    }
    return tokens;
  }

  void _emit(
    List<int> tokens,
    List<int>? lengths,
    String text,
    int start,
    int end,
    int id,
  ) {
    if (id < 0) {
      for (final byte in utf8.encode(text.substring(start, end))) {
        _append(
          tokens,
          lengths,
          vocab.valueToByteToken(byte) ?? vocab.unkId,
          1,
        );
      }
      return;
    }
    // A literal HF unknown label can span multiple runes. Ordinary unknowns
    // consume one scalar, even when represented by a surrogate pair.
    final width =
        lengths != null &&
            id == vocab.unkId &&
            end > _getNextCharEnd(text, start)
        ? text.substring(start, end).runes.length
        : 1;
    _append(tokens, lengths, id, width);
  }

  void _append(List<int> tokens, List<int>? lengths, int id, int width) {
    if (fuseUnk && id == vocab.unkId) {
      if (tokens.isNotEmpty && tokens.last == id) {
        if (lengths != null) lengths.last += width;
        return;
      }
      lengths?.add(width);
    }
    tokens.add(id);
  }
}
