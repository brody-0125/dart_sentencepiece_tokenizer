import 'dart:convert';
import 'dart:typed_data';

import '../../trie.dart';
import '../model/model_proto.dart';

class SpVocabulary {
  final Map<String, int> _pieceToId;
  final List<String> _idToPiece;
  Float32List _scores;
  Uint8List _types;
  final Trie _trie;
  // Only model-defined symbols participate. Runtime additions also use type 4
  // but follow the existing added-token pipeline.
  final Trie? _userDefined;
  final Int32List? _byteToId;

  final bool nativeUnigram;
  final bool nativeBpe;
  final bool fuseBpeUnknowns;
  final HfUnigramDecoder? hfUnigramDecoder;
  final int unkId;
  int bosId;
  int eosId;
  int padId;
  final String unkPiece;
  String bosPiece;
  String eosPiece;
  String padPiece;

  /// Tracks IDs of tokens added after initial vocab creation.
  final Set<int> _addedTokenIds = {};

  // Added-only rules in ordered HF mode are still available for lookup and
  // decoding. A failed rule must not reappear as a BPE or Unigram symbol.
  final Set<int> _ruleOnlyIds = {};

  /// Tracks IDs of special tokens added dynamically.
  final Set<int> _addedSpecialTokenIds = {};

  SpVocabulary._({
    required Map<String, int> pieceToId,
    required List<String> idToPiece,
    required Float32List scores,
    required Uint8List types,
    required Trie trie,
    required Trie? userDefined,
    Int32List? byteToId,
    required this.nativeUnigram,
    required this.nativeBpe,
    required this.fuseBpeUnknowns,
    required this.hfUnigramDecoder,
    required this.unkId,
    required this.bosId,
    required this.eosId,
    required this.padId,
    required this.unkPiece,
    required this.bosPiece,
    required this.eosPiece,
    required this.padPiece,
  }) : _pieceToId = pieceToId,
       _idToPiece = idToPiece,
       _scores = scores,
       _types = types,
       _trie = trie,
       _userDefined = userDefined,
       _byteToId = byteToId;

  factory SpVocabulary.fromModel(SentencePieceModel model) {
    final pieces = model.pieces;
    final spec = model.trainerSpec;
    final nativeUnigram = spec.isUnigram && spec.nativeUnigram;
    final nativeBpe = spec.isBpe && spec.nativeBpe;
    final size = pieces.length;

    final pieceToId = <String, int>{};
    // Use growable list to allow dynamic token addition
    final idToPiece = List<String>.generate(size, (_) => '', growable: true);
    final scores = Float32List(size);
    final types = Uint8List(size);
    final trie = Trie();
    Trie? userDefined;
    var unkId = spec.unkId;
    var unkPiece = spec.unkPiece;

    // Match the Viterbi ID width. Only the index is a byte; the value
    // can be any vocabulary ID, with -1 reserved for a missing byte.
    final byteToId = spec.byteFallback
        ? (Int32List(256)..fillRange(0, 256, -1))
        : null;

    for (var i = 0; i < size; i++) {
      final piece = pieces[i];
      final text = piece.piece;

      pieceToId[text] = i;
      idToPiece[i] = text;
      scores[i] = piece.score;
      types[i] = piece.type.value;

      // Native models identify UNK by piece type. The trainer's unk_id
      // can be omitted even when ID 0 is an ordinary vocabulary piece.
      if ((nativeUnigram || nativeBpe) && piece.isUnknown) {
        unkId = i;
        unkPiece = text;
      }

      // Native Unigram segments only NORMAL and USER_DEFINED pieces.
      // Reserved and UNUSED labels remain addressable by ID, and BYTE
      // pieces are still indexed separately for UTF-8 fallback below.
      if (!nativeUnigram || piece.isNormal || piece.isUserDefined) {
        trie.insert(text, i);
      }
      if ((spec.isBpe || nativeUnigram) &&
          piece.isUserDefined &&
          text.isNotEmpty) {
        (userDefined ??= Trie()).insert(text, i);
      }

      // Track byte fallback tokens
      if (byteToId != null && piece.isByte) {
        final byteValue = _extractByteValue(text);
        if (byteValue != null) {
          byteToId[byteValue] = i;
        }
      }
    }

    return SpVocabulary._(
      pieceToId: pieceToId,
      idToPiece: idToPiece,
      scores: scores,
      types: types,
      trie: trie,
      userDefined: userDefined,
      byteToId: byteToId,
      nativeUnigram: nativeUnigram,
      nativeBpe: nativeBpe,
      fuseBpeUnknowns: nativeBpe
          ? !spec.byteFallback
          : spec.isBpe && spec.fuseUnk,
      hfUnigramDecoder: spec.hfUnigramDecoder,
      unkId: unkId,
      bosId: spec.bosId,
      eosId: spec.eosId,
      padId: spec.padId,
      unkPiece: unkPiece,
      bosPiece: spec.bosPiece,
      eosPiece: spec.eosPiece,
      padPiece: spec.padPiece,
    );
  }

  int get size => _idToPiece.length;

  Trie get trie => _trie;

  TrieMatch? Function(String, int)? get unigramPrefix =>
      nativeUnigram ? _userDefined?.findLongestPrefix : null;

  TrieMatch? Function(String, int)? get bpePrefix =>
      nativeBpe ? _userDefined?.findLongestPrefix : null;

  Iterable<TrieMatch> userDefinedMatches(String text) sync* {
    final trie = _userDefined;
    if (trie == null) return;
    var end = 0;
    final runes = text.runes.iterator;
    while (runes.moveNext()) {
      if (runes.rawIndex < end) continue;
      final match = trie.findLongestPrefix(text, runes.rawIndex);
      if (match != null) {
        yield match;
        end = match.end;
      }
    }
  }

  int? modelPieceId(String text) {
    final id = _pieceToId[text];
    return _ruleOnlyIds.isNotEmpty && _ruleOnlyIds.contains(id) ? null : id;
  }

  /// A native UNKNOWN label names a fallback ID, not a literal BPE symbol.
  /// Excluding it from merges keeps each unknown at one rune until fusion.
  int? bpeSymbolId(String text) {
    final id = modelPieceId(text);
    return nativeBpe && id == unkId ? null : id;
  }

  List<int> tokenizeBpe(
    String text,
    List<int> Function(String) merge, {
    void Function(int id, int start, int end)? emit,
  }) {
    assert(emit == null || fuseBpeUnknowns);
    if (fuseBpeUnknowns && !nativeBpe) {
      return _tokenizeHfFused(text, merge, emit);
    }
    final ids = _mergeBpe(text, merge);
    if (!fuseBpeUnknowns) return ids;

    // A preserved CRLF or tab run can produce consecutive unknowns.
    // Count each unknown as one input rune, even when the input starts
    // with the literal spelling of the unknown label.
    var write = 0;
    var cursor = 0;
    for (var i = 0; i < ids.length;) {
      final start = i;
      final id = ids[i++];
      if (id == unkId) {
        while (i < ids.length && ids[i] == unkId) {
          i++;
        }
      }
      ids[write++] = id;
      if (emit != null) {
        final width = id == unkId ? i - start : idToPiece(id).runes.length;
        emit(id, cursor, cursor + width);
        cursor += width;
      }
    }
    ids.length = write;
    return ids;
  }

  // HF fuses missing input symbols before merging. A known symbol can
  // itself have unkId, so the output IDs cannot identify unknown runs.
  List<int> _tokenizeHfFused(
    String text,
    List<int> Function(String) merge,
    void Function(int, int, int)? emit,
  ) {
    final ids = <int>[];
    var cursor = 0;
    var knownStart = 0;
    int? unknownStart;

    void flushKnown(int end) {
      if (knownStart == end) return;
      for (final id in merge(text.substring(knownStart, end))) {
        ids.add(id);
        final next = cursor + idToPiece(id).runes.length;
        emit?.call(id, cursor, next);
        cursor = next;
      }
    }

    void flushUnknown() {
      if (unknownStart == null) return;
      ids.add(unkId);
      emit?.call(unkId, unknownStart!, cursor);
      unknownStart = null;
    }

    final runes = text.runes.iterator;
    while (runes.moveNext()) {
      final index = runes.rawIndex;
      if (index < knownStart) continue;
      final frozen = _userDefined?.findLongestPrefix(text, index);
      if (frozen != null) {
        flushKnown(index);
        flushUnknown();
        ids.add(frozen.tokenId);
        final next = cursor + text.substring(index, frozen.end).runes.length;
        emit?.call(frozen.tokenId, cursor, next);
        cursor = next;
        knownStart = frozen.end;
        continue;
      }

      final char = String.fromCharCode(runes.current);
      if (modelPieceId(char) != null) {
        flushUnknown();
        continue;
      }

      flushKnown(index);
      knownStart = index + char.length;
      // Keep partial byte sequences aligned to the same rune. Only
      // characters with no available byte tokens join the unknown run.
      final bytes = hasByteFallback ? utf8.encode(char) : null;
      if (bytes != null && bytes.any((b) => valueToByteToken(b) != null)) {
        flushUnknown();
        for (final byte in bytes) {
          final id = valueToByteToken(byte) ?? unkId;
          ids.add(id);
          emit?.call(id, cursor, cursor + 1);
        }
      } else {
        unknownStart ??= cursor;
      }
      cursor++;
    }
    flushKnown(text.length);
    flushUnknown();
    return ids;
  }

  /// Frozen pieces are never candidates for a merge in either direction.
  List<int> _mergeBpe(String text, List<int> Function(String) merge) {
    if (_userDefined == null) return merge(text);
    final ids = <int>[];
    var start = 0;
    for (final match in userDefinedMatches(text)) {
      if (start < match.start) {
        ids.addAll(merge(text.substring(start, match.start)));
      }
      ids.add(match.tokenId);
      start = match.end;
    }
    if (start == 0) return merge(text);
    if (start < text.length) ids.addAll(merge(text.substring(start)));
    return ids;
  }

  bool get hasByteFallback => _byteToId != null;

  int pieceToId(String piece) {
    return _pieceToId[piece] ?? unkId;
  }

  String idToPiece(int id) {
    if (id < 0 || id >= _idToPiece.length) {
      return unkPiece;
    }
    return _idToPiece[id];
  }

  double getScore(int id) {
    if (id < 0 || id >= _scores.length) {
      return double.negativeInfinity;
    }
    return _scores[id];
  }

  PieceType getType(int id) {
    if (id < 0 || id >= _types.length) {
      return PieceType.unknown;
    }
    return PieceType.fromValue(_types[id]);
  }

  bool contains(String piece) => _pieceToId.containsKey(piece);

  bool isUnk(int id) => id == unkId;
  bool isBos(int id) => id == bosId;
  bool isEos(int id) => id == eosId;
  bool isPad(int id) => id == padId;

  bool isSpecialToken(int id) {
    final type = getType(id);
    return type == PieceType.control || type == PieceType.unknown;
  }

  bool isByteToken(int id) {
    return getType(id) == PieceType.byte;
  }

  int? byteTokenToValue(int id) {
    if (!isByteToken(id)) return null;
    return _extractByteValue(idToPiece(id));
  }

  int? valueToByteToken(int byteValue) {
    if (_byteToId == null) return null;
    if (byteValue < 0 || byteValue > 255) return null;
    final id = _byteToId[byteValue];
    return id >= 0 ? id : null;
  }

  TrieMatch? findLongestPrefix(String text, [int startIndex = 0]) {
    final match = _trie.findLongestPrefix(text, startIndex);
    if (match != null && _ruleOnlyIds.contains(match.tokenId)) {
      return findAllPrefixes(text, startIndex).lastOrNull;
    }
    return match;
  }

  List<TrieMatch> findAllPrefixes(String text, [int startIndex = 0]) {
    final matches = _trie.findAllPrefixes(text, startIndex);
    if (_ruleOnlyIds.isNotEmpty) {
      matches.removeWhere((m) => _ruleOnlyIds.contains(m.tokenId));
    }
    return matches;
  }

  List<String> get pieces => List.unmodifiable(_idToPiece);

  Float32List get scores => _scores;

  /// Returns an unmodifiable map of token pieces to their IDs.
  Map<String, int> get vocabularyMap => Map.unmodifiable(_pieceToId);

  static int? _extractByteValue(String piece) {
    // Format: <0xHH>
    if (piece.length != 6) return null;
    if (!piece.startsWith('<0x') || !piece.endsWith('>')) return null;
    return int.tryParse(piece.substring(3, 5), radix: 16);
  }

  /// Add new tokens to the vocabulary.
  ///
  /// Returns the number of tokens actually added (excluding duplicates).
  int addTokens(List<String> tokens, {double score = 0.0}) {
    // Filter duplicates first to enable batch allocation
    final newTokens = <String>[];
    for (final token in tokens) {
      if (!_pieceToId.containsKey(token)) {
        newTokens.add(token);
      }
    }
    if (newTokens.isEmpty) return 0;

    // Batch-expand typed arrays once
    final oldSize = _scores.length;
    final newSize = oldSize + newTokens.length;
    final expandedScores = Float32List(newSize);
    expandedScores.setRange(0, oldSize, _scores);
    final expandedTypes = Uint8List(newSize);
    expandedTypes.setRange(0, oldSize, _types);

    for (var i = 0; i < newTokens.length; i++) {
      final token = newTokens[i];
      final id = oldSize + i;
      _pieceToId[token] = id;
      _idToPiece.add(token);
      expandedScores[id] = score;
      expandedTypes[id] = PieceType.userDefined.value;
      _trie.insert(token, id);
      _addedTokenIds.add(id);
    }

    _scores = expandedScores;
    _types = expandedTypes;
    return newTokens.length;
  }

  /// Add a special token to the vocabulary.
  ///
  /// If the token already exists, it will be marked as special.
  /// Returns the ID of the token.
  int addSpecialToken(String token, {double score = 0.0}) {
    int id;
    if (_pieceToId.containsKey(token)) {
      id = _pieceToId[token]!;
    } else {
      id = _idToPiece.length;
      _pieceToId[token] = id;
      _idToPiece.add(token);
      _scores = _expandFloat32List(_scores, score);
      _types = _expandUint8List(_types, PieceType.control.value);
      _trie.insert(token, id);
      _addedTokenIds.add(id);
    }
    _addedSpecialTokenIds.add(id);
    return id;
  }

  /// Add a tokenizer.json token while preserving its declared ID.
  void addTokenAtId(
    String token,
    int id, {
    bool special = false,
    double score = 0.0,
    bool ruleOnly = false,
  }) {
    if (id < 0) throw ArgumentError.value(id, 'id');
    final existingId = _pieceToId[token];
    if (existingId != null && existingId != id) {
      throw FormatException(
        'Added token $token has conflicting IDs: $existingId and $id',
      );
    }

    if (id >= _idToPiece.length) {
      final newSize = id + 1;
      final expandedScores = Float32List(newSize);
      expandedScores.setRange(0, _scores.length, _scores);
      final expandedTypes = Uint8List(newSize);
      expandedTypes.setRange(0, _types.length, _types);
      _scores = expandedScores;
      _types = expandedTypes;
      _idToPiece.addAll(List<String>.filled(newSize - _idToPiece.length, ''));
    }

    final existingPiece = _idToPiece[id];
    if (existingPiece.isNotEmpty && existingPiece != token) {
      throw FormatException(
        'Added token ID $id is already used by $existingPiece',
      );
    }
    _pieceToId[token] = id;
    _idToPiece[id] = token;
    _scores[id] = score;
    _types[id] = special
        ? PieceType.control.value
        : PieceType.userDefined.value;
    _trie.insert(token, id);
    _addedTokenIds.add(id);
    if (ruleOnly) _ruleOnlyIds.add(id);
    if (special) _addedSpecialTokenIds.add(id);
  }

  /// Get all dynamically added tokens.
  Map<String, int> getAddedVocab() {
    final result = <String, int>{};
    for (final id in _addedTokenIds) {
      result[_idToPiece[id]] = id;
    }
    return result;
  }

  /// Check if a token was added dynamically.
  bool isAddedToken(String token) {
    final id = _pieceToId[token];
    return id != null && _addedTokenIds.contains(id);
  }

  /// Check if an ID corresponds to a dynamically added token.
  bool isAddedTokenId(int id) => _addedTokenIds.contains(id);

  /// Check if an ID corresponds to a dynamically added special token.
  bool isAddedSpecialTokenId(int id) => _addedSpecialTokenIds.contains(id);

  Float32List _expandFloat32List(Float32List original, double newValue) {
    final expanded = Float32List(original.length + 1);
    expanded.setRange(0, original.length, original);
    expanded[original.length] = newValue;
    return expanded;
  }

  Uint8List _expandUint8List(Uint8List original, int newValue) {
    final expanded = Uint8List(original.length + 1);
    expanded.setRange(0, original.length, original);
    expanded[original.length] = newValue;
    return expanded;
  }

  @override
  String toString() => 'SpVocabulary(size: $size)';
}
