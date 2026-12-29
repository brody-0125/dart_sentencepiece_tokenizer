import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import '../hf_template.dart';
import '../model/model_proto.dart';
import '../normalizer/precompiled_charsmap.dart';
import '../sentencepiece_tokenizer.dart';

/// Known variant strings for each special token type.
const _unkTokenVariants = {'<unk>', '[UNK]'};
const _bosTokenVariants = {'<s>', '<bos>', '[BOS]'};
const _eosTokenVariants = {'</s>', '<eos>', '[EOS]'};
const _padTokenVariants = {'<pad>', '[PAD]'};

/// Read the same match rules from HF files and serialized snapshots.
List<SpAddedToken> parseAddedTokens(Object? entries) {
  if (entries == null) return const [];
  if (entries is! List) throw const FormatException('Invalid added_tokens');

  return entries.map((entry) {
    if (entry is! Map<String, dynamic> ||
        entry['id'] is! int ||
        entry['content'] is! String) {
      throw const FormatException('Invalid added token rule');
    }
    bool flag(String key, {bool fallback = false}) => switch (entry[key]) {
      null => fallback,
      final bool value => value,
      _ => throw FormatException('Invalid added token flag: $key'),
    };

    return SpAddedToken(
      id: entry['id'] as int,
      content: entry['content'] as String,
      special: flag('special'),
      singleWord: flag('single_word'),
      lstrip: flag('lstrip'),
      rstrip: flag('rstrip'),
      normalized: flag('normalized', fallback: true),
    );
  }).toList();
}

/// Metadata extracted from HuggingFace tokenizer.json sections
/// (added_tokens, normalizer, decoder, post_processor).
class _HfMetadata {
  final bool addDummyPrefix;
  final bool escapeWhitespaces;
  final bool removeExtraWhitespaces;
  final HfUnigramDecoder decoder;
  final int unkId;
  final int bosId;
  final int eosId;
  final int padId;
  final String unkPiece;
  final String bosPiece;
  final String eosPiece;
  final String padPiece;
  final bool addBosToken;
  final bool addEosToken;
  final int pairEosTokensBetweenSequences;
  final int pairTypeId;
  final int pairSpecialTypeId;
  final List<SpAddedToken> addedTokens;
  final Set<String> specialContents;
  final List<NormalizerOperation> normalizerOperations;
  final HfCompatibilityMode compatibilityMode;
  final OffsetPolicy offsetPolicy;
  final PreTokenizerSpec? preTokenizer;

  const _HfMetadata({
    this.addDummyPrefix = true,
    this.escapeWhitespaces = true,
    this.removeExtraWhitespaces = false,
    this.decoder = HfUnigramDecoder.none,
    this.unkId = 0,
    this.bosId = 1,
    this.eosId = 2,
    this.padId = -1,
    this.unkPiece = '<unk>',
    this.bosPiece = '<s>',
    this.eosPiece = '</s>',
    this.padPiece = '<pad>',
    this.addBosToken = false,
    this.addEosToken = false,
    this.pairEosTokensBetweenSequences = 1,
    this.pairTypeId = 1,
    this.pairSpecialTypeId = 1,
    this.addedTokens = const [],
    this.specialContents = const {},
    this.normalizerOperations = const [],
    required this.compatibilityMode,
    required this.offsetPolicy,
    this.preTokenizer,
  });
}

/// Loader for HuggingFace `tokenizer.json` format.
///
/// Supports SentencePiece-based BPE and Unigram models as used by Gemma,
/// Llama, XLM-R, and similar HuggingFace models. The supported
/// SentencePiece-oriented pipeline includes direct or nested `Precompiled`
/// normalizers, `Replace` operations, `WhitespaceSplit` and `Metaspace`
/// pre-tokenizers, added tokens, template special tokens, and tokenizer-level
/// padding and truncation settings.
///
/// Defaults to [HfCompatibilityMode.dartDefault] with [OffsetPolicy.original].
/// Set both options to huggingFace for HF-compatible IDs and offsets.
/// The old precompiledMode argument is accepted on its own.
class HuggingFaceTokenizerLoader {
  HuggingFaceTokenizerLoader._();

  /// Create tokenizer from HuggingFace tokenizer.json string.
  static SentencePieceTokenizer fromJsonString(
    String json, {
    SentencePieceConfig? config,
    HfCompatibilityMode? compatibilityMode,
    OffsetPolicy? offsetPolicy,
    HfPrecompiledMode? precompiledMode,
  }) {
    final data = jsonDecode(json) as Map<String, dynamic>;
    return fromMap(
      data,
      config: config,
      compatibilityMode: compatibilityMode,
      offsetPolicy: offsetPolicy,
      precompiledMode: precompiledMode,
    );
  }

  /// Create tokenizer from a pre-parsed HuggingFace tokenizer.json map.
  static SentencePieceTokenizer fromMap(
    Map<String, dynamic> data, {
    SentencePieceConfig? config,
    HfCompatibilityMode? compatibilityMode,
    OffsetPolicy? offsetPolicy,
    HfPrecompiledMode? precompiledMode,
  }) {
    final modelData = data['model'] as Map<String, dynamic>?;
    if (modelData == null) {
      throw const FormatException(
        'Missing model section in HuggingFace tokenizer JSON',
      );
    }

    // Some official SentencePiece exports omit `model.type`; the vocab shape
    // still unambiguously identifies Unigram (array) versus BPE (map).
    final modelType =
        modelData['type'] as String? ??
        switch (modelData['vocab']) {
          final List<dynamic> vocab when vocab.isNotEmpty => 'Unigram',
          final Map<String, dynamic> vocab when vocab.isNotEmpty => 'BPE',
          _ => null,
        };
    if (modelType == null) {
      throw const FormatException(
        'Missing model type in HuggingFace tokenizer JSON',
      );
    }

    if (precompiledMode != null &&
        (compatibilityMode != null || offsetPolicy != null)) {
      throw ArgumentError(
        'Use either precompiledMode or the separate compatibilityMode and offsetPolicy options.',
      );
    }
    final mode =
        compatibilityMode ??
        precompiledMode?.compatibilityMode ??
        HfCompatibilityMode.dartDefault;
    final offsets =
        offsetPolicy ?? precompiledMode?.offsetPolicy ?? OffsetPolicy.original;
    final meta = _parseMetadata(data, mode, offsets);

    final SentencePieceConfig finalConfig;
    if (config != null) {
      finalConfig = config;
    } else {
      finalConfig = SentencePieceConfig(
        hfTemplate: mode == HfCompatibilityMode.dartDefault
            ? null
            : HfTemplate.parse(
                data['post_processor'] ?? const {'type': 'TemplateProcessing'},
              ),
        addBosToken: meta.addBosToken,
        addEosToken: meta.addEosToken,
        pairEosTokensBetweenSequences: meta.pairEosTokensBetweenSequences,
        pairTypeId: meta.pairTypeId,
        pairSpecialTypeId: meta.pairSpecialTypeId,
      );
    }

    final SentencePieceModel model;
    switch (modelType) {
      case 'Unigram':
        model = _parseUnigramModel(modelData, meta);
      case 'BPE':
        model = _parseBpeModel(modelData, meta);
      default:
        throw UnsupportedError(
          'Unsupported HuggingFace model type: $modelType. '
          'Only BPE and Unigram are supported.',
        );
    }

    final tokenizer = SentencePieceTokenizer.fromModel(
      model,
      config: finalConfig,
      addedTokens: meta.addedTokens,
    );

    _applyAddedTokens(tokenizer, meta, model.vocabSize);
    _applyTokenizerSettings(tokenizer, data);

    return tokenizer;
  }

  /// Load tokenizer from HuggingFace tokenizer.json file asynchronously.
  static Future<SentencePieceTokenizer> fromJsonFile(
    String path, {
    SentencePieceConfig? config,
    HfCompatibilityMode? compatibilityMode,
    OffsetPolicy? offsetPolicy,
    HfPrecompiledMode? precompiledMode,
  }) async {
    final json = await File(path).readAsString();
    return fromJsonString(
      json,
      config: config,
      precompiledMode: precompiledMode,
      compatibilityMode: compatibilityMode,
      offsetPolicy: offsetPolicy,
    );
  }

  /// Load tokenizer from HuggingFace tokenizer.json file synchronously.
  static SentencePieceTokenizer fromJsonFileSync(
    String path, {
    SentencePieceConfig? config,
    HfCompatibilityMode? compatibilityMode,
    OffsetPolicy? offsetPolicy,
    HfPrecompiledMode? precompiledMode,
  }) {
    final json = File(path).readAsStringSync();
    return fromJsonString(
      json,
      config: config,
      precompiledMode: precompiledMode,
      compatibilityMode: compatibilityMode,
      offsetPolicy: offsetPolicy,
    );
  }

  static SentencePieceModel _parseUnigramModel(
    Map<String, dynamic> modelData,
    _HfMetadata meta,
  ) {
    final rawVocab = modelData['vocab'] as List?;
    if (rawVocab == null) {
      throw const FormatException('Missing vocab in HuggingFace Unigram model');
    }

    final unkId = modelData['unk_id'] as int? ?? meta.unkId;

    final pieces = <SentencePiece>[];
    for (var i = 0; i < rawVocab.length; i++) {
      final entry = rawVocab[i] as List;
      final piece = entry[0] as String;
      final score = (entry[1] as num).toDouble();

      PieceType type;
      if (i == unkId) {
        type = PieceType.unknown;
      } else if (meta.specialContents.contains(piece)) {
        type = PieceType.control;
      } else if (_isByteToken(piece)) {
        type = PieceType.byte;
      } else {
        type = PieceType.normal;
      }

      pieces.add(SentencePiece(piece: piece, score: score, type: type));
    }

    return SentencePieceModel(
      pieces: pieces,
      trainerSpec: _buildTrainerSpec(
        ModelType.unigram,
        meta,
        pieces.length,
        unkId,
        modelData['byte_fallback'] as bool? ?? false,
        modelData['fuse_unk'] as bool? ?? true,
      ),
      normalizerSpec: _buildNormalizerSpec(meta),
      preTokenizerSpec: meta.preTokenizer,
    );
  }

  static SentencePieceModel _parseBpeModel(
    Map<String, dynamic> modelData,
    _HfMetadata meta,
  ) {
    final rawVocab = modelData['vocab'] as Map<String, dynamic>?;
    if (rawVocab == null) {
      throw const FormatException('Missing vocab in HuggingFace BPE model');
    }

    final rawMerges = modelData['merges'] as List? ?? [];
    final byteFallback =
        modelData['byte_fallback'] as bool? ?? meta.decoder.usesBytes;

    final mergeScores = <String, double>{};
    for (var i = 0; i < rawMerges.length; i++) {
      final raw = rawMerges[i];
      final String left;
      final String right;
      if (raw is List) {
        // New HuggingFace `tokenizers` format (>= 0.20, used by recent exports
        // such as SigLIP2 and Gemma-2/3): each merge is a two-element
        // `[left, right]` array instead of a single space-joined string.
        // Skip a malformed entry rather than throw, mirroring the legacy
        // branch's `spaceIdx < 0` skip below (both drop a bad merge and move on).
        if (raw.length < 2 || raw[0] is! String || raw[1] is! String) continue;
        left = raw[0] as String;
        right = raw[1] as String;
      } else {
        // Legacy format: a single `"left right"` string.
        final mergeStr = raw as String;
        final spaceIdx = mergeStr.indexOf(' ');
        if (spaceIdx < 0) continue;
        left = mergeStr.substring(0, spaceIdx);
        right = mergeStr.substring(spaceIdx + 1);
      }
      mergeScores[left + right] = -i.toDouble();
    }

    final baseScore = -(rawMerges.length + 1).toDouble();
    final unkToken = modelData['unk_token'] as String? ?? meta.unkPiece;

    final vocabSize = rawVocab.length;
    final pieces = List<SentencePiece>.filled(
      vocabSize,
      const SentencePiece(piece: ''),
    );

    for (final entry in rawVocab.entries) {
      final piece = entry.key;
      final id = entry.value as int;

      if (id < 0 || id >= vocabSize) continue;

      PieceType type;
      if (piece == unkToken) {
        type = PieceType.unknown;
      } else if (meta.specialContents.contains(piece)) {
        type = PieceType.control;
      } else if (_isByteToken(piece)) {
        type = PieceType.byte;
      } else {
        type = PieceType.normal;
      }

      double score;
      if (type == PieceType.unknown || type == PieceType.control) {
        score = 0.0;
      } else {
        score = mergeScores[piece] ?? baseScore;
      }

      pieces[id] = SentencePiece(piece: piece, score: score, type: type);
    }

    final unkId = rawVocab[unkToken] as int? ?? meta.unkId;

    return SentencePieceModel(
      pieces: pieces,
      trainerSpec: _buildTrainerSpec(
        ModelType.bpe,
        meta,
        vocabSize,
        unkId,
        byteFallback,
        modelData['fuse_unk'] as bool? ?? false,
      ),
      normalizerSpec: _buildNormalizerSpec(meta),
      preTokenizerSpec: meta.preTokenizer,
    );
  }

  static TrainerSpec _buildTrainerSpec(
    ModelType modelType,
    _HfMetadata meta,
    int vocabSize,
    int unkId,
    bool byteFallback,
    bool fuseUnk,
  ) {
    return TrainerSpec(
      modelType: modelType,
      vocabSize: vocabSize,
      unkId: unkId,
      bosId: meta.bosId,
      eosId: meta.eosId,
      padId: meta.padId,
      unkPiece: meta.unkPiece,
      bosPiece: meta.bosPiece,
      eosPiece: meta.eosPiece,
      padPiece: meta.padPiece,
      byteFallback: byteFallback,
      fuseUnk: fuseUnk,
      hfUnigramDecoder: modelType == ModelType.unigram ? meta.decoder : null,
    );
  }

  static NormalizerSpec _buildNormalizerSpec(_HfMetadata meta) {
    return NormalizerSpec(
      name: 'identity',
      addDummyPrefix: meta.addDummyPrefix,
      removeExtraWhitespaces: meta.removeExtraWhitespaces,
      escapeWhitespaces: meta.escapeWhitespaces,
      operations: meta.normalizerOperations,
      compatibilityMode: meta.compatibilityMode,
      offsetPolicy: meta.offsetPolicy,
    );
  }

  static _HfMetadata _parseMetadata(
    Map<String, dynamic> data,
    HfCompatibilityMode compatibilityMode,
    OffsetPolicy offsetPolicy,
  ) {
    final addedTokens = parseAddedTokens(data['added_tokens']);

    // Identify special tokens from added_tokens.
    int unkId = 0;
    int bosId = 1;
    int eosId = 2;
    int padId = -1;
    String unkPiece = '<unk>';
    String bosPiece = '<s>';
    String eosPiece = '</s>';
    String padPiece = '<pad>';

    final specialContents = <String>{};
    for (final token in addedTokens) {
      if (!token.special) continue;
      specialContents.add(token.content);
      final c = token.content;
      if (_unkTokenVariants.contains(c)) {
        unkId = token.id;
        unkPiece = c;
      } else if (_bosTokenVariants.contains(c)) {
        bosId = token.id;
        bosPiece = c;
      } else if (_eosTokenVariants.contains(c)) {
        eosId = token.id;
        eosPiece = c;
      } else if (_padTokenVariants.contains(c)) {
        padId = token.id;
        padPiece = c;
      }
    }

    final normalizerData = data['normalizer'] as Map<String, dynamic>?;
    final normalizer = _parseNormalizer(normalizerData, compatibilityMode);
    final preTokenizer = _parsePreTokenizer(
      data['pre_tokenizer'] as Map<String, dynamic>?,
      provesLiteralSpacesAbsent: normalizer.provesLiteralSpacesAbsent,
    );
    var addDummyPrefix = normalizer.addDummyPrefix;
    var escapeWhitespaces = normalizer.escapeWhitespaces;
    if (preTokenizer?.useMetaspace == true) {
      // Metaspace owns whitespace markers. Keep the decoder's unescape
      // behavior, and remove its leading marker when prefixing is enabled.
      escapeWhitespaces = true;
      if (preTokenizer!.addPrefixSpace) addDummyPrefix = true;
    }

    final decoder = _decoderPolicy(data['decoder'] as Map<String, dynamic>?);

    bool addBosToken = false;
    bool addEosToken = false;
    var pairEosTokensBetweenSequences = 1;
    var pairTypeId = 1;
    var pairSpecialTypeId = 1;
    final postProcessor = data['post_processor'] as Map<String, dynamic>?;
    if (postProcessor != null) {
      final parsed = _parsePostProcessor(postProcessor, bosPiece, eosPiece);
      addBosToken = parsed.$1;
      addEosToken = parsed.$2;
      pairEosTokensBetweenSequences = parsed.$3;
      pairTypeId = parsed.$4;
      pairSpecialTypeId = parsed.$5;
    }

    return _HfMetadata(
      addDummyPrefix: addDummyPrefix,
      escapeWhitespaces: escapeWhitespaces,
      removeExtraWhitespaces: normalizer.removeExtraWhitespaces,
      decoder: decoder,
      unkId: unkId,
      bosId: bosId,
      eosId: eosId,
      padId: padId,
      unkPiece: unkPiece,
      bosPiece: bosPiece,
      eosPiece: eosPiece,
      padPiece: padPiece,
      addBosToken: addBosToken,
      addEosToken: addEosToken,
      pairEosTokensBetweenSequences: pairEosTokensBetweenSequences,
      pairTypeId: pairTypeId,
      pairSpecialTypeId: pairSpecialTypeId,
      addedTokens: addedTokens,
      specialContents: specialContents,
      normalizerOperations: normalizer.operations,
      compatibilityMode: compatibilityMode,
      offsetPolicy: offsetPolicy,
      preTokenizer: preTokenizer,
    );
  }

  static ({
    bool addDummyPrefix,
    bool escapeWhitespaces,
    bool provesLiteralSpacesAbsent,
    bool removeExtraWhitespaces,
    List<NormalizerOperation> operations,
  })
  _parseNormalizer(Map<String, dynamic>? data, HfCompatibilityMode mode) {
    if (data == null) {
      return (
        addDummyPrefix: mode == HfCompatibilityMode.dartDefault,
        escapeWhitespaces: mode == HfCompatibilityMode.dartDefault,
        provesLiteralSpacesAbsent: false,
        removeExtraWhitespaces: false,
        operations: const [],
      );
    }

    var addDummyPrefix = false;
    var escapeWhitespaces = false;
    // This is not a Hugging Face tokenizer setting.
    //
    // It is a conservative proof used only to determine whether a
    // literal-space Split is guaranteed to be a no-op after normalization.
    var provesLiteralSpacesAbsent = false;
    const removeExtraWhitespaces = false;
    final operations = <NormalizerOperation>[];

    void visit(Map<String, dynamic> normalizer) {
      final type = normalizer['type'] as String?;
      switch (type) {
        case 'Sequence':
          final rawNormalizers = normalizer['normalizers'];
          if (rawNormalizers is! List) {
            throw const FormatException(
              'Normalizer Sequence is missing normalizers',
            );
          }
          for (final raw in rawNormalizers) {
            if (raw is! Map<String, dynamic>) {
              throw const FormatException(
                'Normalizer operation must be an object',
              );
            }
            visit(raw);
          }
        case 'Precompiled':
          provesLiteralSpacesAbsent = false;
          final encoded = normalizer['precompiled_charsmap'];
          if (encoded is! String || encoded.isEmpty) {
            throw const FormatException(
              'Precompiled normalizer is missing precompiled_charsmap',
            );
          }
          final bytes = _decodeCharsmap(encoded);
          // Validate at load time so malformed data cannot degrade to identity.
          PrecompiledCharsmap.fromBytes(bytes);
          operations.add(
            NormalizerOperation(
              type: 'Precompiled',
              precompiledCharsmap: bytes,
            ),
          );
        case 'Prepend':
          final prepend = normalizer['prepend'];
          if (prepend is! String) {
            throw const FormatException(
              'Prepend normalizer is missing prepend',
            );
          }
          if (prepend == '\u2581' || prepend == ' ') addDummyPrefix = true;
          if (prepend.contains(' ')) provesLiteralSpacesAbsent = false;
          operations.add(
            NormalizerOperation(type: 'Prepend', replacement: prepend),
          );
        case 'Replace':
          final raw = _parseReplacePattern(normalizer['pattern']);
          final pattern = mode == HfCompatibilityMode.dartDefault
              ? raw
              : _hfRegex(raw);
          final replacement = normalizer['content'];
          if (replacement is! String) {
            throw const FormatException(
              'Replace normalizer is missing string content',
            );
          }
          try {
            RegExp(pattern, unicode: true);
          } on FormatException catch (error) {
            throw FormatException('Invalid Replace normalizer pattern: $error');
          }
          if (replacement == '\u2581') escapeWhitespaces = true;
          final rawPattern = normalizer['pattern'];
          final isSpacePattern =
              rawPattern is Map<String, dynamic> &&
              rawPattern.length == 1 &&
              rawPattern['String'] == ' ';
          final isMarkerPattern =
              rawPattern is Map<String, dynamic> &&
              rawPattern.length == 1 &&
              rawPattern['String'] == '\u2581';
          if (isSpacePattern && replacement == '\u2581') {
            provesLiteralSpacesAbsent = true;
          } else if (isSpacePattern ||
              replacement.contains(' ') ||
              isMarkerPattern ||
              rawPattern is Map<String, dynamic> &&
                  rawPattern['Regex'] is String) {
            provesLiteralSpacesAbsent = false;
          }
          operations.add(
            NormalizerOperation(
              type: 'Replace',
              pattern: pattern,
              replacement: replacement,
            ),
          );
        default:
          throw UnsupportedError('Unsupported Hugging Face normalizer: $type');
      }
    }

    visit(data);

    // Before 1.5, only a Precompiled step enabled the ordered pipeline.
    // Preserve the flag-only interpretation for existing Dart callers.
    final ordered =
        mode == HfCompatibilityMode.huggingFace ||
        operations.any((op) => op.type == 'Precompiled');

    return (
      addDummyPrefix: addDummyPrefix,
      escapeWhitespaces: escapeWhitespaces,
      provesLiteralSpacesAbsent: provesLiteralSpacesAbsent,
      removeExtraWhitespaces: removeExtraWhitespaces,
      operations: ordered ? List.unmodifiable(operations) : const [],
    );
  }

  static Uint8List _decodeCharsmap(String encoded) {
    try {
      return base64Decode(encoded);
    } on FormatException catch (error) {
      throw FormatException('Invalid Precompiled charsmap base64: $error');
    }
  }

  // The HF regex wildcard excludes only LF. Dart also excludes CR and
  // Unicode line separators. Use Unicode whitespace even inside classes.
  // Read escape pairs atomically so a literal backslash stays literal.
  static String _hfRegex(String pattern) {
    if (!pattern.contains('.') && !pattern.contains('\\')) return pattern;
    var inClass = false;
    final result = StringBuffer();
    for (var i = 0; i < pattern.length; i++) {
      final c = pattern[i];
      if (c == '\\' && i + 1 < pattern.length) {
        final escaped = pattern[++i];
        switch (escaped) {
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
      result.write(c == '.' && !inClass ? r'[^\n]' : c);
    }
    return result.toString();
  }

  static String _parseReplacePattern(Object? rawPattern) {
    if (rawPattern is! Map<String, dynamic>) {
      throw const FormatException('Replace normalizer is missing pattern');
    }
    final regex = rawPattern['Regex'];
    if (regex is String) return regex;
    final string = rawPattern['String'];
    if (string is String) return RegExp.escape(string);
    throw UnsupportedError(
      'Unsupported Hugging Face Replace pattern; expected Regex or String',
    );
  }

  static PreTokenizerSpec? _parsePreTokenizer(
    Map<String, dynamic>? data, {
    required bool provesLiteralSpacesAbsent,
  }) {
    if (data == null) return null;

    final type = data['type'] as String?;
    switch (type) {
      case 'Metaspace':
        return _parseMetaspace(data);
      case 'WhitespaceSplit':
        return const PreTokenizerSpec(
          whitespaceSplit: true,
          useMetaspace: false,
        );
      case 'Split':
        return _parseSplit(
          data,
          provesLiteralSpacesAbsent: provesLiteralSpacesAbsent,
        );
      case 'Sequence':
        final rawPreTokenizers = data['pretokenizers'];
        if (rawPreTokenizers is! List) {
          throw const FormatException(
            'Pre-tokenizer Sequence is missing pretokenizers',
          );
        }
        var whitespaceSplit = false;
        PreTokenizerSpec? metaspace;
        for (final raw in rawPreTokenizers) {
          if (raw is! Map<String, dynamic>) {
            throw const FormatException(
              'Pre-tokenizer operation must be an object',
            );
          }
          final childType = raw['type'] as String?;
          if (childType == 'WhitespaceSplit') {
            if (metaspace != null) {
              throw UnsupportedError(
                'WhitespaceSplit after Metaspace is unsupported',
              );
            }
            whitespaceSplit = true;
          } else if (childType == 'Metaspace') {
            if (metaspace != null) {
              throw UnsupportedError(
                'Multiple Metaspace pre-tokenizers are unsupported',
              );
            }
            metaspace = _parseMetaspace(raw);
          } else if (childType == 'Split') {
            _parseSplit(
              raw,
              provesLiteralSpacesAbsent: provesLiteralSpacesAbsent,
            );
          } else {
            throw UnsupportedError(
              'Unsupported Hugging Face pre-tokenizer: $childType',
            );
          }
        }
        if (metaspace == null) {
          return PreTokenizerSpec(
            whitespaceSplit: whitespaceSplit,
            useMetaspace: false,
          );
        }
        return PreTokenizerSpec(
          whitespaceSplit: whitespaceSplit,
          useMetaspace: true,
          addPrefixSpace: metaspace.addPrefixSpace,
          replacement: metaspace.replacement,
          split: metaspace.split,
        );
      default:
        throw UnsupportedError('Unsupported Hugging Face pre-tokenizer: $type');
    }
  }

  static PreTokenizerSpec _parseSplit(
    Map<String, dynamic> data, {
    required bool provesLiteralSpacesAbsent,
  }) {
    final pattern = data['pattern'];
    final behavior = data['behavior'] as String?;
    final invert = data['invert'] as bool? ?? false;

    // Gemma-family files (SigLIP 2's text tower among them) pair this Split
    // with a Replace normalizer that turns every space into U+2581. Hugging
    // Face normalizes before pre-tokenizing, so the delimiter is already gone
    // and the Split matches nothing -- which is why 1.3.3, with no
    // pre-tokenizer parsing at all, produced correct ids. Without that
    // normalizer the delimiter survives and the split is real, so the
    // acceptance is conditioned on it rather than on the Split alone.
    final unreachablePattern =
        provesLiteralSpacesAbsent &&
        pattern is Map &&
        pattern.length == 1 &&
        pattern['String'] == ' ';
    if (unreachablePattern && !invert) {
      return const PreTokenizerSpec(
        whitespaceSplit: false,
        useMetaspace: false,
      );
    }
    throw UnsupportedError(
      'Unsupported Hugging Face pre-tokenizer: Split with '
      'pattern=${jsonEncode(pattern)}, behavior=$behavior, invert=$invert'
      '${provesLiteralSpacesAbsent ? '' : ' (normalizer may emit literal spaces)'}',
    );
  }

  static PreTokenizerSpec _parseMetaspace(Map<String, dynamic> data) {
    final replacement = data['replacement'] as String? ?? '\u2581';
    if (replacement.isEmpty) {
      throw const FormatException('Metaspace replacement must not be empty');
    }

    final legacyPrefix = data['add_prefix_space'] as bool?;
    final scheme = data['prepend_scheme'] as String?;
    final addPrefixSpace =
        legacyPrefix ??
        switch (scheme) {
          null || 'always' || 'first' => true,
          'never' => false,
          _ => throw UnsupportedError(
            'Unsupported Metaspace prepend_scheme: $scheme',
          ),
        };

    return PreTokenizerSpec(
      addPrefixSpace: addPrefixSpace,
      replacement: replacement,
      split: data['split'] as bool? ?? true,
    );
  }

  static HfUnigramDecoder _decoderPolicy(Map<String, dynamic>? data) {
    if (data == null) return HfUnigramDecoder.none;
    var bytes = false;
    var whitespace = false;
    void visit(Map<String, dynamic> decoder) {
      switch (decoder['type']) {
        case 'ByteFallback':
          bytes = true;
        case 'Sequence':
          for (final child in decoder['decoders'] as List? ?? const []) {
            visit(child as Map<String, dynamic>);
          }
        case 'Fuse':
          break;
        default:
          // Keep the existing SentencePiece whitespace handling for
          // Metaspace and Replace/Strip pipelines.
          whitespace = true;
      }
    }

    visit(data);
    if (whitespace) {
      return bytes
          ? HfUnigramDecoder.sentencePieceWithBytes
          : HfUnigramDecoder.sentencePiece;
    }
    return bytes ? HfUnigramDecoder.byteFallback : HfUnigramDecoder.fuse;
  }

  static (bool, bool, int, int, int) _parsePostProcessor(
    Map<String, dynamic> data,
    String bosPiece,
    String eosPiece,
  ) {
    final type = data['type'] as String?;
    if (type != 'TemplateProcessing') return (false, false, 1, 1, 1);

    bool addBos = false;
    bool addEos = false;
    var pairEosCount = 0;
    var pairTypeId = 1;
    var pairSpecialTypeId = 1;

    final single = data['single'] as List?;
    if (single != null && single.isNotEmpty) {
      final first = single.first as Map<String, dynamic>;
      if (first.containsKey('SpecialToken')) {
        final st = first['SpecialToken'] as Map<String, dynamic>;
        final id = st['id'] as String?;
        if (id == bosPiece) addBos = true;
      }
      final last = single.last as Map<String, dynamic>;
      if (last.containsKey('SpecialToken')) {
        final st = last['SpecialToken'] as Map<String, dynamic>;
        final id = st['id'] as String?;
        if (id == eosPiece) addEos = true;
      }
    }

    final pair = data['pair'] as List?;
    if (pair != null) {
      for (final raw in pair) {
        if (raw is! Map<String, dynamic>) continue;
        final sequence = raw['Sequence'];
        if (sequence is Map<String, dynamic> && sequence['id'] == 'B') {
          pairTypeId = sequence['type_id'] as int? ?? pairTypeId;
        }
        final special = raw['SpecialToken'];
        if (special is Map<String, dynamic> && special['id'] == eosPiece) {
          pairEosCount++;
          pairSpecialTypeId = special['type_id'] as int? ?? pairSpecialTypeId;
        }
      }
    }

    final finalEosCount = addEos && pairEosCount > 0 ? 1 : 0;
    final eosBetween = pair == null ? 1 : pairEosCount - finalEosCount;
    return (addBos, addEos, eosBetween, pairTypeId, pairSpecialTypeId);
  }

  static void _applyAddedTokens(
    SentencePieceTokenizer tokenizer,
    _HfMetadata meta,
    int baseVocabSize,
  ) {
    final sortedTokens = [...meta.addedTokens]
      ..sort((a, b) => a.id.compareTo(b.id));
    for (final token in sortedTokens) {
      if (token.id < baseVocabSize && tokenizer.vocab.contains(token.content)) {
        continue;
      }
      tokenizer.vocab.addTokenAtId(
        token.content,
        token.id,
        special: token.special,
        ruleOnly: tokenizer.normalizer.matchNormalizedTokens,
      );
    }
  }

  static void _applyTokenizerSettings(
    SentencePieceTokenizer tokenizer,
    Map<String, dynamic> data,
  ) {
    final truncation = data['truncation'];
    if (truncation is Map<String, dynamic>) {
      final maxLength = truncation['max_length'];
      if (maxLength is! int ||
          maxLength < 0 ||
          (maxLength == 0 && !tokenizer.normalizer.matchNormalizedTokens)) {
        throw const FormatException(
          'Hugging Face truncation has invalid max_length',
        );
      }
      final stride = truncation['stride'] as int? ?? 0;
      if (stride != 0) {
        throw UnsupportedError(
          'Hugging Face truncation stride is unsupported: $stride',
        );
      }
      tokenizer.enableTruncation(
        maxLength: maxLength,
        direction: _parseTruncationDirection(truncation['direction']),
        strategy: _parseTruncationStrategy(truncation['strategy']),
      );
    }

    final padding = data['padding'];
    if (padding is Map<String, dynamic>) {
      int? length = padding['length'] as int?;
      final strategy = padding['strategy'];
      if (strategy is Map<String, dynamic>) {
        final fixedLength = strategy['Fixed'];
        if (fixedLength is int) length = fixedLength;
      }
      tokenizer.enablePadding(
        direction: _parsePaddingDirection(padding['direction']),
        length: length,
        padToMultipleOf: padding['pad_to_multiple_of'] as int?,
        padTokenId: padding['pad_id'] as int?,
        padToken: padding['pad_token'] as String?,
        padTypeId: padding['pad_type_id'] as int? ?? 0,
      );
    }
  }

  static SpPaddingDirection _parsePaddingDirection(Object? value) {
    return switch (value?.toString().toLowerCase()) {
      'left' => SpPaddingDirection.left,
      null || 'right' => SpPaddingDirection.right,
      final direction => throw UnsupportedError(
        'Unsupported Hugging Face padding direction: $direction',
      ),
    };
  }

  static SpTruncationDirection _parseTruncationDirection(Object? value) {
    return switch (value?.toString().toLowerCase()) {
      'left' => SpTruncationDirection.left,
      null || 'right' => SpTruncationDirection.right,
      final direction => throw UnsupportedError(
        'Unsupported Hugging Face truncation direction: $direction',
      ),
    };
  }

  static TruncationStrategy _parseTruncationStrategy(Object? value) {
    return switch (value?.toString().toLowerCase()) {
      null ||
      'longestfirst' ||
      'longest_first' => TruncationStrategy.longestFirst,
      'onlyfirst' || 'only_first' => TruncationStrategy.onlyFirst,
      'onlysecond' || 'only_second' => TruncationStrategy.onlySecond,
      'donottruncate' || 'do_not_truncate' => TruncationStrategy.doNotTruncate,
      final strategy => throw UnsupportedError(
        'Unsupported Hugging Face truncation strategy: $strategy',
      ),
    };
  }

  static bool _isByteToken(String piece) {
    return piece.length == 6 && piece.startsWith('<0x') && piece.endsWith('>');
  }
}
