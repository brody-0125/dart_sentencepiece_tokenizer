import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import '../encoding.dart';
import 'algorithm/bpe_algorithm.dart';
import 'algorithm/tokenization_algorithm.dart';
import 'algorithm/unigram_algorithm.dart';
import 'hf_template.dart';
import 'literal_utf8.dart';
import 'model/hf_bpe_rules.dart';
import 'model/model_proto.dart';
import 'model/sentencepiece_model.dart';
import 'normalizer/sp_normalizer.dart';
import 'streaming/text_streamer.dart';
import 'vocabulary/sp_vocabulary.dart';

export '../encoding.dart' show Encoding, TruncationStrategy;
export 'model/model_proto.dart' show ModelType;

const _kMinBatchSizeForParallel = 8;

/// Maximum input text length in characters (1MB of UTF-16 characters).
/// Prevents OOM from extremely large inputs.
const _kMaxInputLength = 500000;

/// Padding direction for batch encoding.
enum SpPaddingDirection { right, left }

/// Padding configuration for SentencePiece tokenizer.
class SpPaddingConfig {
  final SpPaddingDirection direction;
  final int? length;
  final int? padToMultipleOf;
  final int? padTokenId;
  final String? padToken;
  final int padTypeId;

  const SpPaddingConfig({
    this.direction = SpPaddingDirection.right,
    this.length,
    this.padToMultipleOf,
    this.padTokenId,
    this.padToken,
    this.padTypeId = 0,
  });
}

/// Truncation direction for encoding.
enum SpTruncationDirection { right, left }

/// Truncation configuration for SentencePiece tokenizer.
class SpTruncationConfig {
  final int maxLength;
  final SpTruncationDirection direction;
  final TruncationStrategy strategy;

  const SpTruncationConfig({
    required this.maxLength,
    this.direction = SpTruncationDirection.right,
    this.strategy = TruncationStrategy.longestFirst,
  });
}

/// Configuration for SentencePiece tokenizer.
class SentencePieceConfig {
  final bool addBosToken;
  final bool addEosToken;
  final int pairEosTokensBetweenSequences;
  final int pairTypeId;
  final int pairSpecialTypeId;

  const SentencePieceConfig({
    this.addBosToken = false,
    this.addEosToken = false,
    this.pairEosTokensBetweenSequences = 1,
    this.pairTypeId = 1,
    this.pairSpecialTypeId = 1,
  });

  /// Gemma default configuration.
  static const gemma = SentencePieceConfig(
    addBosToken: true,
    addEosToken: true,
  );

  /// Llama default configuration.
  static const llama = SentencePieceConfig(
    addBosToken: true,
    addEosToken: false,
  );
}

/// Optional template configuration without extending the 1.4.4 interface.
class HfSentencePieceConfig extends SentencePieceConfig {
  final HfTemplate? hfTemplate;
  const HfSentencePieceConfig({
    required this.hfTemplate,
    super.addBosToken,
    super.addEosToken,
    super.pairEosTokensBetweenSequences,
    super.pairTypeId,
    super.pairSpecialTypeId,
  });
}

extension TemplateConfig on SentencePieceConfig {
  HfTemplate? get hfTemplate => switch (this) {
    final HfSentencePieceConfig config => config.hfTemplate,
    _ => null,
  };
}

/// An added token declared by a Hugging Face tokenizer.json.
class SpAddedToken {
  final int id;
  final String content;
  final bool special;
  final bool singleWord;
  final bool lstrip;
  final bool rstrip;
  final bool normalized;

  const SpAddedToken({
    required this.id,
    required this.content,
    this.special = false,
    this.singleWord = false,
    this.lstrip = false,
    this.rstrip = false,
    this.normalized = true,
  });
}

/// Pure Dart SentencePiece tokenizer.
///
/// Supports both BPE (Gemma) and Unigram (Llama) algorithms. Instances can be
/// created from native SentencePiece models or by
/// `HuggingFaceTokenizerLoader` from a SentencePiece-oriented
/// `tokenizer.json` file.
class SentencePieceTokenizer {
  final SpVocabulary vocab;
  final SentencePieceConfig config;
  final SpNormalizer _normalizer;
  final TokenizationAlgorithm _algorithm;
  final ModelType modelType;
  final PreTokenizerSpec? _preTokenizer;

  /// Explicit match rules from the source tokenizer, in priority order.
  final List<SpAddedToken> addedTokenRules;

  /// Access normalizer for serialization.
  SpNormalizer get normalizer => _normalizer;

  /// Access the configured pre-tokenizer, when the source JSON defines one.
  PreTokenizerSpec? get preTokenizer => _preTokenizer;

  /// Whether this model fuses consecutive unknown tokens.
  bool get fuseUnknownTokens {
    final algorithm = _algorithm;
    return vocab.fuseBpeUnknowns ||
        (algorithm is UnigramAlgorithm && algorithm.fuseUnk);
  }

  SpPaddingConfig? _paddingConfig;
  SpTruncationConfig? _truncationConfig;

  SentencePieceTokenizer._({
    required this.vocab,
    required this.config,
    required SpNormalizer normalizer,
    required TokenizationAlgorithm algorithm,
    required this.modelType,
    required PreTokenizerSpec? preTokenizer,
    required List<SpAddedToken> addedTokens,
  }) : _normalizer = normalizer,
       _algorithm = algorithm,
       _preTokenizer = preTokenizer,
       addedTokenRules = List.unmodifiable(addedTokens);

  /// Load tokenizer from a .model file asynchronously.
  static Future<SentencePieceTokenizer> fromModelFile(
    String path, {
    SentencePieceConfig config = const SentencePieceConfig(),
  }) async {
    final model = await SentencePieceModelLoader.fromFile(path);
    return _createFromModel(model, config);
  }

  /// Load tokenizer from a .model file synchronously.
  static SentencePieceTokenizer fromModelFileSync(
    String path, {
    SentencePieceConfig config = const SentencePieceConfig(),
  }) {
    final model = SentencePieceModelLoader.fromFileSync(path);
    return _createFromModel(model, config);
  }

  /// Create tokenizer from model bytes.
  static SentencePieceTokenizer fromBytes(
    List<int> bytes, {
    SentencePieceConfig config = const SentencePieceConfig(),
  }) {
    final data = bytes is Uint8List ? bytes : Uint8List.fromList(bytes);
    final model = SentencePieceModelLoader.fromBytes(data);
    return _createFromModel(model, config);
  }

  static SentencePieceTokenizer _createFromModel(
    SentencePieceModel model,
    SentencePieceConfig config, {
    List<SpAddedToken> addedTokens = const [],
  }) {
    if (model.trainerSpec.isBpe &&
        (model.normalizerSpec.compatibilityMode ==
                HfCompatibilityMode.huggingFace) !=
            (model.trainerSpec.hfBpe != null)) {
      throw const FormatException('HF BPE requires an explicit merge table');
    }
    final vocab = SpVocabulary.fromModel(model);
    final normalizer = SpNormalizer.fromSpec(
      model.normalizerSpec,
      nativeUnigram: vocab.nativeUnigram,
      nativeBpe: vocab.nativeBpe,
      userDefinedMatches: model.trainerSpec.isBpe
          ? vocab.userDefinedMatches
          : null,
      unigramPrefix: vocab.unigramPrefix,
      bpePrefix: vocab.bpePrefix,
      treatWhitespaceAsSuffix:
          vocab.nativeBpe && model.trainerSpec.treatWhitespaceAsSuffix,
    );
    final algorithm = _createAlgorithm(model, vocab);

    return SentencePieceTokenizer._(
      vocab: vocab,
      config: config,
      normalizer: normalizer,
      algorithm: algorithm,
      modelType: model.trainerSpec.modelType,
      preTokenizer: model.preTokenizerSpec,
      addedTokens: addedTokens,
    );
  }

  /// Create tokenizer from a SentencePieceModel.
  ///
  /// This is useful for creating tokenizers from JSON deserialization
  /// or other non-file sources.
  static SentencePieceTokenizer fromModel(
    SentencePieceModel model, {
    SentencePieceConfig config = const SentencePieceConfig(),
    List<SpAddedToken> addedTokens = const [],
  }) {
    return _createFromModel(model, config, addedTokens: addedTokens);
  }

  static TokenizationAlgorithm _createAlgorithm(
    SentencePieceModel model,
    SpVocabulary vocab,
  ) {
    final byteFallback = model.trainerSpec.byteFallback;

    switch (model.trainerSpec.modelType) {
      case ModelType.bpe:
        return BpeAlgorithm(vocab: vocab, byteFallback: byteFallback);
      case ModelType.unigram:
        return UnigramAlgorithm(
          vocab: vocab,
          byteFallback: byteFallback,
          fuseUnk: model.trainerSpec.fuseUnk,
        );
      default:
        throw UnsupportedError(
          'Unsupported model type: ${model.trainerSpec.modelType}',
        );
    }
  }

  /// Get current padding configuration.
  SpPaddingConfig? get padding => _paddingConfig;

  /// Get current truncation configuration.
  SpTruncationConfig? get truncation => _truncationConfig;

  /// Enable padding with the specified configuration.
  SentencePieceTokenizer enablePadding({
    SpPaddingDirection direction = SpPaddingDirection.right,
    int? length,
    int? padToMultipleOf,
    int? padTokenId,
    String? padToken,
    int padTypeId = 0,
  }) {
    _paddingConfig = SpPaddingConfig(
      direction: direction,
      length: length,
      padToMultipleOf: padToMultipleOf,
      padTokenId: padTokenId,
      padToken: padToken,
      padTypeId: padTypeId,
    );
    return this;
  }

  /// Disable padding.
  SentencePieceTokenizer noPadding() {
    _paddingConfig = null;
    return this;
  }

  /// Enable truncation with the specified configuration.
  SentencePieceTokenizer enableTruncation({
    required int maxLength,
    SpTruncationDirection direction = SpTruncationDirection.right,
    TruncationStrategy strategy = TruncationStrategy.longestFirst,
  }) {
    _truncationConfig = SpTruncationConfig(
      maxLength: maxLength,
      direction: direction,
      strategy: strategy,
    );
    return this;
  }

  /// Disable truncation.
  SentencePieceTokenizer noTruncation() {
    _truncationConfig = null;
    return this;
  }

  /// Number of special tokens added during encoding.
  ///
  /// When [isPair] is true, calculates tokens for pair encoding:
  /// - BOS (if enabled) + configured EOS separators + EOS at end (if enabled)
  int numSpecialTokensToAdd({
    bool? addBosToken,
    bool? addEosToken,
    bool isPair = false,
  }) {
    if (config.hfTemplate case final template?
        when addBosToken == null && addEosToken == null) {
      return template.count(isPair);
    }
    var count = 0;
    final shouldAddBos = addBosToken ?? config.addBosToken;
    final shouldAddEos = addEosToken ?? config.addEosToken;

    if (shouldAddBos && vocab.bosId >= 0) count++;
    if (shouldAddEos && vocab.eosId >= 0) {
      count++; // EOS at end
      if (isPair) count += config.pairEosTokensBetweenSequences;
    }
    return count;
  }

  /// Encode text into token IDs.
  ///
  /// Throws [ArgumentError] if text exceeds maximum input length.
  Encoding encode(String text, {bool? addSpecialTokens}) {
    if (text.length > _kMaxInputLength) {
      throw ArgumentError(
        'Input text too long: ${text.length} characters exceeds maximum of $_kMaxInputLength',
      );
    }

    if (config.hfTemplate case final template?) {
      var body = _encodeSequence(text, typeId: 0, sequenceId: 0);
      final add = addSpecialTokens ?? true;
      // HF truncates the body once, before any repeated template steps.
      if (_truncationConfig case final limit?) {
        final budget = limit.maxLength - (add ? template.count(false) : 0);
        if (budget < 0) throw ArgumentError('Template exceeds maxLength');
        if (body.length > budget &&
            budget > 0 &&
            limit.strategy == TruncationStrategy.onlySecond) {
          throw ArgumentError('Missing second sequence for truncation');
        }
        if (limit.strategy != TruncationStrategy.doNotTruncate) {
          body = body.withTruncation(
            maxLength: budget,
            truncateFromEnd: limit.direction == SpTruncationDirection.right,
          );
        }
      }
      return _applyPostProcessing(
        template.apply(body, addSpecialTokens: add),
        applyTruncation: false,
        padSequenceId: template.implicitSingle ? 0 : null,
      );
    }
    final shouldAddBos = addSpecialTokens ?? config.addBosToken;
    final shouldAddEos = addSpecialTokens ?? config.addEosToken;

    final tokenized = _tokenizeWithMetadata(text);

    // Build encoding
    final builder = EncodingBuilder();

    // Add BOS token
    if (shouldAddBos && vocab.bosId >= 0) {
      builder.addSpecialToken(
        token: vocab.bosPiece,
        id: vocab.bosId,
        typeId: 0,
      );
    }

    // Add content tokens
    for (final item in tokenized) {
      builder.addToken(
        token: item.token,
        id: item.id,
        typeId: 0,
        offset: item.offset,
        wordId: item.wordId,
      );
    }

    // Add EOS token
    if (shouldAddEos && vocab.eosId >= 0) {
      builder.addSpecialToken(
        token: vocab.eosPiece,
        id: vocab.eosId,
        typeId: 0,
      );
    }

    return _applyPostProcessing(builder.build());
  }

  int _roundedPaddingTarget(int target) {
    final multiple = _paddingConfig!.padToMultipleOf;
    if (multiple == null || multiple <= 0) return target;
    final remainder = target % multiple;
    return remainder == 0 ? target : target + multiple - remainder;
  }

  Encoding _applyPostProcessing(
    Encoding encoding, {
    bool applyTruncation = true,
    int? padSequenceId,
  }) {
    var result = encoding;

    if (applyTruncation && _truncationConfig != null) {
      result = result.withTruncation(
        maxLength: _truncationConfig!.maxLength,
        truncateFromEnd:
            _truncationConfig!.direction == SpTruncationDirection.right,
        preserveSpecialTokens: true,
      );
    }

    if (_paddingConfig != null) {
      final padOnRight = _paddingConfig!.direction == SpPaddingDirection.right;
      final padTokenId =
          _paddingConfig!.padTokenId ?? (vocab.padId >= 0 ? vocab.padId : 0);
      final padToken = _paddingConfig!.padToken ?? vocab.padPiece;

      // HF rounds the requested target, even when the input is longer.
      // Keep the historical Dart single-encode rule of rounding the larger
      // of the fixed target and actual length.
      final fixed = _paddingConfig!.length;
      final target =
          fixed == null ||
              (!_normalizer.matchNormalizedTokens && result.length > fixed)
          ? result.length
          : fixed;
      result = result.withTemplatePadding(
        targetLength: _roundedPaddingTarget(target),
        padTokenId: padTokenId,
        padToken: padToken,
        padOnRight: padOnRight,
        padTypeId: _paddingConfig!.padTypeId,
        padSequenceId: padSequenceId,
      );
    }

    return result;
  }

  List<Encoding> _applyBatchPostProcessing(
    List<Encoding> encodings, {
    bool pair = false,
  }) {
    if (encodings.isEmpty) return encodings;
    var results = encodings;
    final padSequenceId = !pair && config.hfTemplate?.implicitSingle == true
        ? 0
        : null;

    if (_paddingConfig != null) {
      final padOnRight = _paddingConfig!.direction == SpPaddingDirection.right;
      final padTokenId =
          _paddingConfig!.padTokenId ?? (vocab.padId >= 0 ? vocab.padId : 0);
      final padToken = _paddingConfig!.padToken ?? vocab.padPiece;

      int targetLength;
      if (_paddingConfig!.length != null) {
        targetLength = _paddingConfig!.length!;
      } else {
        targetLength = results
            .map((e) => e.length)
            .reduce((a, b) => a > b ? a : b);
      }

      targetLength = _roundedPaddingTarget(targetLength);

      results = results
          .map(
            (e) => e.withTemplatePadding(
              targetLength: targetLength,
              padTokenId: padTokenId,
              padToken: padToken,
              padOnRight: padOnRight,
              padTypeId: _paddingConfig!.padTypeId,
              padSequenceId: padSequenceId,
            ),
          )
          .toList();
    }

    return results;
  }

  /// Encode a pair of sequences for tasks like question answering or NLI.
  ///
  /// An HF template controls the order and type IDs when configured.
  /// Otherwise the first sequence gets typeId=0 and the second gets the
  /// configured pair type ID. Special tokens are handled according to config:
  /// - BOS token (if enabled) is added at the start
  /// - Configured EOS separators (if enabled) are added between sequences,
  ///   followed by the final EOS token
  ///
  /// The [strategy] parameter controls how truncation is applied when the
  /// combined sequences exceed [maxLength]:
  /// - [TruncationStrategy.longestFirst]: Truncate the longer sequence first
  /// - [TruncationStrategy.onlyFirst]: Only truncate the first sequence
  /// - [TruncationStrategy.onlySecond]: Only truncate the second sequence
  /// - [TruncationStrategy.doNotTruncate]: Don't truncate (may exceed maxLength)
  Encoding encodePair(
    String text,
    String textPair, {
    bool? addSpecialTokens,
    int? maxLength,
    TruncationStrategy? strategy,
  }) {
    if (text.length > _kMaxInputLength) {
      throw ArgumentError(
        'First input text too long: ${text.length} characters exceeds maximum of $_kMaxInputLength',
      );
    }
    if (textPair.length > _kMaxInputLength) {
      throw ArgumentError(
        'Second input text too long: ${textPair.length} characters exceeds maximum of $_kMaxInputLength',
      );
    }

    final shouldAddBos = addSpecialTokens ?? config.addBosToken;
    final shouldAddEos = addSpecialTokens ?? config.addEosToken;
    final configuredTruncation = _truncationConfig;
    final effectiveMaxLength = maxLength ?? configuredTruncation?.maxLength;
    final effectiveStrategy =
        strategy ??
        configuredTruncation?.strategy ??
        TruncationStrategy.longestFirst;

    // Calculate number of special tokens for truncation
    var numSpecialTokens = 0;
    if (shouldAddBos && vocab.bosId >= 0) numSpecialTokens++;
    if (shouldAddEos && vocab.eosId >= 0) {
      numSpecialTokens += 1 + config.pairEosTokensBetweenSequences;
    }

    final template = config.hfTemplate;
    if (template != null) {
      numSpecialTokens = addSpecialTokens == false ? 0 : template.count(true);
    }

    // _encodeSequence never applies padding, templates or truncation.
    final encoding1 = _encodeSequence(text, typeId: 0, sequenceId: 0);
    final encoding2 = _encodeSequence(
      textPair,
      typeId: config.pairTypeId,
      sequenceId: 1,
    );

    // Apply pair truncation if maxLength is specified
    Encoding truncated1;
    Encoding truncated2;

    if (effectiveMaxLength != null &&
        _normalizer.compatibilityMode == HfCompatibilityMode.huggingFace) {
      (truncated1, truncated2) = _truncateHfPair(
        encoding1,
        encoding2,
        effectiveMaxLength - numSpecialTokens,
        effectiveStrategy,
        configuredTruncation?.direction != SpTruncationDirection.left,
      );
    } else if (effectiveMaxLength != null) {
      (truncated1, truncated2) = Encoding.truncatePair(
        encodingA: encoding1,
        encodingB: encoding2,
        maxLength: effectiveMaxLength,
        strategy: effectiveStrategy,
        numSpecialTokens: numSpecialTokens,
      );
    } else {
      truncated1 = encoding1;
      truncated2 = encoding2;
    }

    if (template != null) {
      return _applyPostProcessing(
        template.apply(
          truncated1,
          b: truncated2,
          addSpecialTokens: addSpecialTokens ?? true,
        ),
        applyTruncation: false,
      );
    }

    // Build final encoding with special tokens
    final builder = EncodingBuilder();

    // Add BOS token
    if (shouldAddBos && vocab.bosId >= 0) {
      builder.addSpecialToken(
        token: vocab.bosPiece,
        id: vocab.bosId,
        typeId: 0,
      );
    }

    // Add first sequence tokens
    for (var i = 0; i < truncated1.length; i++) {
      builder.addToken(
        token: truncated1.tokens[i],
        id: truncated1.ids[i],
        typeId: 0,
        offset: truncated1.offsets[i],
        wordId: truncated1.wordIds[i],
        sequenceId: 0,
      );
    }

    // Add separator EOS tokens (between sequences)
    for (var i = 0; i < config.pairEosTokensBetweenSequences; i++) {
      if (shouldAddEos && vocab.eosId >= 0) {
        builder.addSpecialToken(
          token: vocab.eosPiece,
          id: vocab.eosId,
          typeId: config.pairSpecialTypeId,
        );
      }
    }

    // Add second sequence tokens
    for (var i = 0; i < truncated2.length; i++) {
      builder.addToken(
        token: truncated2.tokens[i],
        id: truncated2.ids[i],
        typeId: config.pairTypeId,
        offset: truncated2.offsets[i],
        wordId: truncated2.wordIds[i],
        sequenceId: 1,
      );
    }

    // Add final EOS token
    if (shouldAddEos && vocab.eosId >= 0) {
      builder.addSpecialToken(
        token: vocab.eosPiece,
        id: vocab.eosId,
        typeId: config.pairSpecialTypeId,
      );
    }

    return _applyPostProcessing(
      builder.build(),
      applyTruncation: effectiveMaxLength == null,
    );
  }

  /// Encode a sequence without special tokens, for internal use.
  Encoding _encodeSequence(
    String text, {
    required int typeId,
    required int sequenceId,
  }) {
    final tokenized = _tokenizeWithMetadata(text);

    final builder = EncodingBuilder();
    for (final item in tokenized) {
      builder.addToken(
        token: item.token,
        id: item.id,
        typeId: typeId,
        offset: item.offset,
        wordId: item.wordId,
        sequenceId: sequenceId,
      );
    }

    return builder.build();
  }

  static (Encoding, Encoding) _truncateHfPair(
    Encoding a,
    Encoding b,
    int budget,
    TruncationStrategy strategy,
    bool fromEnd,
  ) {
    if (strategy == TruncationStrategy.doNotTruncate ||
        a.length + b.length <= budget) {
      return (a, b);
    }
    if (budget < 0) throw ArgumentError('Template exceeds maxLength');
    if (budget == 0) return (Encoding.empty(), Encoding.empty());

    int first;
    switch (strategy) {
      case TruncationStrategy.longestFirst:
        // Give an odd extra token to the originally longer input, or B
        // when tied. Preserve short inputs that fit within half the budget.
        final target = (budget + (a.length > b.length ? 1 : 0)) ~/ 2;
        first = target.clamp(budget - b.length, a.length);
      case TruncationStrategy.onlyFirst:
        first = budget - b.length;
        if (first <= 0) {
          throw ArgumentError('First sequence too short to truncate');
        }
      case TruncationStrategy.onlySecond:
        first = a.length;
        if (budget <= first) {
          throw ArgumentError('Second sequence too short to truncate');
        }
      case TruncationStrategy.doNotTruncate:
        return (a, b);
    }
    return (
      a.withTruncation(maxLength: first, truncateFromEnd: fromEnd),
      b.withTruncation(maxLength: budget - first, truncateFromEnd: fromEnd),
    );
  }

  // Defer only padding until the batch length is known. Keep the direction
  // and strategy available to encodePair and restore settings on errors.
  List<Encoding> _batch(
    List<Encoding> Function() encodeAll, {
    bool pair = false,
  }) {
    final padding = _paddingConfig;
    _paddingConfig = null;
    final List<Encoding> encodings;
    try {
      encodings = encodeAll();
    } finally {
      _paddingConfig = padding;
    }
    return _applyBatchPostProcessing(encodings, pair: pair);
  }

  /// Encode multiple text pairs.
  List<Encoding> encodePairBatch(
    List<(String, String)> textPairs, {
    bool? addSpecialTokens,
    int? maxLength,
    TruncationStrategy? strategy,
  }) => _batch(
    () => [
      for (final (a, b) in textPairs)
        encodePair(
          a,
          b,
          addSpecialTokens: addSpecialTokens,
          maxLength: maxLength,
          strategy: strategy,
        ),
    ],
    pair: true,
  );

  /// Encode multiple texts.
  List<Encoding> encodeBatch(List<String> texts, {bool? addSpecialTokens}) =>
      _batch(
        () => [
          for (final text in texts)
            encode(text, addSpecialTokens: addSpecialTokens),
        ],
      );

  /// Encode multiple texts in parallel using Isolates.
  Future<List<Encoding>> encodeBatchParallel(
    List<String> texts, {
    bool? addSpecialTokens,
    int? numWorkers,
  }) async {
    if (addedTokenRules.isNotEmpty) {
      return encodeBatch(texts, addSpecialTokens: addSpecialTokens);
    }
    if (texts.length < _kMinBatchSizeForParallel) {
      return encodeBatch(texts, addSpecialTokens: addSpecialTokens);
    }

    final workerCount = numWorkers ?? _getOptimalWorkerCount(texts.length);
    final chunkSize = (texts.length / workerCount).ceil();

    // Capture only the compact worker data and config. Reading this.config
    // inside Isolate.run would also send the live vocabulary and pair map.
    final workerConfig = config;
    final modelData = _SerializableModelData.fromTokenizer(this);
    final truncation = _truncationConfig;
    final futures = <Future<List<_EncodingData>>>[];

    for (var i = 0; i < workerCount; i++) {
      final start = i * chunkSize;
      if (start >= texts.length) break;

      final end = (start + chunkSize).clamp(0, texts.length);
      final chunk = texts.sublist(start, end);

      futures.add(
        Isolate.run(
          () => _encodeChunkInIsolate(
            chunk,
            modelData,
            workerConfig,
            addSpecialTokens,
            truncation,
          ),
        ),
      );
    }

    final results = await Future.wait(futures);

    final encodings = <Encoding>[];
    for (final chunkResults in results) {
      for (final data in chunkResults) {
        encodings.add(data.toEncoding());
      }
    }

    return _applyBatchPostProcessing(encodings);
  }

  int _getOptimalWorkerCount(int batchSize) {
    const maxWorkers = 4;
    const minItemsPerWorker = 4;

    final workersByItems = (batchSize / minItemsPerWorker).floor();
    return workersByItems.clamp(1, maxWorkers);
  }

  late final _hfSpecialIds = {
    for (final token in addedTokenRules)
      if (token.special) token.id,
  };

  late final _hfAddedPieces = {
    for (final token in addedTokenRules)
      token.id: token.normalized
          ? _normalizer.normalize(token.content)
          : token.content,
  };
  late final _hfSpecialContents = {
    for (final token in addedTokenRules)
      if (token.special) token.content,
  };

  List<String> _hfBpeTokens(List<int> ids, bool skip) {
    final tokens = <String>[];
    for (final id in ids) {
      if (id < 0 || id >= vocab.size) continue;
      final raw = vocab.idToPiece(id);
      final piece = _hfAddedPieces[id] ?? raw;
      // HF checks the decoded spelling against the registered special strings.
      if (skip &&
          (_hfSpecialContents.contains(piece) ||
              (raw == piece && vocab.isAddedSpecialTokenId(id)))) {
        continue;
      }
      tokens.add(piece);
    }
    return tokens;
  }

  /// Decode token IDs back to text.
  ///
  /// Consecutive byte tokens form a UTF-8 sequence. Malformed or incomplete
  /// sequences are decoded with replacement characters.
  String decode(List<int> ids, {bool skipSpecialTokens = true}) {
    if (vocab.hfBpe case final rules?) {
      return rules.decoder.decode(
        _hfBpeTokens(ids, skipSpecialTokens),
        streaming: false,
      );
    }
    final decoder = vocab.hfUnigramDecoder;
    // HF filters registered specials before decoding. An unk_id alone
    // does not register its spelling as a special token.
    final tokens = decoder != null && skipSpecialTokens
        ? ids.where(
            (id) =>
                !_hfSpecialIds.contains(id) && !vocab.isAddedSpecialTokenId(id),
          )
        : ids;
    if (decoder == HfUnigramDecoder.none) {
      return tokens.map(vocab.idToPiece).join(' ');
    }
    final decodeBytes = decoder == null || decoder.usesBytes;
    final buffer = StringBuffer();
    final bytes = <int>[];

    void flushBytes() {
      if (bytes.isEmpty) return;
      try {
        buffer.write(decodeLiteralUtf8(bytes, allowMalformed: decoder == null));
      } on FormatException {
        // ByteFallback replaces each byte of an invalid run.
        buffer.write('�' * bytes.length);
      }
      bytes.clear();
    }

    for (final id in tokens) {
      final byte = decodeBytes ? vocab.byteTokenToValue(id) : null;
      if (byte != null) {
        bytes.add(byte);
        continue;
      }

      // Native and legacy decoding preserve boundaries at skipped IDs.
      flushBytes();
      if (decoder != null || !skipSpecialTokens || !vocab.isSpecialToken(id)) {
        buffer.write(vocab.idToPiece(id));
      }
    }
    flushBytes();

    final text = buffer.toString();
    return decoder == null || decoder.usesWhitespaceRules
        ? _normalizer.denormalize(text)
        : text;
  }

  /// Decode multiple token ID sequences.
  List<String> decodeBatch(
    List<List<int>> idsBatch, {
    bool skipSpecialTokens = true,
  }) {
    return idsBatch
        .map((ids) => decode(ids, skipSpecialTokens: skipSpecialTokens))
        .toList();
  }

  /// Decode a stream of token IDs to a stream of text chunks.
  ///
  /// This is designed for LLM streaming output where tokens arrive one at a time.
  /// The decoder handles incomplete UTF-8 sequences from byte tokens by buffering
  /// until complete characters can be formed.
  ///
  /// Example:
  /// ```dart
  /// final textStream = tokenizer.decodeStream(llmTokenStream);
  /// await for (final chunk in textStream) {
  ///   stdout.write(chunk); // Display incrementally
  /// }
  /// ```
  Stream<String> decodeStream(
    Stream<int> tokenIds, {
    bool skipSpecialTokens = true,
  }) async* {
    final chunks = <String>[];
    final streamer = createTextStreamer(
      skipSpecialTokens: skipSpecialTokens,
      onFinalizedText: (text, {required streamEnd}) {
        if (text.isNotEmpty) chunks.add(text);
      },
    );

    await for (final id in tokenIds) {
      streamer.put(id);
      // Yield any chunks that were emitted
      while (chunks.isNotEmpty) {
        yield chunks.removeAt(0);
      }
    }

    // Flush remaining content
    streamer.end();
    while (chunks.isNotEmpty) {
      yield chunks.removeAt(0);
    }
  }

  /// Decode token IDs with a callback for each text chunk.
  ///
  /// This is useful when you want to process text incrementally without
  /// using streams (e.g., for direct UI updates).
  ///
  /// Example:
  /// ```dart
  /// tokenizer.decodeWithCallback(
  ///   tokenIds,
  ///   (chunk) => stdout.write(chunk),
  /// );
  /// ```
  void decodeWithCallback(
    List<int> ids,
    void Function(String chunk) onChunk, {
    bool skipSpecialTokens = true,
  }) {
    final streamer = createTextStreamer(
      skipSpecialTokens: skipSpecialTokens,
      onFinalizedText: (text, {required streamEnd}) {
        if (text.isNotEmpty) onChunk(text);
      },
    );

    for (final id in ids) {
      streamer.put(id);
    }
    streamer.end();
  }

  /// Create a TextStreamer for HuggingFace-compatible streaming.
  ///
  /// This is the recommended API for LLM token streaming, matching
  /// HuggingFace's `TextStreamer` interface with `put()` and `end()` methods.
  ///
  /// Example:
  /// ```dart
  /// final streamer = tokenizer.createTextStreamer(
  ///   onFinalizedText: (text, {required streamEnd}) => stdout.write(text),
  /// );
  /// for (final tokenId in llmOutput) {
  ///   streamer.put(tokenId);
  /// }
  /// streamer.end();
  /// ```
  ///
  /// [skipSpecialTokens] - Whether to skip special tokens like BOS/EOS.
  /// [skipPrompt] - Whether to skip the initial prompt tokens.
  /// [promptLength] - Number of prompt tokens to skip (when [skipPrompt] is true).
  /// [onFinalizedText] - Callback for finalized text chunks.
  TextStreamer createTextStreamer({
    bool skipSpecialTokens = true,
    bool skipPrompt = false,
    int promptLength = 1,
    OnFinalizedText? onFinalizedText,
  }) {
    return TextStreamer(
      this,
      skipSpecialTokens: skipSpecialTokens,
      skipPrompt: skipPrompt,
      promptLength: promptLength,
      onFinalizedText: onFinalizedText,
    );
  }

  /// Convert tokens to IDs.
  List<int> convertTokensToIds(List<String> tokens) {
    return tokens.map((t) => vocab.pieceToId(t)).toList();
  }

  /// Convert IDs to tokens.
  List<String> convertIdsToTokens(List<int> ids) {
    return ids.map((id) => vocab.idToPiece(id)).toList();
  }

  /// Get vocabulary size.
  int get vocabSize => vocab.size;

  /// Add new tokens to the vocabulary.
  ///
  /// Returns the number of tokens actually added (excluding duplicates).
  /// New tokens can be used in tokenization and will be recognized.
  ///
  /// ```dart
  /// final added = tokenizer.addTokens(['<custom>', '<domain>']);
  /// print('Added $added tokens');
  /// ```
  int addTokens(List<String> tokens) {
    return vocab.addTokens(tokens);
  }

  /// Add special tokens to the vocabulary.
  ///
  /// Special tokens are tokens that should be treated specially during
  /// encoding/decoding (e.g., skip in decode with skipSpecialTokens).
  ///
  /// Supported keys: 'pad_token', 'mask_token', 'sep_token', 'cls_token',
  /// or any custom key.
  ///
  /// ```dart
  /// tokenizer.addSpecialTokens({
  ///   'pad_token': '<pad>',
  ///   'mask_token': '<mask>',
  /// });
  /// ```
  int addSpecialTokens(Map<String, String> specialTokens) {
    var added = 0;
    for (final entry in specialTokens.entries) {
      final key = entry.key;
      final token = entry.value;

      final existingId = vocab.contains(token) ? vocab.pieceToId(token) : null;
      final id = vocab.addSpecialToken(token);

      // Update special token references
      switch (key) {
        case 'pad_token':
          vocab.padId = id;
          vocab.padPiece = token;
          break;
        case 'bos_token':
          vocab.bosId = id;
          vocab.bosPiece = token;
          break;
        case 'eos_token':
          vocab.eosId = id;
          vocab.eosPiece = token;
          break;
      }

      if (existingId == null) added++;
    }
    return added;
  }

  /// Get all dynamically added tokens.
  Map<String, int> getAddedVocab() => vocab.getAddedVocab();

  /// Check if a token was added dynamically.
  bool isAddedToken(String token) => vocab.isAddedToken(token);

  /// Get the full vocabulary as a map from token to ID.
  ///
  /// If [withAddedTokens] is false, only returns the original vocabulary.
  Map<String, int> getVocab({bool withAddedTokens = true}) {
    if (withAddedTokens) {
      return vocab.vocabularyMap;
    }
    // Filter out added tokens
    final result = <String, int>{};
    for (final entry in vocab.vocabularyMap.entries) {
      if (!vocab.isAddedToken(entry.key)) {
        result[entry.key] = entry.value;
      }
    }
    return result;
  }

  /// Tokenize text into token strings without creating full Encoding.
  ///
  /// This is a lightweight alternative to [encode] when you only need
  /// the token strings.
  ///
  /// ```dart
  /// final tokens = tokenizer.tokenize('Hello world');
  /// // → ['▁Hello', '▁world']
  /// ```
  List<String> tokenize(String text) {
    if (text.isEmpty) return [];
    if (text.length > _kMaxInputLength) {
      throw ArgumentError(
        'Input text too long: ${text.length} characters exceeds maximum of $_kMaxInputLength',
      );
    }

    return [for (final token in _tokenizeWithMetadata(text)) token.token];
  }

  // Compatible mode keeps the original raw candidate selection (including
  // its bounded search), since changing split points can change token IDs.
  late final _rawPatterns = _addedPatterns(false);
  late final _normalizedPatterns = _addedPatterns(true);

  _AddedPatterns _addedPatterns(bool afterNormalization) => _AddedPatterns([
    for (final token in addedTokenRules)
      if ((_normalizer.matchNormalizedTokens && token.normalized) ==
          afterNormalization)
        (
          token,
          (token.normalized
                  ? _normalizer.normalize(token.content)
                  : token.content)
              .runes
              .toList(),
        ),
  ], probeRaw: !afterNormalization);

  List<_TokenizedPiece> _tokenizeWithMetadata(String original) =>
      _splitAddedTokens(original, _rawPatterns, null);

  // Raw rules partition the input first. Ordered HF rules then operate on
  // each normalized gap, including matches inside a one-to-many expansion.
  // A normalized slice must never pass through anchored rules a second time.
  List<_TokenizedPiece> _splitAddedTokens(
    String text,
    _AddedPatterns patterns,
    List<(int, int)?>? source, {
    int prefixEnd = 0,
  }) {
    late final chars = text.runes.toList();
    final matches = patterns.all.isEmpty
        ? const <_AddedTokenMatch>[]
        : _findAddedTokenMatches(chars, patterns, probeRaw: source == null);
    if (matches.isEmpty) {
      return source == null
          ? _normalizeSegment(text, atStart: true)
          : _encodeNormalized(text, source, prefixEnd);
    }
    final result = <_TokenizedPiece>[];
    var cursor = 0;
    final hf = _normalizer.matchNormalizedTokens;
    int nextWord() => result.isEmpty ? 0 : result.last.wordId! + 1;
    void gap(int end) {
      if (cursor >= end) return;
      final part = String.fromCharCodes(chars, cursor, end);
      final pieces = source == null
          ? _normalizeSegment(part, atStart: cursor == 0)
          : _encodeNormalized(
              part,
              source.sublist(cursor, end),
              prefixEnd - cursor,
            );
      result.addAll(
        _shiftTokenOffsets(
          pieces,
          source == null ? cursor : 0,
          hf ? nextWord() : 0,
        ),
      );
    }

    for (final match in matches) {
      gap(match.start);
      final start = match.start;
      final end = match.end;
      var offset = (start, end);
      if (source != null) {
        offset = (source[start]!.$1, source[end - 1]!.$2);
      } else if (match.token.normalized && _normalizer.operations.isNotEmpty) {
        // Project the selected legacy candidate without changing its extent
        // for splitting. Explicitly stripped spaces still belong to the token.
        final (_, spans) = _normalizer.normalizeWithAlignment(
          String.fromCharCodes(chars, match.contentStart, match.contentEnd),
        );
        if (spans.isNotEmpty) {
          offset = (
            match.contentStart > start
                ? start
                : match.contentStart + spans.first!.$1,
            match.contentEnd < end ? end : match.contentStart + spans.last!.$2,
          );
        }
      }
      result.add(
        _TokenizedPiece(
          id: match.token.id,
          token: hf
              ? String.fromCharCodes(chars, start, end)
              : match.token.content,
          offset: offset,
          wordId: hf ? nextWord() : null,
        ),
      );
      cursor = end;
    }
    gap(chars.length);
    return result;
  }

  List<_TokenizedPiece> _encodeNormalized(
    String normalized,
    List<(int, int)?> source,
    int prefixEnd,
  ) {
    final chunks = _buildPipelineChunks(normalized, source, prefixEnd);
    final result = <_TokenizedPiece>[];

    for (final chunk in chunks) {
      late final runes = chunk.text.runes.toList();
      void append(int id, int start, int end) {
        result.add(
          _TokenizedPiece(
            id: id,
            token:
                _normalizer.matchNormalizedTokens &&
                    _algorithm is UnigramAlgorithm &&
                    vocab.isUnk(id)
                ? String.fromCharCodes(runes, start, end)
                : vocab.idToPiece(id),
            offset: _sourceOffset(
              chunk.alignment,
              start,
              end,
              leadingMarkerLength: chunk.leadingMarkerLength,
              includeLeadingMarker: chunk.includeLeadingMarker,
            ),
            wordId:
                chunk.wordId ?? (_normalizer.matchNormalizedTokens ? 0 : null),
          ),
        );
      }

      final algorithm = _algorithm;
      if (algorithm is UnigramAlgorithm) {
        algorithm.tokenizeWithOffsets(chunk.text, append);
        continue;
      }

      if (algorithm is BpeAlgorithm &&
          (vocab.hfBpe != null || vocab.fuseBpeUnknowns)) {
        algorithm.tokenize(chunk.text, emit: append);
        continue;
      }

      // Track the remaining bytes of each source rune for byte fallback.
      final chars = runes;
      var cursor = 0;
      var remainingBytes = 0;
      for (final id in algorithm.tokenize(chunk.text)) {
        var start = cursor;
        final fallback =
            vocab.hasByteFallback && (vocab.isByteToken(id) || vocab.isUnk(id));
        if (remainingBytes > 0 && fallback) {
          start = cursor - 1;
          remainingBytes--;
        } else {
          remainingBytes = 0;
          final tokenChars = vocab.idToPiece(id).runes.toList();
          if (_startsWith(chars, cursor, tokenChars)) {
            cursor += tokenChars.length;
          } else if (cursor < chars.length) {
            // A missing byte token can be emitted as UNK.
            if (fallback) {
              remainingBytes = switch (chars[cursor]) {
                <= 0x7f => 0,
                <= 0x7ff => 1,
                <= 0xffff => 2,
                _ => 3,
              };
            }
            cursor++;
          }
        }
        append(id, start, cursor);
      }
    }
    return result;
  }

  List<_TokenizedPiece> _shiftTokenOffsets(
    List<_TokenizedPiece> pieces,
    int offset,
    int wordOffset,
  ) {
    if (offset == 0 && wordOffset == 0) return pieces;
    return [
      for (final piece in pieces)
        _TokenizedPiece(
          id: piece.id,
          token: piece.token,
          offset: (piece.offset.$1 + offset, piece.offset.$2 + offset),
          wordId: piece.wordId == null ? null : piece.wordId! + wordOffset,
        ),
    ];
  }

  // HF selects non-overlapping leftmost-longest literals before applying
  // single_word and whitespace flags. Rejected matches remain in the gap
  // for the model. They cannot be retried as shorter added tokens.
  List<_AddedTokenMatch> _findHfAddedTokenMatches(
    List<int> chars,
    _AddedPatterns patterns,
  ) {
    final matches = <_AddedTokenMatch>[];
    var cursor = 0;
    while (cursor < chars.length) {
      SpAddedToken? best;
      var width = 0;
      for (final (token, literal) in patterns.candidates(chars[cursor])) {
        if (literal.length > width && _startsWith(chars, cursor, literal)) {
          width = literal.length;
          best = token;
        }
      }
      if (best == null) {
        cursor++;
        continue;
      }
      final contentStart = cursor;
      cursor += width;
      if (best.singleWord &&
          ((contentStart > 0 && _isWordRune(chars[contentStart - 1])) ||
              (cursor < chars.length && _isWordRune(chars[cursor])))) {
        continue;
      }
      final previousEnd = matches.isEmpty ? 0 : matches.last.end;
      var start = contentStart;
      var end = cursor;
      if (best.lstrip) {
        while (start > previousEnd && _isWhitespaceRune(chars[start - 1])) {
          start--;
        }
      }
      if (best.rstrip) {
        while (end < chars.length && _isWhitespaceRune(chars[end])) {
          end++;
        }
      }
      matches.add(
        _AddedTokenMatch(
          contentStart: contentStart,
          contentEnd: cursor,
          start: start,
          end: end,
          token: best,
        ),
      );
      cursor = end;
    }
    return matches;
  }

  List<_AddedTokenMatch> _findAddedTokenMatches(
    List<int> chars,
    _AddedPatterns patterns, {
    required bool probeRaw,
  }) {
    if (_normalizer.matchNormalizedTokens) {
      return _findHfAddedTokenMatches(chars, patterns);
    }
    final matches = <_AddedTokenMatch>[];
    var whitespaceEnd = 0;
    var cursor = 0;
    while (cursor < chars.length) {
      _AddedTokenMatch? best;
      for (final (token, tokenChars) in patterns.candidates(chars[cursor])) {
        if (tokenChars.isEmpty) continue;
        final matchStart = cursor;
        var contentStart = cursor;
        if (token.lstrip) {
          if (whitespaceEnd < cursor) whitespaceEnd = cursor;
          while (whitespaceEnd < chars.length &&
              _isWhitespaceRune(chars[whitespaceEnd])) {
            whitespaceEnd++;
          }
          contentStart = whitespaceEnd;
        }
        final contentEnd = probeRaw && token.normalized
            ? _probeNormalizedContent(chars, contentStart, tokenChars)
            : _startsWith(chars, contentStart, tokenChars)
            ? contentStart + tokenChars.length
            : null;
        if (contentEnd == null) continue;
        var end = contentEnd;
        if (token.rstrip) {
          while (end < chars.length && _isWhitespaceRune(chars[end])) {
            end++;
          }
        }
        if (token.singleWord &&
            ((contentStart > 0 && _isWordRune(chars[contentStart - 1])) ||
                (end < chars.length && _isWordRune(chars[end])))) {
          continue;
        }
        final candidate = _AddedTokenMatch(
          contentStart: contentStart,
          contentEnd: contentEnd,
          start: matchStart,
          end: end,
          token: token,
        );
        if (best == null ||
            candidate.end - candidate.start > best.end - best.start) {
          best = candidate;
        }
      }
      if (best == null) {
        cursor++;
      } else {
        matches.add(best);
        cursor = best.end;
      }
    }
    return matches;
  }

  int? _probeNormalizedContent(
    List<int> chars,
    int start,
    List<int> contentChars,
  ) {
    if (start >= chars.length) return null;
    final width = _normalizer.rawProbeLength(chars[start], contentChars.length);
    if (width != null) {
      final end = start + width;
      if (width <= 0 || end > chars.length) return null;
      final candidate = String.fromCharCodes(chars, start, end);
      return _normalizer.normalize(candidate) ==
              String.fromCharCodes(contentChars)
          ? end
          : null;
    }
    final maxLength = contentChars.length + 32;
    final endLimit = start + maxLength < chars.length
        ? start + maxLength
        : chars.length;
    if (!_normalizer.mayStartWith(chars, start, endLimit, contentChars)) {
      return null;
    }
    final content = String.fromCharCodes(contentChars);
    // Most tokens match their raw spelling. Try that fast path before the
    // bounded normalization-aware search for compatibility with normalized
    // AddedToken entries such as full-width forms.
    if (_startsWith(chars, start, contentChars)) {
      final rawEnd = start + contentChars.length;
      if (_normalizer.normalize(String.fromCharCodes(chars, start, rawEnd)) ==
          content) {
        return rawEnd;
      }
    }

    for (var end = start + 1; end <= endLimit; end++) {
      if (_normalizer.normalize(String.fromCharCodes(chars, start, end)) ==
          content) {
        return end;
      }
    }
    return null;
  }

  // The HF single_word check uses Unicode word boundaries before stripping.
  static final _word = RegExp(
    r'[\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\u200c\u200d]',
    unicode: true,
  );

  bool _isWordRune(int rune) {
    if (_normalizer.matchNormalizedTokens) {
      return _word.hasMatch(String.fromCharCode(rune));
    }
    return rune == 0x5F ||
        rune >= 0x30 && rune <= 0x39 ||
        rune >= 0x41 && rune <= 0x5A ||
        rune >= 0x61 && rune <= 0x7A ||
        rune > 0x7F && !_isWhitespaceRune(rune);
  }

  List<_TokenizedPiece> _normalizeSegment(
    String original, {
    required bool atStart,
  }) {
    final spec = _preTokenizer;
    final ordered = _normalizer.usesOrderedPipeline;
    final native =
        spec == null &&
        (_algorithm is UnigramAlgorithm || _normalizer.nativeBpe);
    late final String normalized;
    final List<(int, int)?> source;
    if (ordered || native) {
      (normalized, source) = _normalizer.normalizeWithAlignment(original);
    } else {
      // Only legacy flag-based pipelines need post-hoc alignment.
      normalized = _normalizer.normalize(original);
      source = _alignNormalizedText(
        original,
        normalized,
        normalized.runes.toList(),
      );
    }
    // A raw added token starts a new segment, but never a new input.
    // For normalized splits several runes may share the first source offset.
    final prefixEnd =
        atStart &&
            spec?.prefixFirstOnly == true &&
            _normalizer.matchNormalizedTokens
        ? _normalizer.hfPrefixLength(original, source)
        : 0;
    if (_normalizedPatterns.all.isNotEmpty) {
      return _splitAddedTokens(
        normalized,
        _normalizedPatterns,
        source,
        prefixEnd: prefixEnd,
      );
    }
    return _encodeNormalized(normalized, source, prefixEnd);
  }

  List<_PipelineChunk> _buildPipelineChunks(
    String normalized,
    List<(int, int)?> source,
    int prefixEnd,
  ) {
    final spec = _preTokenizer;
    final ordered = _normalizer.usesOrderedPipeline;
    late final chars = normalized.runes.toList();
    if (spec == null) {
      return [
        _PipelineChunk(text: normalized, alignment: source, wordId: null),
      ];
    }

    final chunks = <_PipelineChunk>[];
    final hf = _normalizer.matchNormalizedTokens;
    final hfFirst = hf && spec.prefixFirstOnly;
    void appendMetaspace(
      List<int> chars,
      List<(int, int)?> source, {
      required bool atStart,
    }) {
      final replacement = spec.replacement.runes.toList();
      final transformedChars = <int>[];
      final transformedAlignment = <(int, int)?>[];
      for (var i = 0; i < chars.length; i++) {
        // Hugging Face's Metaspace replaces only U+0020 (`normalized.replace(
        // ' ', replacement)`). Tabs, newlines and NBSP stay literal characters
        // for the vocabulary / byte fallback; anything the normalizer maps to a
        // space (a Precompiled charsmap, a Replace) is a space by now.
        if (chars[i] == 0x20) {
          transformedChars.addAll(replacement);
          transformedAlignment.addAll(
            List<(int, int)?>.filled(replacement.length, source[i]),
          );
        } else {
          transformedChars.add(chars[i]);
          transformedAlignment.add(source[i]);
        }
      }
      if (spec.addPrefixSpace &&
          (!hfFirst || atStart) &&
          transformedChars.isNotEmpty &&
          !_startsWith(transformedChars, 0, replacement)) {
        transformedChars.insertAll(0, replacement);
        transformedAlignment.insertAll(
          0,
          List<(int, int)?>.filled(
            replacement.length,
            ordered ? transformedAlignment.first : null,
          ),
        );
      }

      if (!spec.split) {
        chunks.add(
          _PipelineChunk(
            text: String.fromCharCodes(transformedChars),
            alignment: transformedAlignment,
            wordId: chunks.length,
            leadingMarkerLength: _startsWith(transformedChars, 0, replacement)
                ? replacement.length
                : 0,
            includeLeadingMarker: true,
          ),
        );
      } else {
        var start = 0;
        while (start < transformedChars.length) {
          var markerStart = start;
          if (_startsWith(transformedChars, markerStart, replacement)) {
            markerStart += replacement.length;
          }
          var end = markerStart;
          while (end < transformedChars.length &&
              !_startsWith(transformedChars, end, replacement)) {
            end++;
          }
          // A marker with nothing after it (a run of spaces, a trailing space)
          // is a chunk of its own, as in Hugging Face's `MergedWithNext` split.
          if (end > markerStart || markerStart != start) {
            final chunkStart = markerStart == start
                ? start
                : markerStart - replacement.length;
            final chunkChars = transformedChars.sublist(chunkStart, end);
            chunks.add(
              _PipelineChunk(
                text: String.fromCharCodes(chunkChars),
                alignment: transformedAlignment.sublist(chunkStart, end),
                wordId: chunks.length,
                leadingMarkerLength: markerStart == start
                    ? 0
                    : replacement.length,
                includeLeadingMarker: true,
              ),
            );
          }
          start = end;
        }
      }
    }

    if (spec.whitespaceSplit) {
      final startsWithWhitespace =
          chars.isNotEmpty && _isWhitespaceRune(chars.first);
      var i = 0;
      var wordIndex = 0;
      while (i < chars.length) {
        while (i < chars.length && _isWhitespaceRune(chars[i])) {
          i++;
        }
        if (i >= chars.length) break;
        final wordChars = <int>[];
        final wordAlignment = <(int, int)?>[];
        while (i < chars.length && !_isWhitespaceRune(chars[i])) {
          wordChars.add(chars[i]);
          wordAlignment.add(source[i]);
          i++;
        }
        if (hf && spec.useMetaspace) {
          // Apply both operations in order. A literal marker in a word
          // participates in splitting even if prefixing is disabled.
          appendMetaspace(
            wordChars,
            wordAlignment,
            atStart: i - wordChars.length < prefixEnd,
          );
          continue;
        }
        final wordStart = wordAlignment.first;
        if (spec.useMetaspace &&
            _startsWith(wordChars, 0, spec.replacement.runes.toList())) {
          final markerLength = spec.replacement.runes.length;
          wordChars.removeRange(0, markerLength);
          wordAlignment.removeRange(0, markerLength);
        }
        final addMarker =
            spec.addPrefixSpace ||
            wordIndex > 0 ||
            (wordIndex == 0 && startsWithWhitespace);
        final marker = spec.useMetaspace && addMarker
            ? spec.replacement.runes.toList()
            : const <int>[];
        chunks.add(
          _PipelineChunk(
            text: String.fromCharCodes([...marker, ...wordChars]),
            alignment: [
              ...List<(int, int)?>.filled(
                marker.length,
                ordered ? wordStart : null,
              ),
              ...wordAlignment,
            ],
            wordId: wordIndex,
            leadingMarkerLength: marker.length,
            includeLeadingMarker: ordered,
          ),
        );
        wordIndex++;
      }
    } else if (spec.useMetaspace) {
      appendMetaspace(chars, source, atStart: prefixEnd > 0);
    } else {
      // A pre-tokenizer that neither splits on whitespace nor applies metaspace
      // still ran and produced one piece covering the whole input, so that
      // piece is word 0. Hugging Face does the same (`word_idx.or(Some(idx))`
      // in `PreTokenizedString::into_encoding`); only the `spec == null` case
      // above, where the file declares no pre-tokenizer, leaves the id unset.
      chunks.add(
        _PipelineChunk(text: normalized, alignment: source, wordId: 0),
      );
    }
    return chunks;
  }

  List<(int, int)?> _alignNormalizedText(
    String original,
    String normalized,
    List<int> target,
  ) {
    // Without a charsmap or whitespace folding, escaping spaces is one-to-one.
    // Only the optional dummy prefix can change the length (by one BMP char).
    if (original == normalized ||
        (!_normalizer.hasCharsmap &&
            !_normalizer.removeExtraWhitespaces &&
            _normalizer.operations.isEmpty)) {
      final prefixLength = normalized.length - original.length;
      final runeCount = target.length - prefixLength;
      return [
        if (prefixLength == 1) null,
        for (var i = 0; i < runeCount; i++) (i, i + 1),
      ];
    }

    final source = original.runes.toList();
    final result = <(int, int)?>[];
    var cursor = 0;
    (int, int)? previous;

    for (var i = 0; i < target.length; i++) {
      final rune = target[i];
      if (_isWhitespaceRune(rune)) {
        if (cursor < source.length && _isWhitespaceRune(source[cursor])) {
          var end = cursor + 1;
          while (end < source.length && _isWhitespaceRune(source[end])) {
            end++;
          }
          // A charsmap may change a nearby letter but preserve all spaces.
          // Keep individual spans unless normalization folded the run.
          var next = i + 1;
          while (next < target.length && _isWhitespaceRune(target[next])) {
            next++;
          }
          if (next - i == end - cursor) {
            for (var j = cursor; j < end; j++) {
              previous = (j, j + 1);
              result.add(previous);
            }
            i = next - 1;
          } else {
            previous = (cursor, end);
            result.add(previous);
          }
          cursor = end;
        } else {
          result.add(null);
        }
        continue;
      }

      var match = cursor;
      while (match < source.length && !_equivalentRune(source[match], rune)) {
        if (!_isWhitespaceRune(source[match])) break;
        match++;
      }
      if (match < source.length && _equivalentRune(source[match], rune)) {
        previous = (match, match + 1);
        result.add(previous);
        cursor = match + 1;
      } else if (cursor < source.length) {
        previous = (cursor, cursor + 1);
        result.add(previous);
        cursor++;
      } else {
        result.add(previous);
      }
    }
    return result;
  }

  (int, int) _sourceOffset(
    List<(int, int)?> alignment,
    int start,
    int end, {
    required int leadingMarkerLength,
    required bool includeLeadingMarker,
  }) {
    // A fused unknown can cover the entire input. Keep only the bounds.
    int? first;
    var last = 0;
    for (var i = start; i < end && i < alignment.length; i++) {
      if (!includeLeadingMarker && i < leadingMarkerLength) continue;
      final span = alignment[i];
      if (span == null) continue;
      final left = i < leadingMarkerLength && !_normalizer.usesOrderedPipeline
          ? span.$2 - 1
          : span.$1;
      if (first == null || left < first) first = left;
      if (span.$2 > last) last = span.$2;
    }
    if (first != null) return (first, last);
    if (start < end && leadingMarkerLength > 0 && start == 0) {
      return (0, 1);
    }
    return (0, 0);
  }

  bool _startsWith(List<int> chars, int start, List<int> prefix) {
    if (start < 0 || start + prefix.length > chars.length) return false;
    for (var i = 0; i < prefix.length; i++) {
      if (chars[start + i] != prefix[i]) return false;
    }
    return true;
  }

  static final _whitespace = RegExp(r'^\s$');
  static final _hfWhitespace = RegExp(r'^\p{White_Space}$', unicode: true);
  bool _isWhitespaceRune(int rune) =>
      (_normalizer.matchNormalizedTokens ? _hfWhitespace : _whitespace)
          .hasMatch(String.fromCharCode(rune));

  bool _equivalentRune(int source, int normalized) {
    if (source == normalized) return true;
    if (source == 0x3000 && normalized == 0x20) return true;
    if (source >= 0xFF01 && source <= 0xFF5E) {
      return source - 0xFEE0 == normalized;
    }
    return false;
  }

  /// Tokenize multiple texts.
  List<List<String>> tokenizeBatch(List<String> texts) {
    return [for (final text in texts) tokenize(text)];
  }

  @override
  String toString() =>
      'SentencePieceTokenizer(modelType: $modelType, vocabSize: $vocabSize)';
}

/// Internal entry point for TextStreamer. Leave a trailing byte run pending.
extension StreamingPrefix on SentencePieceTokenizer {
  String decodePrefix(List<int> ids, {required bool skipSpecialTokens}) {
    final rules = vocab.hfBpe;
    if (rules == null) return decode(ids, skipSpecialTokens: skipSpecialTokens);
    return rules.decoder.decode(
      _hfBpeTokens(ids, skipSpecialTokens),
      streaming: true,
    );
  }
}

class _TokenizedPiece {
  final int id;
  final String token;
  final (int, int) offset;
  final int? wordId;

  const _TokenizedPiece({
    required this.id,
    required this.token,
    required this.offset,
    required this.wordId,
  });
}

typedef _AddedPattern = (SpAddedToken, List<int>);

// Keep declaration order for equal-length matches, including rules that
// can match after left stripping or normalization of a raw candidate.
class _AddedPatterns {
  final List<_AddedPattern> all;
  final _byFirst = <int, List<_AddedPattern>>{};
  final _fallback = <_AddedPattern>[];

  _AddedPatterns(this.all, {required bool probeRaw}) {
    bool fallback(SpAddedToken token) =>
        token.lstrip || (probeRaw && token.normalized);

    for (final entry in all) {
      final (token, chars) = entry;
      if (chars.isEmpty) continue;
      if (fallback(token)) {
        _fallback.add(entry);
      } else {
        _byFirst[chars.first] ??= [];
      }
    }
    if (_byFirst.isEmpty) return;
    // Bound both construction time and storage to O(number of rules).
    if (_fallback.length * _byFirst.length > all.length) {
      _byFirst.updateAll((_, _) => all);
      return;
    }
    for (final entry in all) {
      final (token, chars) = entry;
      if (chars.isEmpty) continue;
      if (fallback(token)) {
        for (final bucket in _byFirst.values) {
          bucket.add(entry);
        }
      } else {
        _byFirst[chars.first]!.add(entry);
      }
    }
  }

  List<_AddedPattern> candidates(int first) => _byFirst[first] ?? _fallback;
}

class _AddedTokenMatch {
  final int start;
  final int end;
  final SpAddedToken token;
  final int contentStart;
  final int contentEnd;

  const _AddedTokenMatch({
    required this.contentStart,
    required this.contentEnd,
    required this.start,
    required this.end,
    required this.token,
  });
}

class _PipelineChunk {
  final String text;
  final List<(int, int)?> alignment;
  final int? wordId;
  final int leadingMarkerLength;
  final bool includeLeadingMarker;

  const _PipelineChunk({
    required this.text,
    required this.alignment,
    required this.wordId,
    this.leadingMarkerLength = 0,
    this.includeLeadingMarker = false,
  });
}

/// Serializable model data for Isolate transfer.
class _SerializableModelData {
  final List<String> pieces;
  final List<double> scores;
  final List<int> types;
  final int unkId;
  final int bosId;
  final int eosId;
  final int padId;
  final String unkPiece;
  final String bosPiece;
  final String eosPiece;
  final String padPiece;
  final bool byteFallback;
  final bool nativeUnigram;
  final bool nativeBpe;
  final bool treatWhitespaceAsSuffix;
  final HfUnigramDecoder? hfUnigramDecoder;
  final bool fuseUnk;
  final (Uint32List, bool, bool, Map<String, Object>?)? hfBpe;
  final ModelType modelType;
  final bool addDummyPrefix;
  final bool removeExtraWhitespaces;
  final bool escapeWhitespaces;
  final String normalizerName;
  final HfCompatibilityMode compatibilityMode;
  final OffsetPolicy offsetPolicy;
  final Uint8List? precompiledCharsmapBytes;
  final List<String> normalizerOperationTypes;
  final List<String?> normalizerOperationPatterns;
  final List<String?> normalizerOperationReplacements;
  final List<List<int>?> normalizerOperationBytes;
  final bool hasPreTokenizer;
  final bool preTokenizerWhitespaceSplit;
  final bool preTokenizerUseMetaspace;
  final bool preTokenizerAddPrefixSpace;
  final bool preTokenizerPrefixFirstOnly;
  final String preTokenizerReplacement;
  final bool preTokenizerSplit;

  _SerializableModelData({
    required this.pieces,
    required this.scores,
    required this.types,
    required this.unkId,
    required this.bosId,
    required this.eosId,
    required this.padId,
    required this.unkPiece,
    required this.bosPiece,
    required this.eosPiece,
    required this.padPiece,
    required this.byteFallback,
    required this.nativeUnigram,
    required this.nativeBpe,
    required this.treatWhitespaceAsSuffix,
    required this.hfUnigramDecoder,
    required this.fuseUnk,
    required this.hfBpe,
    required this.modelType,
    required this.addDummyPrefix,
    required this.removeExtraWhitespaces,
    required this.escapeWhitespaces,
    required this.normalizerName,
    required this.compatibilityMode,
    required this.offsetPolicy,
    this.precompiledCharsmapBytes,
    this.normalizerOperationTypes = const [],
    this.normalizerOperationPatterns = const [],
    this.normalizerOperationReplacements = const [],
    this.normalizerOperationBytes = const [],
    this.hasPreTokenizer = false,
    this.preTokenizerWhitespaceSplit = false,
    this.preTokenizerUseMetaspace = true,
    this.preTokenizerAddPrefixSpace = true,
    this.preTokenizerPrefixFirstOnly = false,
    this.preTokenizerReplacement = kSpaceSymbol,
    this.preTokenizerSplit = true,
  });

  factory _SerializableModelData.fromTokenizer(
    SentencePieceTokenizer tokenizer,
  ) {
    return _SerializableModelData(
      pieces: tokenizer.vocab.pieces,
      scores: tokenizer.vocab.scores.toList(),
      types: List.generate(tokenizer.vocab.size, (i) {
        final type = tokenizer.vocab.getType(i);
        // A worker reconstructs the model from this list. Runtime additions
        // must not become native frozen symbols during that reconstruction.
        if ((type == PieceType.userDefined ||
                (tokenizer.vocab.nativeUnigram && type == PieceType.control)) &&
            tokenizer.vocab.isAddedTokenId(i)) {
          return PieceType.normal.value;
        }
        return type.value;
      }),
      unkId: tokenizer.vocab.unkId,
      bosId: tokenizer.vocab.bosId,
      eosId: tokenizer.vocab.eosId,
      padId: tokenizer.vocab.padId,
      unkPiece: tokenizer.vocab.unkPiece,
      bosPiece: tokenizer.vocab.bosPiece,
      eosPiece: tokenizer.vocab.eosPiece,
      padPiece: tokenizer.vocab.padPiece,
      byteFallback: tokenizer.vocab.hasByteFallback,
      nativeUnigram: tokenizer.vocab.nativeUnigram,
      nativeBpe: tokenizer.vocab.nativeBpe,
      treatWhitespaceAsSuffix: tokenizer.normalizer.treatWhitespaceAsSuffix,
      hfUnigramDecoder: tokenizer.vocab.hfUnigramDecoder,
      fuseUnk: tokenizer.fuseUnknownTokens,
      hfBpe: switch (tokenizer.vocab.hfBpe) {
        final rules? => (
          rules.pack(),
          rules.ignoreMerges,
          rules.hasUnknown,
          rules.decoder.toJson(),
        ),
        null => null,
      },
      modelType: tokenizer.modelType,
      addDummyPrefix: tokenizer._normalizer.addDummyPrefix,
      removeExtraWhitespaces: tokenizer._normalizer.removeExtraWhitespaces,
      escapeWhitespaces: tokenizer._normalizer.escapeWhitespaces,
      normalizerName: tokenizer._normalizer.normalizerName,
      compatibilityMode: tokenizer._normalizer.compatibilityMode,
      offsetPolicy: tokenizer._normalizer.offsetPolicy,
      precompiledCharsmapBytes: tokenizer._normalizer.operations.isEmpty
          ? tokenizer._normalizer.precompiledCharsmapBytes
          : null,
      normalizerOperationTypes: [
        for (final operation in tokenizer._normalizer.operations)
          operation.type,
      ],
      normalizerOperationPatterns: [
        for (final operation in tokenizer._normalizer.operations)
          operation.pattern,
      ],
      normalizerOperationReplacements: [
        for (final operation in tokenizer._normalizer.operations)
          operation.replacement,
      ],
      normalizerOperationBytes: [
        for (final operation in tokenizer._normalizer.operations)
          operation.precompiledCharsmap?.toList(),
      ],
      hasPreTokenizer: tokenizer.preTokenizer != null,
      preTokenizerWhitespaceSplit:
          tokenizer.preTokenizer?.whitespaceSplit ?? false,
      preTokenizerUseMetaspace: tokenizer.preTokenizer?.useMetaspace ?? true,
      preTokenizerAddPrefixSpace:
          tokenizer.preTokenizer?.addPrefixSpace ?? true,
      preTokenizerPrefixFirstOnly:
          tokenizer.preTokenizer?.prefixFirstOnly ?? false,
      preTokenizerReplacement:
          tokenizer.preTokenizer?.replacement ?? kSpaceSymbol,
      preTokenizerSplit: tokenizer.preTokenizer?.split ?? true,
    );
  }

  SentencePieceTokenizer recreateTokenizer(SentencePieceConfig config) {
    // Reconstruct the model
    final modelPieces = <SentencePiece>[];
    for (var i = 0; i < pieces.length; i++) {
      modelPieces.add(
        SentencePiece(
          piece: pieces[i],
          score: scores[i],
          type: PieceType.fromValue(types[i]),
        ),
      );
    }

    final operations = <NormalizerOperation>[];
    for (var i = 0; i < normalizerOperationTypes.length; i++) {
      operations.add(
        NormalizerOperation(
          type: normalizerOperationTypes[i],
          pattern: i < normalizerOperationPatterns.length
              ? normalizerOperationPatterns[i]
              : null,
          replacement: i < normalizerOperationReplacements.length
              ? normalizerOperationReplacements[i]
              : null,
          precompiledCharsmap:
              i < normalizerOperationBytes.length &&
                  normalizerOperationBytes[i] != null
              ? Uint8List.fromList(normalizerOperationBytes[i]!)
              : null,
        ),
      );
    }

    final model = SentencePieceModel(
      pieces: modelPieces,
      trainerSpec: TrainerSpec(
        modelType: modelType,
        vocabSize: pieces.length,
        unkId: unkId,
        bosId: bosId,
        eosId: eosId,
        padId: padId,
        unkPiece: unkPiece,
        bosPiece: bosPiece,
        eosPiece: eosPiece,
        padPiece: padPiece,
        byteFallback: byteFallback,
        nativeUnigram: nativeUnigram,
        nativeBpe: nativeBpe,
        treatWhitespaceAsSuffix: treatWhitespaceAsSuffix,
        hfUnigramDecoder: hfUnigramDecoder,
        fuseUnk: fuseUnk,
        hfBpe: switch (hfBpe) {
          final table? => HfBpeRules.restore(
            table.$1,
            table.$2,
            table.$3,
            table.$4,
            pieces,
          ),
          null => null,
        },
      ),
      normalizerSpec: NormalizerSpec(
        name: normalizerName,
        compatibilityMode: compatibilityMode,
        offsetPolicy: offsetPolicy,
        precompiledCharsmap: precompiledCharsmapBytes,
        addDummyPrefix: addDummyPrefix,
        removeExtraWhitespaces: removeExtraWhitespaces,
        escapeWhitespaces: escapeWhitespaces,
        operations: operations,
      ),
      preTokenizerSpec: hasPreTokenizer
          ? PreTokenizerSpec(
              whitespaceSplit: preTokenizerWhitespaceSplit,
              useMetaspace: preTokenizerUseMetaspace,
              addPrefixSpace: preTokenizerAddPrefixSpace,
              prefixFirstOnly: preTokenizerPrefixFirstOnly,
              replacement: preTokenizerReplacement,
              split: preTokenizerSplit,
            )
          : null,
    );

    return SentencePieceTokenizer._createFromModel(model, config);
  }
}

class _EncodingData {
  final List<String> tokens;
  final List<int> ids;
  final List<int> typeIds;
  final List<int> attentionMask;
  final List<int> specialTokensMask;
  final List<List<int>> offsets;
  final List<int?> wordIds;
  final List<int?> sequenceIds;

  const _EncodingData({
    required this.tokens,
    required this.ids,
    required this.typeIds,
    required this.attentionMask,
    required this.specialTokensMask,
    required this.offsets,
    required this.wordIds,
    required this.sequenceIds,
  });

  factory _EncodingData.fromEncoding(Encoding encoding) {
    return _EncodingData(
      tokens: encoding.tokens.toList(),
      ids: encoding.ids.toList(),
      typeIds: encoding.typeIds.toList(),
      attentionMask: encoding.attentionMask.toList(),
      specialTokensMask: encoding.specialTokensMask.toList(),
      offsets: encoding.offsets.map((o) => [o.$1, o.$2]).toList(),
      wordIds: encoding.wordIds.toList(),
      sequenceIds: encoding.sequenceIds.toList(),
    );
  }

  Encoding toEncoding() {
    return Encoding(
      tokens: tokens,
      ids: ids,
      typeIds: typeIds,
      attentionMask: attentionMask,
      specialTokensMask: specialTokensMask,
      offsets: offsets.map((o) => (o[0], o[1])).toList(),
      wordIds: wordIds,
      sequenceIds: sequenceIds,
    );
  }
}

List<_EncodingData> _encodeChunkInIsolate(
  List<String> texts,
  _SerializableModelData modelData,
  SentencePieceConfig config,
  bool? addSpecialTokens,
  SpTruncationConfig? truncation,
) {
  final tokenizer = modelData.recreateTokenizer(config)
    .._truncationConfig = truncation;
  final results = <_EncodingData>[];

  for (final text in texts) {
    final encoding = tokenizer.encode(text, addSpecialTokens: addSpecialTokens);
    results.add(_EncodingData.fromEncoding(encoding));
  }

  return results;
}
