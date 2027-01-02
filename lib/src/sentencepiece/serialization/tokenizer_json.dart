import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import '../hf_template.dart';
import '../model/hf_bpe_rules.dart';
import '../model/model_proto.dart';
import '../sentencepiece_tokenizer.dart';
import 'huggingface_json.dart';

/// JSON schema version for tokenizer serialization.
const String kTokenizerJsonVersion = '1.1';
const _hfVersion = '1.2';

/// JSON serialization extension for SentencePieceTokenizer.
extension SentencePieceTokenizerJson on SentencePieceTokenizer {
  /// Serialize tokenizer to JSON string.
  ///
  /// The JSON format includes:
  /// - version: Schema version for compatibility
  /// - model_type: BPE or Unigram
  /// - vocab: pieces, scores, types
  /// - special_tokens: unk, bos, eos, pad
  /// - normalizer: normalization settings
  /// - config: tokenizer configuration
  String toJson({bool pretty = false}) {
    final data = _toJsonMap();
    if (pretty) {
      return const JsonEncoder.withIndent('  ').convert(data);
    }
    return jsonEncode(data);
  }

  /// Save tokenizer to JSON file asynchronously.
  Future<void> saveToJson(String path, {bool pretty = true}) async {
    final json = toJson(pretty: pretty);
    await File(path).writeAsString(json);
  }

  /// Save tokenizer to JSON file synchronously.
  void saveToJsonSync(String path, {bool pretty = true}) {
    final json = toJson(pretty: pretty);
    File(path).writeAsStringSync(json);
  }

  Map<String, dynamic> _toJsonMap() {
    final hf = normalizer.compatibilityMode == HfCompatibilityMode.huggingFace;
    final addedIds = vocab.getAddedVocab().values.toList();
    return {
      'version': hf ? _hfVersion : kTokenizerJsonVersion,
      if (vocab.hfBpe case final rules?) ...{
        'hf_merges': rules.pack(),
        'ignore_merges': rules.ignoreMerges,
        'has_unknown': rules.hasUnknown,
        'hf_bpe_decoder': rules.decoder.toJson(),
      },
      'model_type': modelType.name,
      if (padding case final pad?)
        'padding': {
          'direction': pad.direction.name,
          if (pad.length != null) 'length': pad.length,
          if (pad.padToMultipleOf != null)
            'pad_to_multiple_of': pad.padToMultipleOf,
          if (pad.padTokenId != null) 'pad_id': pad.padTokenId,
          if (pad.padToken != null) 'pad_token': pad.padToken,
          'pad_type_id': pad.padTypeId,
        },
      if (truncation case final limit?)
        'truncation': {
          'direction': limit.direction.name,
          'max_length': limit.maxLength,
          'strategy': limit.strategy.name,
        },
      'vocab': {
        'pieces': vocab.pieces,
        (hf ? 'piece_scores' : 'scores'): vocab.scores.toList(),
        'types': List.generate(vocab.size, (i) => vocab.getType(i).value),
        if (addedIds.isNotEmpty) 'added_ids': addedIds,
      },
      'special_tokens': {
        'unk': {'id': vocab.unkId, 'piece': vocab.unkPiece},
        'bos': {'id': vocab.bosId, 'piece': vocab.bosPiece},
        'eos': {'id': vocab.eosId, 'piece': vocab.eosPiece},
        'pad': {'id': vocab.padId, 'piece': vocab.padPiece},
      },
      'normalizer': {
        'add_dummy_prefix': normalizer.addDummyPrefix,
        'remove_extra_whitespaces': normalizer.removeExtraWhitespaces,
        'escape_whitespaces': normalizer.escapeWhitespaces,
        'normalizer_name': normalizer.normalizerName,
        if (normalizer.compatibilityMode != HfCompatibilityMode.dartDefault)
          'hf_compatibility_mode': normalizer.compatibilityMode.name,
        if (normalizer.offsetPolicy != OffsetPolicy.original)
          'offset_policy': normalizer.offsetPolicy.name,
        if (normalizer.hasCharsmap && normalizer.operations.isEmpty)
          'precompiled_charsmap': base64Encode(
            normalizer.precompiledCharsmapBytes!,
          ),
        if (normalizer.operations.isNotEmpty)
          'operations': [
            for (final operation in normalizer.operations)
              {
                'type': operation.type,
                if (operation.precompiledCharsmap != null)
                  'precompiled_charsmap': base64Encode(
                    operation.precompiledCharsmap!,
                  ),
                if (operation.pattern != null) 'pattern': operation.pattern,
                if (operation.replacement != null)
                  'replacement': operation.replacement,
              },
          ],
      },
      'config': {
        if (config.hfTemplate case final template?)
          'hf_template': template.toJson(),
        'add_bos_token': config.addBosToken,
        'add_eos_token': config.addEosToken,
        'pair_eos_tokens_between_sequences':
            config.pairEosTokensBetweenSequences,
        'pair_type_id': config.pairTypeId,
        'pair_special_type_id': config.pairSpecialTypeId,
      },
      'byte_fallback': vocab.hasByteFallback,
      'fuse_unk': fuseUnknownTokens,
      if (vocab.nativeUnigram) 'native_unigram': true,
      // Legacy BPE snapshots lack provenance and ignored fuse_unk.
      if (vocab.nativeBpe || vocab.fuseBpeUnknowns)
        'native_bpe': vocab.nativeBpe,
      if (normalizer.treatWhitespaceAsSuffix)
        'treat_whitespace_as_suffix': true,
      if (vocab.hfUnigramDecoder case final decoder?)
        'hf_unigram_decoder': decoder.name,
      if (addedTokenRules.isNotEmpty)
        'added_tokens': [
          for (final t in addedTokenRules)
            {
              'id': t.id,
              'content': t.content,
              'special': t.special,
              'single_word': t.singleWord,
              'lstrip': t.lstrip,
              'rstrip': t.rstrip,
              'normalized': t.normalized,
            },
        ],
      if (preTokenizer != null)
        'pre_tokenizer': {
          'whitespace_split': preTokenizer!.whitespaceSplit,
          'use_metaspace': preTokenizer!.useMetaspace,
          'add_prefix_space': preTokenizer!.addPrefixSpace,
          if (preTokenizer!.prefixFirstOnly) 'prefix_first_only': true,
          'replacement': preTokenizer!.replacement,
          'split': preTokenizer!.split,
        },
    };
  }
}

/// JSON deserialization for SentencePieceTokenizer.
///
/// Supports both the library's own JSON format and HuggingFace
/// `tokenizer.json` format (auto-detected).
class TokenizerJsonLoader {
  TokenizerJsonLoader._();

  /// Check if a parsed JSON map is in HuggingFace tokenizer.json format.
  static bool isHuggingFaceFormat(Map<String, dynamic> data) {
    final model = data['model'];
    if (model is! Map<String, dynamic>) return false;
    if (model.containsKey('type')) return true;

    // Some official Unigram/BPE exports omit `model.type`; their non-empty
    // vocab shape is enough for HuggingFaceTokenizerLoader to infer it.
    final vocab = model['vocab'];
    return vocab is List && vocab.isNotEmpty ||
        vocab is Map<String, dynamic> && vocab.isNotEmpty;
  }

  /// Create tokenizer from JSON string.
  static SentencePieceTokenizer fromJsonString(
    String json, {
    SentencePieceConfig? config,
  }) {
    final data = jsonDecode(json) as Map<String, dynamic>;
    return _fromJsonMap(data, config);
  }

  /// Load tokenizer from JSON file asynchronously.
  static Future<SentencePieceTokenizer> fromJsonFile(
    String path, {
    SentencePieceConfig? config,
  }) async {
    final json = await File(path).readAsString();
    return fromJsonString(json, config: config);
  }

  /// Load tokenizer from JSON file synchronously.
  static SentencePieceTokenizer fromJsonFileSync(
    String path, {
    SentencePieceConfig? config,
  }) {
    final json = File(path).readAsStringSync();
    return fromJsonString(json, config: config);
  }

  static (HfCompatibilityMode, OffsetPolicy) _readPolicies(
    Map<String, dynamic> data,
  ) {
    T read<T extends Enum>(String key, List<T> values, T fallback) {
      if (!data.containsKey(key)) return fallback;
      return values.firstWhere(
        (value) => value.name == data[key],
        orElse: () => throw FormatException('Invalid $key: ${data[key]}'),
      );
    }

    if (data.containsKey('hf_precompiled_mode')) {
      if (data.containsKey('hf_compatibility_mode') ||
          data.containsKey('offset_policy')) {
        throw const FormatException('Conflicting HF policy fields');
      }
      final old = read(
        'hf_precompiled_mode',
        HfPrecompiledMode.values,
        HfPrecompiledMode.compatible,
      );
      return (old.compatibilityMode, old.offsetPolicy);
    }
    return (
      data['hf_compatibility_mode'] == 'legacy'
          ? HfCompatibilityMode.dartDefault
          : read(
              'hf_compatibility_mode',
              HfCompatibilityMode.values,
              HfCompatibilityMode.dartDefault,
            ),
      read('offset_policy', OffsetPolicy.values, OffsetPolicy.original),
    );
  }

  static SentencePieceTokenizer _fromJsonMap(
    Map<String, dynamic> data,
    SentencePieceConfig? config,
  ) {
    // Auto-detect HuggingFace format.
    if (isHuggingFaceFormat(data)) {
      return HuggingFaceTokenizerLoader.fromMap(data, config: config);
    }

    // Validate version
    final version = data['version'];
    if (version == null) {
      throw const FormatException('Missing version in tokenizer JSON');
    }

    if (version != '1.0' &&
        version != kTokenizerJsonVersion &&
        version != _hfVersion) {
      throw FormatException('Unsupported snapshot version: $version');
    }

    // Parse model type
    final modelTypeStr = data['model_type'] as String?;
    if (modelTypeStr == null) {
      throw const FormatException('Missing model_type in tokenizer JSON');
    }
    final modelType = ModelType.values.firstWhere(
      (t) => t.name == modelTypeStr,
      orElse: () => ModelType.unigram,
    );

    // Parse vocabulary
    final vocabData = data['vocab'] as Map<String, dynamic>?;
    if (vocabData == null) {
      throw const FormatException('Missing vocab in tokenizer JSON');
    }
    final rawPieces = vocabData['pieces'] as List?;
    final rawScores =
        vocabData[version == _hfVersion ? 'piece_scores' : 'scores'] as List?;
    final rawTypes = vocabData['types'] as List?;
    if (rawPieces == null || rawScores == null || rawTypes == null) {
      throw const FormatException(
        'Missing vocab fields (pieces, scores, types) in tokenizer JSON',
      );
    }
    final pieces = rawPieces.cast<String>();
    final scores = rawScores.cast<num>().map((n) => n.toDouble()).toList();
    final types = rawTypes.cast<int>();

    if (pieces.length != scores.length || pieces.length != types.length) {
      throw FormatException(
        'Vocab arrays have inconsistent lengths: '
        'pieces=${pieces.length}, scores=${scores.length}, types=${types.length}',
      );
    }

    // Parse special tokens
    final specialTokens = data['special_tokens'] as Map<String, dynamic>?;
    if (specialTokens == null) {
      throw const FormatException('Missing special_tokens in tokenizer JSON');
    }
    final unkData = specialTokens['unk'] as Map<String, dynamic>?;
    final bosData = specialTokens['bos'] as Map<String, dynamic>?;
    final eosData = specialTokens['eos'] as Map<String, dynamic>?;
    final padData = specialTokens['pad'] as Map<String, dynamic>?;
    if (unkData == null ||
        bosData == null ||
        eosData == null ||
        padData == null) {
      throw const FormatException(
        'Missing special token entries (unk, bos, eos, pad) in tokenizer JSON',
      );
    }

    // Parse normalizer settings
    final normalizerData = data['normalizer'] as Map<String, dynamic>;
    final addDummyPrefix = normalizerData['add_dummy_prefix'] as bool? ?? true;
    final removeExtraWhitespaces =
        normalizerData['remove_extra_whitespaces'] as bool? ?? true;
    final escapeWhitespaces =
        normalizerData['escape_whitespaces'] as bool? ?? true;
    final (compatibilityMode, offsetPolicy) = _readPolicies(normalizerData);
    final hf = compatibilityMode == HfCompatibilityMode.huggingFace;
    if (hf != (version == _hfVersion) ||
        (hf &&
            (vocabData.containsKey('scores') ||
                !ModelType.values.any((t) => t.name == modelTypeStr)))) {
      throw const FormatException(
        'Incompatible HF snapshot. Reload the original tokenizer.json.',
      );
    }
    final strictBpe = hf && modelType == ModelType.bpe;
    if (strictBpe != data.containsKey('hf_bpe_decoder')) {
      throw const FormatException(
        'Inconsistent HF BPE decoder. Reload the original tokenizer.json.',
      );
    }
    if (!strictBpe && data.containsKey('hf_merges') ||
        hf && data['native_bpe'] == true) {
      throw const FormatException('Inconsistent HF BPE metadata');
    }
    final bpeRules = strictBpe
        ? HfBpeRules.restore(
            data['hf_merges'],
            data['ignore_merges'],
            data['has_unknown'],
            data['hf_bpe_decoder'],
            pieces,
          )
        : null;
    final normalizerName = normalizerData['normalizer_name'] as String? ?? '';
    Uint8List? precompiledCharsmap;
    final charsmapB64 = normalizerData['precompiled_charsmap'] as String?;
    if (charsmapB64 != null) {
      try {
        precompiledCharsmap = base64Decode(charsmapB64);
      } on FormatException catch (error) {
        throw FormatException('Invalid precompiled charsmap base64: $error');
      }
    }

    final operations = <NormalizerOperation>[];
    final rawOperations = normalizerData['operations'] as List?;
    if (rawOperations != null) {
      for (final raw in rawOperations) {
        final operation = raw as Map<String, dynamic>;
        final type = operation['type'] as String?;
        if (type == null) {
          throw const FormatException('Normalizer operation is missing type');
        }
        Uint8List? operationBytes;
        final operationB64 = operation['precompiled_charsmap'] as String?;
        if (operationB64 != null) {
          try {
            operationBytes = base64Decode(operationB64);
          } on FormatException catch (error) {
            throw FormatException(
              'Invalid precompiled charsmap base64: $error',
            );
          }
        }
        operations.add(
          NormalizerOperation(
            type: type,
            precompiledCharsmap: operationBytes,
            pattern: operation['pattern'] as String?,
            replacement: operation['replacement'] as String?,
          ),
        );
      }
    }

    PreTokenizerSpec? preTokenizer;
    final preTokenizerData = data['pre_tokenizer'] as Map<String, dynamic>?;
    if (preTokenizerData != null) {
      preTokenizer = PreTokenizerSpec(
        whitespaceSplit: preTokenizerData['whitespace_split'] as bool? ?? false,
        useMetaspace: preTokenizerData['use_metaspace'] as bool? ?? true,
        addPrefixSpace: preTokenizerData['add_prefix_space'] as bool? ?? true,
        prefixFirstOnly:
            preTokenizerData['prefix_first_only'] as bool? ?? false,
        replacement: preTokenizerData['replacement'] as String? ?? '\u2581',
        split: preTokenizerData['split'] as bool? ?? true,
      );
    }

    // Parse byte fallback
    final byteFallback = data['byte_fallback'] as bool? ?? false;

    // Parse config (if not overridden)
    SentencePieceConfig finalConfig;
    if (config != null) {
      finalConfig = config;
    } else {
      final configData = data['config'] as Map<String, dynamic>?;
      if (configData != null) {
        finalConfig = HfSentencePieceConfig(
          hfTemplate: HfTemplate.parse(configData['hf_template']),
          addBosToken: configData['add_bos_token'] as bool? ?? false,
          addEosToken: configData['add_eos_token'] as bool? ?? false,
          pairEosTokensBetweenSequences:
              configData['pair_eos_tokens_between_sequences'] as int? ?? 1,
          pairTypeId: configData['pair_type_id'] as int? ?? 1,
          pairSpecialTypeId: configData['pair_special_type_id'] as int? ?? 1,
        );
      } else {
        finalConfig = const SentencePieceConfig();
      }
    }

    final nativeBpe = data['native_bpe'] ?? false;
    if (nativeBpe is! bool ||
        (nativeBpe &&
            (modelType != ModelType.bpe ||
                operations.isNotEmpty ||
                preTokenizer != null))) {
      throw const FormatException('Invalid native_bpe flag');
    }
    final suffix = data['treat_whitespace_as_suffix'] ?? false;
    if (suffix is! bool || (suffix && !nativeBpe)) {
      throw const FormatException('Invalid treat_whitespace_as_suffix flag');
    }
    final nativeUnigram = data['native_unigram'] ?? false;
    if (nativeUnigram is! bool ||
        (nativeUnigram && modelType != ModelType.unigram)) {
      throw const FormatException('Invalid native_unigram flag');
    }
    HfUnigramDecoder? decoder;
    if (data.containsKey('hf_unigram_decoder')) {
      if (nativeUnigram || modelType != ModelType.unigram) {
        throw const FormatException('Conflicting HF Unigram metadata');
      }
      decoder = HfUnigramDecoder.values.firstWhere(
        (value) => value.name == data['hf_unigram_decoder'],
        orElse: () => throw const FormatException('Invalid hf_unigram_decoder'),
      );
    }
    final rules = parseAddedTokens(data['added_tokens']);
    for (final rule in rules) {
      if (rule.id < 0 ||
          rule.id >= pieces.length ||
          pieces[rule.id] != rule.content) {
        throw const FormatException('Invalid added token mapping');
      }
    }

    // Older snapshots have no provenance. Keep their type 4 pieces native.
    final addedIds = <int>{};
    final rawAddedIds = vocabData['added_ids'];
    if (rawAddedIds != null) {
      if (rawAddedIds is! List) {
        throw const FormatException('Invalid vocab.added_ids');
      }
      for (final id in rawAddedIds) {
        if (id is! int ||
            id < 0 ||
            id >= pieces.length ||
            (types[id] != PieceType.userDefined.value &&
                types[id] != PieceType.control.value)) {
          throw const FormatException('Invalid added token ID or type');
        }
        addedIds.add(id);
      }
    }

    // Build the frozen-symbol trie before restoring runtime additions.
    final modelPieces = <SentencePiece>[];
    for (var i = 0; i < pieces.length; i++) {
      modelPieces.add(
        SentencePiece(
          piece: pieces[i],
          score: scores[i],
          type: addedIds.contains(i)
              ? PieceType.normal
              : PieceType.fromValue(types[i]),
        ),
      );
    }

    // Create model
    final model = SentencePieceModel(
      pieces: modelPieces,
      trainerSpec: TrainerSpec(
        modelType: modelType,
        vocabSize: pieces.length,
        unkId: unkData['id'] as int,
        bosId: bosData['id'] as int,
        eosId: eosData['id'] as int,
        padId: padData['id'] as int,
        unkPiece: unkData['piece'] as String,
        bosPiece: bosData['piece'] as String,
        eosPiece: eosData['piece'] as String,
        padPiece: padData['piece'] as String,
        byteFallback: byteFallback,
        nativeUnigram: nativeUnigram,
        nativeBpe: nativeBpe,
        treatWhitespaceAsSuffix: suffix,
        hfUnigramDecoder: decoder,
        hfBpe: bpeRules,
        fuseUnk:
            (modelType != ModelType.bpe || strictBpe) &&
            (data['fuse_unk'] as bool? ?? false),
      ),
      normalizerSpec: NormalizerSpec(
        name: normalizerName,
        compatibilityMode: compatibilityMode,
        offsetPolicy: offsetPolicy,
        precompiledCharsmap:
            operations.any((operation) => operation.type == 'Precompiled')
            ? null
            : precompiledCharsmap,
        addDummyPrefix: addDummyPrefix,
        removeExtraWhitespaces: removeExtraWhitespaces,
        escapeWhitespaces: escapeWhitespaces,
        operations: operations,
      ),
      preTokenizerSpec: preTokenizer,
    );

    // Create tokenizer using internal factory
    final tokenizer = SentencePieceTokenizer.fromModel(
      model,
      addedTokens: rules,
      config: finalConfig,
    );
    final ruleIds = {for (final rule in rules) rule.id};
    for (final id in addedIds) {
      tokenizer.vocab.addTokenAtId(
        pieces[id],
        id,
        score: scores[id],
        special: types[id] == PieceType.control.value,
        ruleOnly:
            tokenizer.normalizer.matchNormalizedTokens && ruleIds.contains(id),
      );
    }
    if (version == kTokenizerJsonVersion || version == _hfVersion) {
      _restoreSettings(tokenizer, data);
    }
    return tokenizer;
  }

  static void _restoreSettings(
    SentencePieceTokenizer tokenizer,
    Map<String, dynamic> data,
  ) {
    T enumField<T extends Enum>(Object? value, List<T> choices, String key) =>
        choices.firstWhere(
          (e) => e.name == value,
          orElse: () => throw FormatException('Invalid $key: $value'),
        );

    int? number(
      Map<String, dynamic> section,
      String key, {
      int min = 0,
      int? max,
    }) {
      if (!section.containsKey(key)) return null;
      final value = section[key];
      if (value is! int || value < min || (max != null && value > max)) {
        throw FormatException('Invalid $key: $value');
      }
      return value;
    }

    final pad = data['padding'];
    if (pad != null) {
      if (pad is! Map<String, dynamic> ||
          (pad['pad_token'] != null && pad['pad_token'] is! String)) {
        throw const FormatException('Invalid snapshot padding');
      }
      tokenizer.enablePadding(
        direction: enumField(
          pad['direction'],
          SpPaddingDirection.values,
          'padding.direction',
        ),
        length: number(pad, 'length'),
        padToMultipleOf: number(pad, 'pad_to_multiple_of', min: 1),
        padTokenId: number(pad, 'pad_id', max: 0x7fffffff),
        padToken: pad['pad_token'] as String?,
        padTypeId: number(pad, 'pad_type_id', max: 255) ?? 0,
      );
    }
    final limit = data['truncation'];
    if (limit != null) {
      if (limit is! Map<String, dynamic>) {
        throw const FormatException('Invalid snapshot truncation');
      }
      tokenizer.enableTruncation(
        maxLength:
            number(limit, 'max_length') ??
            (throw const FormatException('Missing max_length')),
        direction: enumField(
          limit['direction'],
          SpTruncationDirection.values,
          'truncation.direction',
        ),
        strategy: enumField(
          limit['strategy'],
          TruncationStrategy.values,
          'truncation.strategy',
        ),
      );
    }
  }
}
