/// Pure Dart SentencePiece tokenizer library.
///
/// Supports BPE (Gemma) and Unigram (Llama) algorithms without any external
/// dependencies. Hugging Face `tokenizer.json` files can be loaded through
/// [HuggingFaceTokenizerLoader], including SentencePiece-oriented normalizer,
/// pre-tokenizer, and post-processor configuration.
library;

export 'src/encoding.dart' show Encoding, EncodingBuilder, TruncationStrategy;
export 'src/trie.dart' show Trie, TrieNode, TrieMatch;
export 'src/sentencepiece/hf_template.dart' show HfTemplate;
export 'src/sentencepiece/model/model_proto.dart'
    show HfCompatibilityMode, OffsetPolicy, HfPrecompiledMode;
export 'src/sentencepiece/sentencepiece_tokenizer.dart'
    show
        SentencePieceTokenizer,
        SentencePieceConfig,
        HfSentencePieceConfig,
        SpAddedToken,
        SpPaddingConfig,
        SpPaddingDirection,
        SpTruncationConfig,
        SpTruncationDirection,
        ModelType;
export 'src/sentencepiece/serialization/huggingface_json.dart'
    show HuggingFaceTokenizerLoader;
export 'src/sentencepiece/serialization/tokenizer_json.dart'
    show SentencePieceTokenizerJson, TokenizerJsonLoader, kTokenizerJsonVersion;
export 'src/sentencepiece/streaming/base_streamer.dart' show BaseStreamer;
export 'src/sentencepiece/streaming/text_streamer.dart'
    show TextStreamer, OnFinalizedText;
