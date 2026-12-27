import 'dart:isolate';
import 'dart:typed_data';

import 'package:test/test.dart';
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/model/model_proto.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/model/protobuf_reader.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/normalizer/sp_normalizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/vocabulary/sp_vocabulary.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/unigram_algorithm.dart';

import 'test_utils.dart';

void main() {
  // Unknown field 100 with length -12. Skipping it used to rewind to byte 0.
  const negativeLengthField = [
    0xA2, 0x06, //
    0xF4, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01,
  ];

  // Field 6 is unknown to the model loader.
  const startGroup = (6 << 3) | WireType.startGroup;
  const endGroup = (6 << 3) | WireType.endGroup;
  const innerStart = (7 << 3) | WireType.startGroup;
  const innerEnd = (7 << 3) | WireType.endGroup;

  group('ProtobufReader', () {
    test('resumes after nested groups with distinct field numbers', () {
      final reader = ProtobufReader(
        Uint8List.fromList([
          startGroup,
          innerStart,
          innerEnd,
          endGroup,
          0x10,
          9,
        ]),
      );
      reader.skipField(reader.readTag()!);
      expect(reader.readTag(), (2, WireType.varint));
      expect(reader.readVarint(), 9);
    });

    test('skips 100 nested groups and resumes at the next field', () {
      final reader = ProtobufReader(
        Uint8List.fromList([
          ...List.filled(100, startGroup),
          0x08, 7, // Varint inside the innermost group.
          ...List.filled(100, endGroup),
          0x10, 9,
        ]),
      );

      reader.skipField(reader.readTag()!);
      expect(reader.readTag(), (2, WireType.varint));
      expect(reader.readVarint(), 9);
    });

    test('accepts a group ending exactly at EOF', () {
      final reader = ProtobufReader(Uint8List.fromList([startGroup, endGroup]));
      reader.skipField(reader.readTag()!);
      expect(reader.remaining, 0);
    });

    test('rejects EOF immediately after a group starts', () {
      final reader = ProtobufReader(Uint8List.fromList([startGroup]));
      expect(() => reader.skipField(reader.readTag()!), throwsStateError);
    });

    test('rejects a 101st nested group', () {
      final reader = ProtobufReader(
        Uint8List.fromList([
          ...List.filled(101, startGroup),
          ...List.filled(101, endGroup),
        ]),
      );

      expect(() => reader.skipField(reader.readTag()!), throwsStateError);
    });

    test('readVarint for small numbers', () {
      // Varint encoding of 1 is just 0x01
      final reader = ProtobufReader(Uint8List.fromList([0x01]));
      expect(reader.readVarint(), equals(1));
    });

    test('readVarint for larger numbers', () {
      // Varint encoding of 300 is 0xAC 0x02
      final reader = ProtobufReader(Uint8List.fromList([0xAC, 0x02]));
      expect(reader.readVarint(), equals(300));
    });

    test('readTag', () {
      // Field 1, wire type 0 (varint) = (1 << 3) | 0 = 8 = 0x08
      final reader = ProtobufReader(Uint8List.fromList([0x08]));
      final tag = reader.readTag();
      expect(tag, isNotNull);
      expect(tag!.$1, equals(1)); // field number
      expect(tag.$2, equals(0)); // wire type (varint)
    });

    test('readString', () {
      // Length-delimited string "test"
      // Length = 4, followed by "test"
      final reader = ProtobufReader(
        Uint8List.fromList([4, 116, 101, 115, 116]), // 4 + "test"
      );
      expect(reader.readString(), equals('test'));
    });

    test('readFloat', () {
      // Float 1.0 in little-endian
      final reader = ProtobufReader(
        Uint8List.fromList([0x00, 0x00, 0x80, 0x3F]),
      );
      expect(reader.readFloat(), closeTo(1.0, 0.0001));
    });

    test('skipField moves past a length-delimited field', () {
      final reader = ProtobufReader(Uint8List.fromList([0x02, 0xAA, 0xBB, 7]));
      reader.skipField((1, WireType.lengthDelimited));
      expect(reader.position, 3);
      expect(reader.readVarint(), 7);
    });

    test('refuses a negative length', () {
      final data = Uint8List.fromList(negativeLengthField);

      final reader = ProtobufReader(data);
      expect(() => reader.skipField(reader.readTag()!), throwsStateError);
      expect(
        () => (ProtobufReader(data)..readTag()).readBytes(),
        throwsStateError,
      );
    });

    test('refuses a length past the end of the data', () {
      for (final length in [
        [0x05],
        [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F],
      ]) {
        final data = Uint8List.fromList([...length, 0x01]);

        expect(
          () => ProtobufReader(data).skipField((1, WireType.lengthDelimited)),
          throwsStateError,
        );
        expect(() => ProtobufReader(data).readBytes(), throwsStateError);
      }
    });

    test('readBool', () {
      final readerTrue = ProtobufReader(Uint8List.fromList([0x01]));
      expect(readerTrue.readBool(), isTrue);

      final readerFalse = ProtobufReader(Uint8List.fromList([0x00]));
      expect(readerFalse.readBool(), isFalse);
    });
  });

  group('SpNormalizer', () {
    test('normalize with default settings', () {
      final normalizer = SpNormalizer();

      // Should add dummy prefix and escape whitespaces
      final result = normalizer.normalize('hello world');

      expect(result, contains(kSpaceSymbol));
      expect(result, startsWith(kSpaceSymbol)); // dummy prefix
    });

    test('normalize without dummy prefix', () {
      final normalizer = SpNormalizer(addDummyPrefix: false);

      final result = normalizer.normalize('hello world');

      expect(result, isNot(startsWith(kSpaceSymbol + kSpaceSymbol)));
    });

    test('remove extra whitespaces', () {
      final normalizer = SpNormalizer(removeExtraWhitespaces: true);

      final result = normalizer.normalize('hello   world');

      // Should collapse multiple spaces to one
      expect(result.contains('$kSpaceSymbol$kSpaceSymbol'), isFalse);
    });

    test('preserve whitespaces when not escaping', () {
      final normalizer = SpNormalizer(escapeWhitespaces: false);

      final result = normalizer.normalize('hello');

      expect(result, isNot(contains(kSpaceSymbol)));
    });

    test('denormalize reverses normalize', () {
      final normalizer = SpNormalizer();

      final normalized = normalizer.normalize('hello world');
      final denormalized = normalizer.denormalize(normalized);

      expect(denormalized, equals('hello world'));
    });

    test('empty string', () {
      final normalizer = SpNormalizer();

      expect(normalizer.normalize(''), equals(''));
      expect(normalizer.denormalize(''), equals(''));
    });
  });

  group('PieceType', () {
    test('fromValue', () {
      expect(PieceType.fromValue(1), equals(PieceType.normal));
      expect(PieceType.fromValue(2), equals(PieceType.unknown));
      expect(PieceType.fromValue(3), equals(PieceType.control));
      expect(PieceType.fromValue(4), equals(PieceType.userDefined));
      expect(PieceType.fromValue(5), equals(PieceType.unused));
      expect(PieceType.fromValue(6), equals(PieceType.byte));
    });

    test('value', () {
      expect(PieceType.normal.value, equals(1));
      expect(PieceType.unknown.value, equals(2));
      expect(PieceType.control.value, equals(3));
    });
  });

  group('ModelType', () {
    test('fromValue', () {
      expect(ModelType.fromValue(1), equals(ModelType.unigram));
      expect(ModelType.fromValue(2), equals(ModelType.bpe));
      expect(ModelType.fromValue(3), equals(ModelType.word));
      expect(ModelType.fromValue(4), equals(ModelType.char));
    });
  });

  group('SpVocabulary', () {
    late SpVocabulary vocab;

    setUp(() {
      const model = SentencePieceModel(
        pieces: [
          SentencePiece(piece: '<unk>', score: 0, type: PieceType.unknown),
          SentencePiece(piece: '<s>', score: 0, type: PieceType.control),
          SentencePiece(piece: '</s>', score: 0, type: PieceType.control),
          SentencePiece(piece: '▁hello', score: -1.0, type: PieceType.normal),
          SentencePiece(piece: '▁world', score: -1.5, type: PieceType.normal),
          SentencePiece(piece: '▁', score: -2.0, type: PieceType.normal),
          SentencePiece(piece: 'hello', score: -3.0, type: PieceType.normal),
        ],
        trainerSpec: TrainerSpec(
          modelType: ModelType.unigram,
          unkId: 0,
          bosId: 1,
          eosId: 2,
          padId: -1,
        ),
        normalizerSpec: NormalizerSpec(),
      );
      vocab = SpVocabulary.fromModel(model);
    });

    test('size', () {
      expect(vocab.size, equals(7));
    });

    test('pieceToId', () {
      expect(vocab.pieceToId('▁hello'), equals(3));
      expect(vocab.pieceToId('▁world'), equals(4));
      expect(vocab.pieceToId('unknown'), equals(0)); // returns unkId
    });

    test('idToPiece', () {
      expect(vocab.idToPiece(3), equals('▁hello'));
      expect(vocab.idToPiece(4), equals('▁world'));
    });

    test('getScore', () {
      expect(vocab.getScore(3), closeTo(-1.0, 0.0001));
      expect(vocab.getScore(4), closeTo(-1.5, 0.0001));
    });

    test('special token IDs', () {
      expect(vocab.unkId, equals(0));
      expect(vocab.bosId, equals(1));
      expect(vocab.eosId, equals(2));
    });

    test('isSpecialToken', () {
      expect(vocab.isSpecialToken(0), isTrue); // unk
      expect(vocab.isSpecialToken(1), isTrue); // bos
      expect(vocab.isSpecialToken(2), isTrue); // eos
      expect(vocab.isSpecialToken(3), isFalse); // regular token
    });

    test('contains', () {
      expect(vocab.contains('▁hello'), isTrue);
      expect(vocab.contains('nonexistent'), isFalse);
    });

    test('findAllPrefixes', () {
      final matches = vocab.findAllPrefixes('▁hello world');
      expect(matches, isNotEmpty);
      expect(matches.any((m) => m.token == '▁'), isTrue);
    });
  });

  group('BpeAlgorithm', () {
    late SpVocabulary vocab;
    late BpeAlgorithm algorithm;

    setUp(() {
      const model = SentencePieceModel(
        pieces: [
          SentencePiece(piece: '<unk>', score: 0, type: PieceType.unknown),
          SentencePiece(piece: 'a', score: -1.0, type: PieceType.normal),
          SentencePiece(piece: 'b', score: -1.0, type: PieceType.normal),
          SentencePiece(piece: 'ab', score: -0.5, type: PieceType.normal),
          SentencePiece(piece: 'abc', score: -0.3, type: PieceType.normal),
          SentencePiece(piece: 'c', score: -1.0, type: PieceType.normal),
        ],
        trainerSpec: TrainerSpec(modelType: ModelType.bpe),
        normalizerSpec: NormalizerSpec(),
      );
      vocab = SpVocabulary.fromModel(model);
      algorithm = BpeAlgorithm(vocab: vocab);
    });

    test('empty string returns empty list', () {
      expect(algorithm.tokenize(''), isEmpty);
    });

    test('single character tokenization', () {
      final ids = algorithm.tokenize('a');
      expect(ids, equals([1])); // 'a' has id 1
    });

    test('merge to longer token', () {
      final ids = algorithm.tokenize('ab');
      // Should merge 'a' + 'b' to 'ab' since 'ab' has higher score
      expect(ids, equals([3])); // 'ab' has id 3
    });

    test('merge to longest token', () {
      final ids = algorithm.tokenize('abc');
      // Should merge to 'abc' since it has the highest score
      expect(ids, equals([4])); // 'abc' has id 4
    });
  });

  group('UnigramAlgorithm', () {
    late SpVocabulary vocab;
    late UnigramAlgorithm algorithm;

    setUp(() {
      const model = SentencePieceModel(
        pieces: [
          SentencePiece(piece: '<unk>', score: -100, type: PieceType.unknown),
          SentencePiece(piece: 'a', score: -1.0, type: PieceType.normal),
          SentencePiece(piece: 'b', score: -1.0, type: PieceType.normal),
          SentencePiece(piece: 'ab', score: -0.5, type: PieceType.normal),
          SentencePiece(piece: 'abc', score: -0.3, type: PieceType.normal),
          SentencePiece(piece: 'c', score: -1.0, type: PieceType.normal),
        ],
        trainerSpec: TrainerSpec(modelType: ModelType.unigram),
        normalizerSpec: NormalizerSpec(),
      );
      vocab = SpVocabulary.fromModel(model);
      algorithm = UnigramAlgorithm(vocab: vocab);
    });

    test('empty string returns empty list', () {
      expect(algorithm.tokenize(''), isEmpty);
    });

    test('single character tokenization', () {
      final ids = algorithm.tokenize('a');
      expect(ids, equals([1])); // 'a' has id 1
    });

    test('viterbi finds optimal segmentation', () {
      final ids = algorithm.tokenize('abc');
      // Viterbi should find 'abc' as optimal since it has highest score
      expect(ids, equals([4])); // 'abc' has id 4
    });

    test('multiple tokens when no single match', () {
      final ids = algorithm.tokenize('abab');
      // Should segment as 'ab' + 'ab'
      expect(ids, equals([3, 3])); // 'ab' has id 3
    });
  });

  group('SentencePieceConfig', () {
    test('default config', () {
      const config = SentencePieceConfig();
      expect(config.addBosToken, isFalse);
      expect(config.addEosToken, isFalse);
    });

    test('gemma config', () {
      expect(SentencePieceConfig.gemma.addBosToken, isTrue);
      expect(SentencePieceConfig.gemma.addEosToken, isTrue);
    });

    test('llama config', () {
      expect(SentencePieceConfig.llama.addBosToken, isTrue);
      expect(SentencePieceConfig.llama.addEosToken, isFalse);
    });
  });

  group('SentencePieceTokenizer addTokens', () {
    late SentencePieceTokenizer tokenizer;

    setUp(() {
      tokenizer = createTestTokenizer();
    });

    test('adding many tokens at once works correctly', () {
      final tokens = List.generate(100, (i) => '<batch_$i>');
      final originalSize = tokenizer.vocabSize;

      final added = tokenizer.addTokens(tokens);

      expect(added, equals(100));
      expect(tokenizer.vocabSize, equals(originalSize + 100));

      // Verify each token is accessible
      for (var i = 0; i < 100; i++) {
        final token = '<batch_$i>';
        expect(tokenizer.vocab.contains(token), isTrue);
        expect(tokenizer.isAddedToken(token), isTrue);
      }
    });

    test('batch add with mixed duplicates works correctly', () {
      tokenizer.addTokens(['<existing>']);
      final sizeAfterFirst = tokenizer.vocabSize;

      final tokens = ['<existing>', '<new1>', '<new2>', '<existing>'];
      final added = tokenizer.addTokens(tokens);

      expect(added, equals(2));
      expect(tokenizer.vocabSize, equals(sizeAfterFirst + 2));
    });

    test('batch add with all duplicates returns zero', () {
      tokenizer.addTokens(['<a>', '<b>']);
      final size = tokenizer.vocabSize;

      final added = tokenizer.addTokens(['<a>', '<b>']);

      expect(added, equals(0));
      expect(tokenizer.vocabSize, equals(size));
    });

    test('added tokens encode correctly after batch add', () {
      tokenizer.addTokens(['<TAG1>', '<TAG2>', '<TAG3>']);

      final encoding = tokenizer.encode(
        'test <TAG1> and <TAG2>',
        addSpecialTokens: false,
      );

      expect(encoding.tokens, contains('<TAG1>'));
      expect(encoding.tokens, contains('<TAG2>'));
    });
  });

  group('SentencePieceTokenizer BPE consistency', () {
    test('BPE tokenization produces consistent results', () {
      final tokenizer = createTestTokenizer();

      // Run multiple times to verify determinism
      const text = 'hello world test';
      final first = tokenizer.encode(text, addSpecialTokens: false);
      final second = tokenizer.encode(text, addSpecialTokens: false);

      expect(first.ids.toList(), equals(second.ids.toList()));
      expect(first.tokens, equals(second.tokens));
    });
  });

  group('SentencePieceTokenizer.fromBytes', () {
    test('loads a piece following correctly paired nested groups', () {
      const bytes = [
        startGroup, innerStart, innerEnd, endGroup,
        0x0A, 3, 0x0A, 1, 0x61, // A SentencePiece containing "a".
      ];
      expect(SentencePieceTokenizer.fromBytes(bytes).vocabSize, 1);
    });

    const invalidGroups = {
      'a mismatched outer group': [startGroup, innerEnd],
      'a mismatched inner group': [startGroup, innerStart, endGroup, endGroup],
      // Ignoring the mismatch would leave a valid sequence of closing tags.
      'a mismatched outer group end followed by the correct end': [
        startGroup,
        innerEnd,
        endGroup,
      ],
      'a mismatched inner group end followed by the correct ends': [
        startGroup,
        innerStart,
        endGroup,
        innerEnd,
        endGroup,
      ],
      'groups closed out of order': [
        startGroup,
        innerStart,
        endGroup,
        innerEnd,
      ],
      'a standalone end group': [endGroup],
      'an extra end group': [startGroup, endGroup, endGroup],
    };
    for (final entry in invalidGroups.entries) {
      test('rejects ${entry.key}', () {
        expect(
          () => SentencePieceTokenizer.fromBytes(entry.value),
          throwsStateError,
        );
      });
    }

    test('rejects a negative field length', () async {
      // A synchronous loop would block the test runner's own timeout.
      final result = ReceivePort();
      addTearDown(result.close);
      final worker = await Isolate.spawn((SendPort reply) {
        try {
          SentencePieceTokenizer.fromBytes(negativeLengthField);
          reply.send(null);
        } catch (error) {
          reply.send(error);
        }
      }, result.sendPort);
      addTearDown(() => worker.kill(priority: Isolate.immediate));

      expect(
        await result.first.timeout(const Duration(seconds: 5)),
        isA<StateError>(),
      );
    });

    test('rejects EOF after only the inner group closes', () {
      const bytes = [startGroup, startGroup, endGroup];
      expect(() => SentencePieceTokenizer.fromBytes(bytes), throwsStateError);
    });

    test('rejects deeply nested groups without overflowing the stack', () {
      const depth = 50000;
      final bytes = Uint8List(depth * 2)
        ..fillRange(0, depth, startGroup)
        ..fillRange(depth, depth * 2, endGroup);

      expect(() => SentencePieceTokenizer.fromBytes(bytes), throwsStateError);
    });
  });

  group('SentencePieceTokenizer input validation', () {
    late SentencePieceTokenizer tokenizer;

    setUpAll(() {
      tokenizer = createTestTokenizer();
    });

    test('encode throws for too long input', () {
      final longText = 'a' * 600000;

      expect(() => tokenizer.encode(longText), throwsArgumentError);
    });

    test('encode accepts input at max length', () {
      // Should not throw for exactly 500000 chars
      final text = 'a' * 500000;

      expect(() => tokenizer.encode(text), returnsNormally);
    });

    test('encodePair throws for too long first text', () {
      final longText = 'a' * 600000;

      expect(
        () => tokenizer.encodePair(longText, 'short'),
        throwsArgumentError,
      );
    });

    test('encodePair throws for too long second text', () {
      final longText = 'a' * 600000;

      expect(
        () => tokenizer.encodePair('short', longText),
        throwsArgumentError,
      );
    });
  });
}
