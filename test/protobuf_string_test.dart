import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/model/protobuf_reader.dart';
import 'package:test/test.dart';

// These small protobuf fields have single-byte lengths.
List<int> _field(int tag, List<int> data) => [tag, data.length, ...data];

void main() {
  for (final value in [
    '',
    'x',
    '한😀',
    '\ufeff',
    '\ufeffx',
    '\ufeff\ufeffx',
    'a\ufeffb',
  ]) {
    test(
      'reads literal runes ${value.runes.toList()} and leaves the next field intact',
      () {
        final data = utf8.encode(value);
        final reader = ProtobufReader(
          Uint8List.fromList([data.length, ...data, 1, 120]),
        );
        expect(reader.readString(), value);
        expect(reader.readString(), 'x');
        expect(reader.hasMore, isFalse);
      },
    );
  }
  test('retains malformed UTF-8 replacement behavior', () {
    final reader = ProtobufReader(
      Uint8List.fromList([2, 0xef, 0xbb, 4, 0xef, 0xbb, 0xbf, 0xff]),
    );
    expect(reader.readString(), '\ufffd');
    expect(reader.readString(), '\ufeff\ufffd');
  });
  test('native BPE vocabulary lookups remain bijective', () {
    const pieces = [
      '<unk>',
      '<s>',
      '</s>',
      'x',
      '\ufeffx',
      '\ufeff\ufeffx',
      '\ufeff',
      '▁',
    ];
    final t = SentencePieceTokenizer.fromBytes([
      for (final (id, piece) in pieces.indexed)
        ..._field(10, [
          ..._field(10, utf8.encode(piece)),
          24,
          id == 0
              ? 2
              : id < 3
              ? 3
              : 1,
        ]),
      ..._field(18, [8, 2, 24, pieces.length]),
      ..._field(26, [..._field(10, utf8.encode('identity')), 24, 0, 32, 0]),
    ]);
    expect(t.convertTokensToIds(pieces.sublist(3, 7)), [3, 4, 5, 6]);
    expect(t.convertIdsToTokens([3, 4, 5, 6]), pieces.sublist(3, 7));
    expect(t.normalizer.normalizerName, 'identity');
    expect(t.encode('x', addSpecialTokens: false).ids, [3]);
  });
  // SHA-pinned model from issue #50, flutter_edge_ai at 1eb0bc9320a75a3aad0a362fe181d91bc5ca1acf.
  final path = Platform.environment['EMBEDDINGGEMMA_MODEL'];
  test(
    'EmbeddingGemma vocabulary matches SentencePiece in both directions',
    () {
      final bytes = File(path!).readAsBytesSync();
      expect(
        sha256.convert(bytes).toString(),
        'd6daa52d93d7aad10e8388bd526c4e501d914b47177398d1d9621f1fe48438c7',
      );
      final t = SentencePieceTokenizer.fromBytes(bytes);
      const pieces = [
        '<?',
        '//',
        '#',
        '\ufeff',
        '\ufeff<?',
        '\ufeff\ufeff',
        '\ufeff\ufeff\ufeff\ufeff',
      ];
      const ids = [8510, 715, 236865, 237922, 140291, 88979, 180799];
      expect(t.convertTokensToIds(pieces), ids);
      expect(t.convertIdsToTokens(ids), pieces);

      // Python SentencePiece 0.2.3 reference, in ID order:
      // b = sp.id_to_piece(i).encode('utf-8')
      // digest.update(len(b).to_bytes(4, 'big') + b)
      expect(t.vocabSize, 262144);
      final reference = BytesBuilder();
      final length = ByteData(4);
      for (var id = 0; id < t.vocabSize; id++) {
        final piece = t.vocab.idToPiece(id);
        final actual = t.vocab.pieceToId(piece);
        if (actual != id) {
          fail('Piece $id maps back to $actual: ${piece.runes.toList()}');
        }
        final encoded = utf8.encode(piece);
        length.setUint32(0, encoded.length, Endian.big);
        reference.add(length.buffer.asUint8List());
        reference.add(encoded);
      }
      expect(
        sha256.convert(reference.takeBytes()).toString(),
        '5edf52ae4cc0abed0ad0f06d1dc609dfeaca1c1558a723a5e48210f933eb16ff',
      );
    },
    skip: path == null
        ? 'Set EMBEDDINGGEMMA_MODEL to the pinned model from #50'
        : false,
  );
}
