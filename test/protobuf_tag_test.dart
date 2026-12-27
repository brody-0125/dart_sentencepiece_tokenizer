import 'dart:typed_data';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/model/protobuf_reader.dart';
import 'package:test/test.dart';

void main() {
  ProtobufReader reader(List<int> bytes) =>
      ProtobufReader(Uint8List.fromList(bytes));

  for (final wire in [
    WireType.varint,
    WireType.fixed64,
    WireType.lengthDelimited,
    WireType.startGroup,
    WireType.endGroup,
    WireType.fixed32,
  ]) {
    test('field number boundaries for wire type $wire', () {
      final low = reader([8 + wire]);
      expect(low.readTag(), (1, wire));
      expect(low.readTag(), isNull);
      final high = reader([0xf8 + wire, 0xff, 0xff, 0xff, 0x0f]);
      expect(high.readTag(), (536870911, wire));
      expect(high.readTag(), isNull);
    });
    test('rejects field zero for wire type $wire', () {
      expect(reader([wire]).readTag, throwsStateError);
    });
    test('rejects field 536870912 for wire type $wire', () {
      expect(
        reader([0x80 + wire, 0x80, 0x80, 0x80, 0x10]).readTag,
        throwsStateError,
      );
    });
  }
  test('zero extension preserves an in-range tag and EOF', () {
    final r = reader([0x88, ...List.filled(8, 0x80), 0]);
    expect(r.readTag(), (1, WireType.varint));
    expect(r.readTag(), isNull);
  });
  test('a tag cannot wrap to a valid field in a 64-bit int', () {
    expect(
      reader([0x88, ...List.filled(8, 0x80), 2]).readTag,
      throwsStateError,
    );
  });
  test('valid maximum group can be skipped before a normal field', () {
    final r = reader([
      0xfb,
      0xff,
      0xff,
      0xff,
      0x0f,
      0xfc,
      0xff,
      0xff,
      0xff,
      0x0f,
      8,
      0,
    ]);
    r.skipField(r.readTag()!);
    expect(r.readTag(), (1, WireType.varint));
    expect(r.readVarint(), 0);
    expect(r.readTag(), isNull);
  });
  test('ordinary 64-bit varints remain independent of tag limits', () {
    expect(reader([0x80, 0x80, 0x80, 0x80, 0x10]).readVarint(), 4294967296);
  });
  test('rejects a zero field group in the model or a nested group', () {
    for (final bytes in [
      [3, 4],
      [0x33, 3, 4, 0x34],
      [0x33, 0, 1, 0x34],
      [0x0a, 2, 0, 1],
    ]) {
      expect(
        () => SentencePieceTokenizer.fromBytes(bytes),
        throwsStateError,
        reason: bytes.toString(),
      );
    }
  });
}
