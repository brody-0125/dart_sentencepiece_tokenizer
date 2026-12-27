import 'dart:convert';
import 'dart:typed_data';

/// Wire types in Protocol Buffers encoding.
class WireType {
  static const int varint = 0;
  static const int fixed64 = 1;
  static const int lengthDelimited = 2;
  static const int startGroup = 3;
  static const int endGroup = 4;
  static const int fixed32 = 5;
}

/// Minimal Protocol Buffers wire format reader for SentencePiece models.
class ProtobufReader {
  final Uint8List _data;
  int _position = 0;

  ProtobufReader(this._data);

  factory ProtobufReader.fromBytes(Uint8List data) => ProtobufReader(data);

  int get position => _position;
  int get length => _data.length;
  bool get hasMore => _position < _data.length;
  int get remaining => _data.length - _position;

  (int fieldNumber, int wireType)? readTag() {
    if (!hasMore) return null;

    final tag = _readVarint(isTag: true);
    final wireType = tag & 0x07;
    final fieldNumber = tag >> 3;
    if (fieldNumber == 0) {
      throw StateError('Protobuf field number zero is invalid');
    }

    return (fieldNumber, wireType);
  }

  int readVarint() => _readVarint(isTag: false);

  int _readVarint({required bool isTag}) {
    var result = 0;
    var shift = 0;

    while (true) {
      if (_position >= _data.length) {
        throw StateError('Unexpected end of data while reading varint');
      }

      final byte = _data[_position++];
      final payload = byte & 0x7F;
      // Tags have 29 field bits and 3 wire bits. Only four bits remain
      // in the fifth byte. Reject overflow before a shift can truncate it.
      if (isTag && shift >= 28 && payload > (shift == 28 ? 0x0f : 0)) {
        throw StateError('Protobuf field number exceeds 536870911');
      }
      result |= payload << shift;

      if ((byte & 0x80) == 0) {
        break;
      }

      shift += 7;
      if (shift >= 64) {
        throw StateError('Varint too long');
      }
    }

    return result;
  }

  int readSignedVarint() {
    final value = readVarint();
    // SentencePiece trainer IDs are protobuf `int32` fields, not `sint32`
    // fields. Decode both the compact positive form and sign-extended
    // negative form without applying ZigZag decoding.
    if (value <= 0x7FFFFFFF) return value;
    if (value <= 0xFFFFFFFF) return value - (1 << 32);
    return value - (1 << 64);
  }

  int readFixed32() {
    if (_position + 4 > _data.length) {
      throw StateError('Unexpected end of data while reading fixed32');
    }

    final value =
        _data[_position] |
        (_data[_position + 1] << 8) |
        (_data[_position + 2] << 16) |
        (_data[_position + 3] << 24);
    _position += 4;

    return value;
  }

  int readFixed64() {
    if (_position + 8 > _data.length) {
      throw StateError('Unexpected end of data while reading fixed64');
    }

    final low = readFixed32();
    final high = readFixed32();

    return (high << 32) | (low & 0xFFFFFFFF);
  }

  double readFloat() {
    if (_position + 4 > _data.length) {
      throw StateError('Unexpected end of data while reading float');
    }

    final bytes = ByteData.sublistView(_data, _position, _position + 4);
    _position += 4;

    return bytes.getFloat32(0, Endian.little);
  }

  double readDouble() {
    if (_position + 8 > _data.length) {
      throw StateError('Unexpected end of data while reading double');
    }

    final bytes = ByteData.sublistView(_data, _position, _position + 8);
    _position += 8;

    return bytes.getFloat64(0, Endian.little);
  }

  /// Reads the length of a length-delimited field and checks that its data is
  /// there. A 10-byte varint can decode to a negative [int].
  int _readLength() {
    final length = readVarint();
    if (length < 0 || length > remaining) {
      throw StateError(
        'Unexpected end of data while reading bytes (need $length, have $remaining)',
      );
    }
    return length;
  }

  Uint8List readBytes() {
    final length = _readLength();
    final bytes = Uint8List.sublistView(_data, _position, _position + length);
    _position += length;

    return bytes;
  }

  String readString() {
    final bytes = readBytes();
    return utf8.decode(bytes, allowMalformed: true);
  }

  bool readBool() => readVarint() != 0;

  ProtobufReader readEmbeddedMessage() {
    final bytes = readBytes();
    return ProtobufReader(bytes);
  }

  void skipField((int fieldNumber, int wireType) tag) {
    final (fieldNumber, wireType) = tag;
    switch (wireType) {
      case WireType.varint:
        readVarint();
      case WireType.fixed64:
        _position += 8;
      case WireType.lengthDelimited:
        final length = _readLength();
        _position += length;
      case WireType.startGroup:
        _skipGroup(fieldNumber);
      case WireType.endGroup:
        throw StateError('Unexpected end of protobuf group $fieldNumber');
      case WireType.fixed32:
        _position += 4;
      default:
        throw StateError('Unknown wire type: $wireType');
    }

    if (_position > _data.length) {
      throw StateError('Skipped past end of data');
    }
  }

  void _skipGroup(int openingField) {
    // Matches the default protobuf nesting limit in Java and C++.
    const maxGroupDepth = 100;

    // The caller has already consumed the opening tag.
    final openGroups = [openingField];
    while (openGroups.isNotEmpty) {
      final tag = readTag();
      if (tag == null) {
        throw StateError('Unexpected end of data while skipping group');
      }

      final (fieldNumber, wireType) = tag;
      switch (wireType) {
        case WireType.startGroup:
          if (openGroups.length == maxGroupDepth) {
            throw StateError('Protobuf group nesting exceeds $maxGroupDepth');
          }
          openGroups.add(fieldNumber);
        case WireType.endGroup:
          final expected = openGroups.removeLast();
          if (fieldNumber != expected) {
            throw StateError(
              'Expected end of protobuf group $expected, got $fieldNumber',
            );
          }
        default:
          skipField(tag);
      }
    }
  }

  void reset() {
    _position = 0;
  }

  void seek(int position) {
    if (position < 0 || position > _data.length) {
      throw RangeError.range(position, 0, _data.length, 'position');
    }
    _position = position;
  }

  Uint8List readRemainingBytes() {
    final bytes = Uint8List.sublistView(_data, _position);
    _position = _data.length;
    return bytes;
  }

  ProtobufReader subReader(int length) {
    if (_position + length > _data.length) {
      throw StateError('Cannot create sub-reader past end of data');
    }

    final subData = Uint8List.sublistView(_data, _position, _position + length);
    _position += length;

    return ProtobufReader(subData);
  }
}

extension ProtobufReaderPackedExtension on ProtobufReader {
  List<int> readPackedVarints() {
    final bytes = readBytes();
    final reader = ProtobufReader(bytes);
    final result = <int>[];

    while (reader.hasMore) {
      result.add(reader.readVarint());
    }

    return result;
  }

  List<int> readPackedFixed32() {
    final bytes = readBytes();
    final count = bytes.length ~/ 4;
    final result = List<int>.filled(count, 0);
    final view = ByteData.sublistView(bytes);

    for (var i = 0; i < count; i++) {
      result[i] = view.getInt32(i * 4, Endian.little);
    }

    return result;
  }

  Float32List readPackedFloats() {
    final bytes = readBytes();
    final count = bytes.length ~/ 4;
    final result = Float32List(count);
    final view = ByteData.sublistView(bytes);

    for (var i = 0; i < count; i++) {
      result[i] = view.getFloat32(i * 4, Endian.little);
    }

    return result;
  }

  Float64List readPackedDoubles() {
    final bytes = readBytes();
    final count = bytes.length ~/ 8;
    final result = Float64List(count);
    final view = ByteData.sublistView(bytes);

    for (var i = 0; i < count; i++) {
      result[i] = view.getFloat64(i * 8, Endian.little);
    }

    return result;
  }
}
