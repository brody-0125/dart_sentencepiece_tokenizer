// Run on auxiliary/GraphemeBreakTest.txt (Unicode 17.0.0).
import 'dart:io';
import 'package:crypto/crypto.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/normalizer/grapheme.dart';

void main(List<String> args) {
  final file = File(args.single);
  if (sha256.convert(file.readAsBytesSync()).toString() !=
      'e2d134d2c52919bace503ebb6a551c1855fe1a1faec18478c78fff254a1793ec') {
    throw StateError('Expected Unicode 17.0.0 GraphemeBreakTest.txt');
  }
  var checked = 0;
  for (final line in file.readAsLinesSync()) {
    final body = line.split('#').first.trim();
    if (body.isEmpty) continue;
    final text = <int>[];
    final expected = <int>[];
    for (final field in body.split(RegExp(r'\s+'))) {
      if (field == '÷') {
        if (text.isNotEmpty) expected.add(text.length);
      } else if (field != '×') {
        text.add(int.parse(field, radix: 16));
      }
    }
    final actual = graphemeEnds(String.fromCharCodes(text)).toList();
    if (actual.toString() != expected.toString()) {
      throw StateError('$body -> $actual, expected $expected');
    }
    checked++;
  }
  print('$checked grapheme boundary checks passed');
}
