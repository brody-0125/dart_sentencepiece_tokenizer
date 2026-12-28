import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

void main(List<String> args) {
  final tokenizer = SentencePieceTokenizer.fromBytes(
    File(args.first).readAsBytesSync(),
  );
  final inputs = (jsonDecode(File(args.last).readAsStringSync()) as List)
      .cast<String>();
  stdout.writeln(
    jsonEncode([
      for (final input in inputs)
        tokenizer.encode(input, addSpecialTokens: false).ids,
    ]),
  );
}
