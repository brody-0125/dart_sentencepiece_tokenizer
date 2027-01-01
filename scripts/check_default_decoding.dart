// This driver also runs against the published 1.4.4 package to reproduce
// the default-mode digests used by hf_bpe_decoding.py.
import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

List<List<int>> readIds(String file) => [
  for (final row in jsonDecode(File(file).readAsStringSync()) as List)
    List<int>.from(row as List),
];

void writeDecodes(SentencePieceTokenizer tokenizer, List<List<int>> rows) {
  stdout.writeln(
    jsonEncode([
      for (final ids in rows)
        [
          tokenizer.decode(ids),
          tokenizer.decode(ids, skipSpecialTokens: false),
        ],
    ]),
  );
}

void main(List<String> args) {
  writeDecodes(
    HuggingFaceTokenizerLoader.fromJsonFileSync(args.first),
    readIds(args.last),
  );
}
