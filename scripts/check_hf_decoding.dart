// Invoked by hf_bpe_decoding.py with a pinned tokenizer and Python ID rows.
import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';

import 'check_default_decoding.dart' show readIds, writeDecodes;

void main(List<String> args) {
  final rows = readIds(args.last);
  final tokenizer = HuggingFaceTokenizerLoader.fromJsonFileSync(
    args.first,
    compatibilityMode: HfCompatibilityMode.huggingFace,
  );
  writeDecodes(tokenizer, rows);
  writeDecodes(TokenizerJsonLoader.fromJsonString(tokenizer.toJson()), rows);
}
