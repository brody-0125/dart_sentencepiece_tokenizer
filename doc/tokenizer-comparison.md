# Choosing a tokenizer for Dart

| Input or requirement | First choice | Check before deployment |
|---|---|---|
| SentencePiece protobuf, no native binaries | `SentencePieceTokenizer.fromBytes` | Compare raw IDs with Python on the same bytes |
| Hugging Face JSON | Check the [component matrix](../README.md#compatibility-matrix) | Verify normalizer, pre-tokenizer, merges and post-processing |
| WordPiece, GPT-specific encodings or unsupported JSON stages | Use a tokenizer implementing that pipeline | Compare with the original inference stack |
| Preserve a configured instance | Export a package snapshot | Test an upgrade with the [migration guide](native-unigram-migration.md) |

A matching vocabulary size or a successful round trip can hide ID differences.
Check complete ID sequences before sharing an embedding index between runtimes.
