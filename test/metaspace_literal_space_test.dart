import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

/// A Gemma-style `tokenizer.json`: `Replace ' ' -> '▁'` as the normalizer,
/// `Metaspace(split: true)` as the pre-tokenizer, byte-fallback BPE.
/// Only literal U+0020 is whitespace to Metaspace, and a `▁` with nothing
/// after it is a word of its own. The expected ids were produced by Hugging
/// Face `tokenizers` 0.23.3 (`Tokenizer.encode(s, add_special_tokens=False)`)
/// on this exact JSON.
Map<String, dynamic> _miniMetaspaceBpe() {
  return {
    'version': '1.0',
    'added_tokens': [
      for (final (i, c) in ['<pad>', '<eos>', '<bos>', '<unk>'].indexed)
        {'id': i, 'content': c, 'special': true},
    ],
    'normalizer': {
      'type': 'Replace',
      'pattern': {'String': ' '},
      'content': '▁',
    },
    'pre_tokenizer': {
      'type': 'Metaspace',
      'replacement': '▁',
      'prepend_scheme': 'always',
      'split': true,
    },
    'post_processor': null,
    'decoder': {
      'type': 'Sequence',
      'decoders': [
        {
          'type': 'Replace',
          'pattern': {'String': '▁'},
          'content': ' ',
        },
        {'type': 'ByteFallback'},
        {'type': 'Fuse'},
      ],
    },
    'model': {
      'type': 'BPE',
      'unk_token': '<unk>',
      'fuse_unk': true,
      'byte_fallback': true,
      'ignore_merges': false,
      'vocab': {
        '<pad>': 0,
        '<eos>': 1,
        '<bos>': 2,
        '<unk>': 3,
        '▁': 4,
        'a': 5,
        'b': 6,
        '▁a': 7,
        '▁b': 8,
        '<0x09>': 9,
        '<0x0A>': 10,
        '<0x0D>': 11,
        '<0xC2>': 12,
        '<0xA0>': 13,
        '<0xE3>': 14,
        '<0x80>': 15,
      },
      'merges': [
        ['▁', 'a'],
        ['▁', 'b'],
      ],
    },
  };
}

const _golden = <(String, List<int>)>[
  ('', []),
  ('a', [7]),
  (' ', [4]),
  ('  ', [4, 4]),
  ('     ', [4, 4, 4, 4, 4]),
  ('a b', [7, 8]),
  ('a  b', [7, 4, 8]),
  ('a   b', [7, 4, 4, 8]),
  ('a b ', [7, 8, 4]),
  ('a b   ', [7, 8, 4, 4, 4]),
  (' a', [7]),
  ('\u{9}', [4, 9]),
  ('a\u{9}b', [7, 9, 6]),
  ('\u{9}a', [4, 9, 5]),
  ('a\u{a}b', [7, 10, 6]),
  ('a\u{d}\u{a}b', [7, 11, 10, 6]),
  ('\u{a0}', [4, 12, 13]),
  ('a\u{a0}b', [7, 12, 13, 6]),
  ('a\u{a0}\u{a0}b', [7, 12, 13, 12, 13, 6]),
  ('a\u{3000}b', [7, 14, 15, 15, 6]),
];

void main() {
  group(
    'Metaspace(split: true) after Replace(" " -> "▁") matches Hugging Face',
    () {
      final tokenizer = HuggingFaceTokenizerLoader.fromMap(_miniMetaspaceBpe());

      for (final (text, ids) in _golden) {
        test('encodes ${text.runes.toList()}', () {
          expect(tokenizer.encode(text, addSpecialTokens: false).ids, ids);
        });
      }
    },
  );
}
