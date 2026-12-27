import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

import 'precompiled_charsmap_builder.dart';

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
  group('Metaspace source offsets and byte fallback', () {
    final model = _miniMetaspaceBpe();
    model['model']['vocab'].addAll({
      '<0xC3>': 16, '<0xA9>': 17, // é
      '<0xF0>': 18, '<0x9F>': 19, '<0x98>': 20, // 😀 ends in 0x80
    });
    final tokenizer = HuggingFaceTokenizerLoader.fromMap(model);

    group('UTF-8 decoding', () {
      test('decodes known IDs independently of the encoder', () {
        expect(tokenizer.decode([7, 16, 17, 6]), 'aéb');
        expect(
          tokenizer.decode([16, 17, 14, 15, 15, 18, 19, 20, 15]),
          'é\u3000😀',
        );
        expect(tokenizer.decode([2, 16, 17, 1]), 'é');
        expect(
          tokenizer.decode([2, 16, 17, 1], skipSpecialTokens: false),
          '<bos>é<eos>',
        );
      });

      test('malformed runs stop at ordinary and skipped special tokens', () {
        expect(tokenizer.decode([16, 6, 17]), '�b�');
        expect(tokenizer.decode([16, 1, 17]), '��');
        expect(
          tokenizer.decode([16, 1, 17], skipSpecialTokens: false),
          '�<eos>�',
        );
        expect(
          tokenizer.decodeBatch([
            [18, 19, 20],
            [15],
            [16, 17],
            [],
          ]),
          ['�', '�', 'é', ''],
        );
      });

      test('preserves U+FEFF inside text at a byte-run boundary', () {
        final json = _miniMetaspaceBpe();
        json['model']['vocab'].addAll({
          '<0xEF>': 16,
          '<0xBB>': 17,
          '<0xBF>': 18,
        });
        final bom = HuggingFaceTokenizerLoader.fromMap(json);
        expect(bom.decode([7, 16, 17, 18, 6]), 'a\ufeffb');
      });

      test(
        'streams complete characters and flushes a truncated tail',
        () async {
          const ids = [7, 5, 5, 5, 18, 19, 20, 15, 16, 17, 6, 18, 19];
          final chunks = await tokenizer
              .decodeStream(Stream.fromIterable(ids))
              .toList();
          expect(chunks.join(), 'aaaa😀éb�');
          final output = StringBuffer();
          tokenizer.decodeWithCallback(ids, output.write);
          expect(output.toString(), 'aaaa😀éb�');
        },
      );
    });

    test('adjacent fallback runs keep their own spans and the suffix', () {
      const samples = ['\t', '\n', 'é', '\u00a0', '\u3000', '😀'];
      for (final left in samples) {
        for (final right in samples) {
          final text = 'a$left${right}b';
          final e = tokenizer.encode(text, addSpecialTokens: false);
          final expected = [
            (0, 1),
            for (final _ in utf8.encode(left)) (1, 2),
            for (final _ in utf8.encode(right)) (2, 3),
            (3, 4),
          ];
          expect(e.offsets, expected, reason: text.runes.toList().toString());
          expect(e.ids.last, 6);
          expect(e.wordIds, List.filled(expected.length, 0));
          expect(tokenizer.decode(e.ids), text);
        }
      }
    });

    test('fallback after a special token uses original rune positions', () {
      final e = tokenizer.encode('😀<eos>éb', addSpecialTokens: false);
      expect(e.ids, [4, 18, 19, 20, 15, 1, 4, 16, 17, 6]);
      expect(e.offsets, [
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
        (1, 6),
        (6, 7),
        (6, 7),
        (6, 7),
        (7, 8),
      ]);
    });

    test('a missing fallback byte shares the source span with its lead', () {
      final json = _miniMetaspaceBpe();
      json['model']['vocab']['<0xC3>'] = 16; // No 0xA9 for é.
      final partial = HuggingFaceTokenizerLoader.fromMap(json);
      final e = partial.encode('aéb', addSpecialTokens: false);
      expect(e.ids, [7, 16, 3, 6]);
      expect(e.offsets, [(0, 1), (1, 2), (1, 2), (2, 3)]);
    });

    group('Unigram byte fallback', () {
      final json = _miniMetaspaceBpe();
      final vocab = model['model']['vocab'] as Map<String, int>;
      json['model'] = {
        'type': 'Unigram',
        'unk_id': 3,
        'byte_fallback': true,
        'vocab': [
          for (final piece in vocab.keys) [piece, -1.0],
        ],
      };
      final unigram = HuggingFaceTokenizerLoader.fromMap(json);

      test('preserves UTF-8 byte order and source spans', () {
        final e = unigram.encode('aéb', addSpecialTokens: false);
        expect(e.ids, [7, 16, 17, 6]);
        expect(e.offsets, [(0, 1), (1, 2), (1, 2), (2, 3)]);
      });

      test('keeps adjacent fallback runs in UTF-8 order', () {
        const samples = ['\t', 'é', '\u00a0', '\u3000', '😀'];
        for (final left in samples) {
          for (final right in samples) {
            final text = 'a$left${right}b';
            final e = unigram.encode(text, addSpecialTokens: false);
            final reason = text.runes.toList().toString();
            expect(e.ids, [
              7,
              for (final byte in utf8.encode(left + right))
                unigram.vocab.valueToByteToken(byte)!,
              6,
            ], reason: reason);
            expect(e.offsets, [
              (0, 1),
              for (final _ in utf8.encode(left)) (1, 2),
              for (final _ in utf8.encode(right)) (2, 3),
              (3, 4),
            ], reason: reason);
            expect(e.wordIds, List.filled(e.ids.length, 0), reason: reason);
            expect(unigram.decode(e.ids), text, reason: reason);
          }
        }
      });

      test('a missing byte prevents fallback for the fused run', () {
        final e = unigram.encode('aéxb', addSpecialTokens: false);
        expect(e.ids, [7, 3, 6]);
        expect(e.offsets, [(0, 1), (1, 3), (3, 4)]);
      });

      test('unfused fallback preserves byte order before a missing byte', () {
        final unfused = HuggingFaceTokenizerLoader.fromMap({
          ...json,
          'model': {
            ...json['model'] as Map<String, dynamic>,
            'fuse_unk': false,
          },
        });
        final e = unfused.encode('aéxb', addSpecialTokens: false);
        expect(e.ids, [7, 16, 17, 3, 6]);
        expect(e.offsets, [(0, 1), (1, 2), (1, 2), (2, 3), (3, 4)]);
      });
    });

    test('a charsmap changing a letter preserves separate space spans', () {
      final json = _miniMetaspaceBpe();
      json['normalizer'] = {
        'type': 'Precompiled',
        'precompiled_charsmap': base64Encode(
          buildPrecompiledCharsmapBlob({'A': 'a'}),
        ),
      };
      final mapped = HuggingFaceTokenizerLoader.fromMap(json);
      final e = mapped.encode('A  b', addSpecialTokens: false);
      expect(e.ids, [7, 4, 8]);
      expect(e.offsets, [(0, 1), (1, 2), (2, 4)]);
    });

    for (final (text, ids, offsets) in [
      ('ab', [7, 6], [(0, 1), (1, 2)]),
      ('a\tb', [7, 9, 6], [(0, 1), (1, 2), (2, 3)]),
      ('aéb', [7, 16, 17, 6], [(0, 1), (1, 2), (1, 2), (2, 3)]),
      (
        'b\u00a0ab',
        [8, 12, 13, 5, 6],
        [(0, 1), (1, 2), (1, 2), (2, 3), (3, 4)],
      ),
      (
        'b\u3000ab',
        [8, 14, 15, 15, 5, 6],
        [(0, 1), (1, 2), (1, 2), (1, 2), (2, 3), (3, 4)],
      ),
      (
        'a😀éb',
        [7, 18, 19, 20, 15, 16, 17, 6],
        [(0, 1), (1, 2), (1, 2), (1, 2), (1, 2), (2, 3), (2, 3), (3, 4)],
      ),
    ]) {
      test('maps tokens to source runes for ${text.runes.toList()}', () {
        final e = tokenizer.encode(text, addSpecialTokens: false);
        expect(e.ids, ids);
        expect(e.wordIds, List.filled(ids.length, 0));
        expect(e.offsets, offsets);
      });
    }

    for (final split in [true, false]) {
      final json = _miniMetaspaceBpe();
      json['pre_tokenizer']['split'] = split;
      final spaces = HuggingFaceTokenizerLoader.fromMap(json);
      for (final (text, ids, offsets) in [
        ('  ', [4, 4], [(0, 1), (1, 2)]),
        ('a  ', [7, 4, 4], [(0, 1), (1, 2), (2, 3)]),
        ('a  b', [7, 4, 8], [(0, 1), (1, 2), (2, 4)]),
      ]) {
        test('preserves spaces in "$text" with split=$split', () {
          final e = spaces.encode(text, addSpecialTokens: false);
          expect(e.ids, ids);
          expect(e.wordIds, List.generate(ids.length, (i) => split ? i : 0));
          expect(e.offsets, offsets);
        });
      }
    }

    test('WhitespaceSplit excludes only the leading marker of each word', () {
      final json = _miniMetaspaceBpe();
      json['pre_tokenizer'] = {
        'type': 'Sequence',
        'pretokenizers': [
          {'type': 'WhitespaceSplit'},
          json['pre_tokenizer'],
        ],
      };
      final words = HuggingFaceTokenizerLoader.fromMap(json);
      final e = words.encode('ab\tba', addSpecialTokens: false);
      expect(e.ids, [7, 6, 8, 5]);
      expect(e.wordIds, [0, 0, 1, 1]);
      expect(e.offsets, [(0, 1), (1, 2), (3, 4), (4, 5)]);
    });
  });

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
