import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:dart_sentencepiece_tokenizer/src/sentencepiece/algorithm/bpe_algorithm_optimized.dart';
import 'package:test/test.dart';

// #83, Python tokenizers 0.23.3. Each row gives the IDs with fallback
// disabled and enabled. The vocabulary reserves 0 for UNK and 1 for "a".
const _cases = [
  ('é', [0], [197, 171]),
  ('a', [1], [1]),
  ('aa', [1, 1], [1, 1]),
  ('aé', [1, 0], [1, 197, 171]),
  ('éa', [0, 1], [197, 171, 1]),
  ('한', [0], [239, 151, 158]),
  ('🫠', [0], [242, 161, 173, 162]),
  ('', <int>[], <int>[]),
];

Map<String, dynamic> _spec(bool? flag, bool decoder) => {
  'normalizer': {
    'type': 'Replace',
    'pattern': {'String': 'z'},
    'content': 'q',
  },
  'pre_tokenizer': {'type': 'WhitespaceSplit'},
  if (decoder) 'decoder': {'type': 'ByteFallback'},
  'model': {
    'type': 'BPE',
    'unk_token': '<unk>',
    'fuse_unk': false,
    if (flag != null) 'byte_fallback': flag,
    'merges': <String>[],
    'vocab': {
      '<unk>': 0,
      'a': 1,
      for (var i = 0; i < 256; i++)
        '<0x${i.toRadixString(16).padLeft(2, '0').toUpperCase()}>': i + 2,
    },
  },
};

void main() {
  // Python tokenizers 0.23.3 and published 1.4.4, respectively.
  for (final (name, labels, special, expected, legacy) in [
    ('lowercase only', {'<0xc3>': 2, '<0xa9>': 3}, false, [0], [2, 3]),
    (
      'case collision',
      {'<0xC3>': 2, '<0xA9>': 3, '<0xa9>': 4},
      false,
      [2, 3],
      [2, 4],
    ),
    ('registered special', <String, int>{}, true, [197, 171], [0, 171]),
  ]) {
    test('exact byte labels with $name', () async {
      final spec = _spec(true, true);
      if (special) {
        spec['added_tokens'] = [
          {
            'id': 197,
            'content': '<0xC3>',
            'special': true,
            'normalized': false,
          },
        ];
      } else {
        spec['model']['vocab'] = {'<unk>': 0, 'a': 1, ...labels};
      }
      for (final (t, ids) in [
        (
          HuggingFaceTokenizerLoader.fromMap(
            spec,
            compatibilityMode: HfCompatibilityMode.huggingFace,
          ),
          expected,
        ),
        (HuggingFaceTokenizerLoader.fromMap(spec), legacy),
      ]) {
        final restored = TokenizerJsonLoader.fromJsonString(t.toJson());
        for (final tokenizer in [t, restored]) {
          expect(tokenizer.encode('é', addSpecialTokens: false).ids, ids);
          expect(
            BpeAlgorithmOptimized(
              vocab: tokenizer.vocab,
              byteFallback: true,
            ).tokenize('é'),
            ids,
          );
        }
        final batch = await restored.encodeBatchParallel(
          List.filled(8, 'é'),
          numWorkers: 2,
          addSpecialTokens: false,
        );
        expect(batch.map((e) => e.ids), everyElement(equals(ids)));
      }
    });
  }

  for (final flag in [null, false, true]) {
    for (final decoder in [false, true]) {
      group('byte_fallback=${flag ?? 'omitted'}, decoder=$decoder', () {
        final spec = _spec(flag, decoder);
        final hf = HuggingFaceTokenizerLoader.fromMap(
          spec,
          compatibilityMode: HfCompatibilityMode.huggingFace,
        );
        final defaults = HuggingFaceTokenizerLoader.fromMap(spec);
        final routes = [
          (hf, flag == true),
          // Published 1.4.4 inferred a missing flag from the decoder.
          (defaults, flag ?? decoder),
        ];
        final restored = [
          for (final (t, _) in routes)
            TokenizerJsonLoader.fromJsonString(t.toJson()),
        ];
        final batches = <List<Encoding>>[];
        setUpAll(() async {
          // Eight inputs and no added-token rules exercise real isolates.
          for (final t in restored) {
            batches.add(
              await t.encodeBatchParallel(
                [for (final c in _cases) c.$1],
                numWorkers: 2,
                addSpecialTokens: false,
              ),
            );
          }
        });

        for (final (i, (input, disabled, enabled)) in _cases.indexed) {
          test(input.isEmpty ? 'empty' : input, () {
            for (final (j, (t, fallback)) in routes.indexed) {
              final ids = fallback ? enabled : disabled;
              // Every byte of a rune shares its source span.
              final offsets = [
                for (final (k, rune) in input.runes.indexed)
                  ...List.filled(
                    fallback
                        ? utf8.encode(String.fromCharCode(rune)).length
                        : 1,
                    (k, k + 1),
                  ),
              ];
              for (final e in [
                t.encode(input, addSpecialTokens: false),
                restored[j].encode(input, addSpecialTokens: false),
                batches[j][i],
              ]) {
                expect(e.ids, ids);
                expect(e.offsets, offsets);
                expect(e.attentionMask, List.filled(ids.length, 1));
                expect(e.typeIds, List.filled(ids.length, 0));
              }
              final optimized = BpeAlgorithmOptimized(
                vocab: t.vocab,
                byteFallback: t.vocab.hasByteFallback,
              );
              expect(optimized.tokenize(input), ids);
            }
          });
        }
      });
    }
  }
}
