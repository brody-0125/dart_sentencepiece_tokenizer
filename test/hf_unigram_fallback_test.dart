import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

// Goldens from tokenizers 0.23.3, except the per-scalar byte spans (#45)
// and the library's explicit fuse_unk=false override.
SentencePieceTokenizer _model({
  bool? bytes = true,
  Map<String, dynamic>? decoder = const {'type': 'ByteFallback'},
  bool? special,
  bool? fuse,
  bool partial = false,
}) => HuggingFaceTokenizerLoader.fromMap({
  'normalizer': {'type': 'Sequence', 'normalizers': []},
  'model': {
    'type': 'Unigram',
    'unk_id': 0,
    if (bytes != null) 'byte_fallback': bytes,
    if (fuse != null) 'fuse_unk': fuse,
    'vocab': [
      ['<unk>', 0],
      ['a', -1],
      ['b', -1],
      if (partial) ...[
        ['<0xC3>', -1],
        ['<0xA9>', -1],
      ] else ...[
        ['▁', -1],
        for (var b = 0; b < 256; b++)
          ['<0x${b.toRadixString(16).toUpperCase().padLeft(2, '0')}>', -1],
      ],
    ],
  },
  if (special != null)
    'added_tokens': [
      {'id': 0, 'content': '<unk>', 'special': special, 'normalized': false},
    ],
  'decoder': decoder,
});

Iterable<SentencePieceTokenizer> _both(SentencePieceTokenizer model) => [
  model,
  TokenizerJsonLoader.fromJsonString(model.toJson()),
];

void main() {
  for (final bytes in [true, false, null]) {
    for (final decoder in [true, false]) {
      test(
        'model byte_fallback=$bytes, ByteFallback decoder=$decoder',
        () async {
          final model = _model(
            bytes: bytes,
            decoder: decoder ? {'type': 'ByteFallback'} : null,
          );
          for (final t in _both(model)) {
            expect(t.vocab.hasByteFallback, bytes == true);
            final e = t.encode('a中b', addSpecialTokens: false);
            expect(e.ids, bytes == true ? [1, 232, 188, 177, 2] : [1, 0, 2]);
            expect(
              t.decode([1, 232, 188, 177, 2]),
              decoder ? 'a中b' : 'a <0xE4> <0xB8> <0xAD> b',
            );
            expect(t.decode([1, 69, 2]), decoder ? 'aAb' : 'a <0x41> b');
            expect(t.decode([1, 0, 2]), decoder ? 'a<unk>b' : 'a <unk> b');
            final batch = await t.encodeBatchParallel(
              List.filled(8, 'a中b'),
              numWorkers: 2,
              addSpecialTokens: false,
            );
            for (final b in batch) {
              expect(b.ids, e.ids);
              expect(b.offsets, e.offsets);
            }
          }
        },
      );
    }
  }
  test(
    'fallback checks the entire fused run before emitting any bytes',
    () async {
      for (final t in _both(_model(partial: true))) {
        const input = 'aébaé中a';
        for (final e in [
          t.encode(input, addSpecialTokens: false),
          ...await t.encodeBatchParallel(
            List.filled(8, input),
            numWorkers: 2,
            addSpecialTokens: false,
          ),
        ]) {
          expect(e.ids, [1, 3, 4, 2, 1, 0, 1]);
          expect(e.offsets, [
            (0, 1),
            (1, 2),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 6),
            (6, 7),
          ]);
          expect(t.decode(e.ids), 'aéba<unk>a');
        }
        expect(t.encode('a中éb', addSpecialTokens: false).ids, [1, 0, 2]);
        expect(t.encode('aèb', addSpecialTokens: false).ids, [1, 0, 2]);
        expect(t.encode('aéébb', addSpecialTokens: false).offsets, [
          (0, 1),
          (1, 2),
          (1, 2),
          (2, 3),
          (2, 3),
          (3, 4),
          (4, 5),
        ]);
      }
    },
  );
  test('an ordinary unknown label can be part of a byte run', () {
    for (final t in _both(_model())) {
      const input = '中<unk>😀';
      final e = t.encode(input, addSpecialTokens: false);
      expect(e.ids, [for (final b in utf8.encode(input)) b + 4]);
      expect(t.decode(e.ids), input);
      expect(t.encode('<unk>', addSpecialTokens: false).ids, [0]);
    }
  });
  test('added token boundaries and special flags are independent', () {
    for (final special in [true, false]) {
      for (final t in _both(_model(special: special))) {
        final e = t.encode('中<unk>😀', addSpecialTokens: false);
        expect(e.ids, [232, 188, 177, 0, 244, 163, 156, 132]);
        expect(t.decode(e.ids), special ? '中😀' : '中<unk>😀');
        expect(t.decode(e.ids, skipSpecialTokens: false), '中<unk>😀');
      }
    }
  });
  test('explicit fuse_unk=false limits byte fallback to one character', () {
    for (final t in _both(_model(partial: true, fuse: false))) {
      final e = t.encode('aé中😀b', addSpecialTokens: false);
      expect(e.ids, [1, 3, 4, 0, 0, 2]);
      expect(e.offsets, [(0, 1), (1, 2), (1, 2), (2, 3), (3, 4), (4, 5)]);
    }
  });
  test('without decoder skip registered special tokens before joining', () {
    for (final t in _both(_model(special: true, decoder: null))) {
      expect(t.decode([1, 0, 2]), 'a b');
      expect(t.decode([1, 0, 2], skipSpecialTokens: false), 'a <unk> b');
      expect(t.decode([3, 1]), '▁ a');
    }
  });
  test('a decoder without ByteFallback keeps the byte labels', () {
    for (final t in _both(_model(decoder: {'type': 'Fuse'}))) {
      expect(t.decode([1, 69, 2]), 'a<0x41>b');
    }
  });
  test('HF filters specials before decoding a byte sequence', () {
    final model = _model(
      special: true,
      decoder: {
        'type': 'Sequence',
        'decoders': [
          {'type': 'ByteFallback'},
          {'type': 'Fuse'},
        ],
      },
    );
    for (final t in _both(model)) {
      expect(t.decode([199, 0, 173]), 'é');
      expect(t.decode([199, 0, 173], skipSpecialTokens: false), '�<unk>�');
      expect(t.decode([232, 188]), '��');
      expect(t.decode([69, 259, 70]), '���');
      expect(t.decode([243, 191, 195, 69]), '\uFEFFA');
      expect(t.decode([1, 259, 2]), 'a�b');
    }
  });
  test('legacy snapshots retain their original decoding rules', () {
    final snapshot =
        jsonDecode(_model(decoder: null).toJson()) as Map<String, dynamic>;
    expect(snapshot.remove('hf_unigram_decoder'), 'none');
    final old = TokenizerJsonLoader.fromJsonString(jsonEncode(snapshot));
    expect(old.decode([1, 0, 69, 2]), 'aAb');
  });
  test('rejects conflicting or unknown snapshot decoder policies', () {
    final snapshot = jsonDecode(_model().toJson()) as Map<String, dynamic>;
    for (final invalid in [
      {'hf_unigram_decoder': 'missing'},
      {'hf_unigram_decoder': null},
      {'native_unigram': true},
      {'model_type': 'bpe'},
    ]) {
      expect(
        () => TokenizerJsonLoader.fromJsonString(
          jsonEncode({...snapshot, ...invalid}),
        ),
        throwsFormatException,
      );
    }
  });
}
