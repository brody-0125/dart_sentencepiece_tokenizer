import 'dart:convert';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:test/test.dart';

const _bytes = {'type': 'ByteFallback'};
const _fuse = {'type': 'Fuse'};
const _sequence = {
  'type': 'Sequence',
  'decoders': [
    {
      'type': 'Replace',
      'pattern': {'String': '▁'},
      'content': ' ',
    },
    _bytes,
    _fuse,
    {'type': 'Strip', 'content': ' ', 'start': 1, 'stop': 0},
  ],
};

Map<String, dynamic> _spec(Object? decoder, {bool? fallback}) => {
  'normalizer': {
    'type': 'Replace',
    'pattern': {'String': 'z'},
    'content': 'q',
  },
  'pre_tokenizer': {'type': 'WhitespaceSplit'},
  'model': {
    'type': 'BPE',
    'unk_token': '<unk>',
    if (fallback != null) 'byte_fallback': fallback,
    'merges': <String>[],
    'vocab': {
      '<unk>': 0,
      'a': 1,
      for (var i = 0; i < 256; i++)
        '<0x${i.toRadixString(16).padLeft(2, '0').toUpperCase()}>': i + 2,
      '<s>': 258,
      '▁a': 259,
      '<z>': 260,
      '<0xa9>': 261,
    },
  },
  'added_tokens': [
    {'id': 258, 'content': '<s>', 'special': true, 'normalized': false},
    {'id': 260, 'content': '<z>', 'special': true, 'normalized': true},
  ],
  if (decoder != null) 'decoder': decoder,
};

SentencePieceTokenizer _load(Object? decoder, {bool? fallback}) =>
    HuggingFaceTokenizerLoader.fromMap(
      _spec(decoder, fallback: fallback),
      compatibilityMode: HfCompatibilityMode.huggingFace,
    );

Future<void> _check(
  SentencePieceTokenizer t,
  List<int> ids,
  String text, {
  bool skip = true,
}) async {
  for (final model in [t, TokenizerJsonLoader.fromJsonString(t.toJson())]) {
    expect(model.decode(ids, skipSpecialTokens: skip), text);
    expect(model.decodeBatch([ids, []], skipSpecialTokens: skip), [text, '']);
    expect(
      await model
          .decodeStream(Stream.fromIterable(ids), skipSpecialTokens: skip)
          .join(),
      text,
    );
  }
}

void main() {
  // Reference outputs from tokenizers 0.23.3 for the same IDs (#88).
  for (final (decoder, text, pair) in [
    (null, '<0xC3> <0xA9>', 'a a'),
    (_fuse, '<0xC3><0xA9>', 'aa'),
    (_bytes, 'é', 'aa'),
    (_sequence, 'é', 'aa'),
  ]) {
    for (final flag in [null, false, true]) {
      test('${decoder?['type']} decoder with byte_fallback=$flag', () async {
        final t = _load(decoder, fallback: flag);
        expect(
          t.encode('é', addSpecialTokens: false).ids,
          flag == true ? [197, 171] : [0],
        );
        await _check(t, [197, 171], text);
        await _check(t, [1, 1], pair);
        await _check(t, [197, 258, 171], text);
        await _check(t, [
          0,
          258,
          260,
        ], decoder == null ? '<unk> <q>' : '<unk><q>');
        final defaults = HuggingFaceTokenizerLoader.fromMap(
          _spec(decoder, fallback: flag),
        );
        expect(defaults.decode([197, 171]), 'é');
        expect(defaults.decode([1, 1]), 'aa');
      });
    }
  }

  test('byte runs span skipped specials and preserve literal BOM', () async {
    final t = _load(_bytes);
    await _check(t, [197, 258, 171], '�<s>�', skip: false);
    await _check(t, [197, 261], 'é');
    await _check(t, [241, 189, 193], '\uFEFF');
    await _check(t, [1, 242, 161, 173], 'a���');
    await _check(t, [99, 99, 99, 99, 99, 242, 161, 173, 162], 'aaaaa🫠');
    await _check(t, [99, 99, 99, 99, 99, 257, 1], '������a');
    await _check(t, [1, 9999, 1], 'aa');
  });

  test('decoder steps run in order and respect token boundaries', () async {
    await _check(_load(_sequence), [259, 259, 197, 171], 'a aé');
    await _check(
      _load({
        'type': 'Sequence',
        'decoders': [_fuse, _bytes],
      }),
      [197, 171],
      '<0xC3><0xA9>',
    );
    await _check(
      _load({
        'type': 'Metaspace',
        'replacement': '▁',
        'add_prefix_space': true,
      }),
      [258, 259, 259],
      'a a',
    );
  });

  test('reject unknown decoders and incomplete opt-in snapshots', () {
    expect(() => _load({'type': 'Unknown'}), throwsFormatException);
    final data = jsonDecode(_load(null).toJson()) as Map<String, dynamic>;
    expect(data.containsKey('hf_bpe_decoder'), isTrue);
    data.remove('hf_bpe_decoder');
    expect(
      () => TokenizerJsonLoader.fromJsonString(jsonEncode(data)),
      throwsFormatException,
    );
  });
}
