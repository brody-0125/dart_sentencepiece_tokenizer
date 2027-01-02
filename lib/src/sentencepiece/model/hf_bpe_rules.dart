import 'dart:typed_data';

import 'hf_bpe_decoder.dart';

/// A missing table selects legacy BPE. An empty table forbids all pair merges.
class HfBpeRules {
  final bool ignoreMerges;
  final bool hasUnknown;
  final HfBpeDecoder decoder;
  final Map<(int, int), (int, int)> _pairs = {};

  HfBpeRules._(this.ignoreMerges, this.hasUnknown, Object? decoder)
    : decoder = HfBpeDecoder.parse(decoder);

  (int, int)? lookup(int left, int right) => _pairs[(left, right)];

  factory HfBpeRules.parse(
    Map<String, dynamic> model,
    Map<String, dynamic> vocab,
    Object? decoder,
  ) {
    final ids = Uint8List(vocab.length);
    for (final id in vocab.values) {
      if (id is! int || id < 0 || id >= ids.length || ids[id] != 0) {
        throw const FormatException(
          'HF BPE requires unique contiguous vocabulary IDs',
        );
      }
      ids[id] = 1;
    }
    for (final key in ['continuing_subword_prefix', 'end_of_word_suffix']) {
      if ((model[key] ?? '') != '') {
        throw FormatException('Unsupported BPE $key');
      }
    }
    if ((model['dropout'] ?? 0) != 0) {
      throw const FormatException('Unsupported BPE dropout');
    }
    final ignore = model['ignore_merges'] ?? false;
    final unk = model['unk_token'];
    final merges = model['merges'];
    if (ignore is! bool ||
        merges is! List ||
        vocab.isEmpty ||
        (unk != null && !vocab.containsKey(unk))) {
      throw const FormatException('Invalid HF BPE model or missing merges');
    }
    final rules = HfBpeRules._(ignore, unk != null, decoder);
    var rank = 0;
    for (final raw in merges) {
      if (raw is String && raw.startsWith('#version')) continue;
      final pair = raw is String ? raw.split(' ') : raw;
      if (pair is! List ||
          pair.length != 2 ||
          pair[0] is! String ||
          pair[1] is! String) {
        throw FormatException('Invalid BPE merge at rank $rank');
      }
      final left = vocab[pair[0]];
      final right = vocab[pair[1]];
      final result = vocab['${pair[0]}${pair[1]}'];
      if (left is! int || right is! int || result is! int) {
        throw FormatException('Unknown BPE merge token at rank $rank');
      }
      final key = (left, right);
      // Maintain last-occurrence order for serialization.
      rules._pairs.remove(key);
      rules._pairs[key] = (rank++, result);
    }
    return rules;
  }

  /// Flat triples in rank order keep snapshots and worker messages compact.
  Uint32List pack() {
    final values = Uint32List(_pairs.length * 3);
    var i = 0;
    _pairs.forEach((key, rule) {
      values[i++] = key.$1;
      values[i++] = key.$2;
      values[i++] = rule.$2;
    });
    return values;
  }

  factory HfBpeRules.restore(
    Object? data,
    Object? ignore,
    Object? unknown,
    Object? decoder,
    List<String> pieces,
  ) {
    if (data is! List ||
        data.length % 3 != 0 ||
        ignore is! bool ||
        unknown is! bool) {
      throw const FormatException('Invalid HF BPE snapshot table');
    }
    final rules = HfBpeRules._(ignore, unknown, decoder);
    int read(int index) {
      final id = data[index];
      if (id is! int || id < 0 || id >= pieces.length) {
        throw const FormatException('Invalid HF BPE merge ID');
      }
      return id;
    }

    for (var i = 0; i < data.length; i += 3) {
      final a = read(i);
      final b = read(i + 1);
      final out = read(i + 2);
      if (pieces[a] + pieces[b] != pieces[out] ||
          rules._pairs.containsKey((a, b))) {
        throw const FormatException('Invalid HF BPE snapshot merge');
      }
      rules._pairs[(a, b)] = (i ~/ 3, out);
    }
    return rules;
  }
}
