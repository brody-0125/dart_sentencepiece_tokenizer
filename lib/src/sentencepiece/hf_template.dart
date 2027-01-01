import 'dart:convert';

import '../encoding.dart';

typedef _Step = ({int typeId, int? sequence, int? id, String? token});

/// Compiled TemplateProcessing instructions from an HF tokenizer.
/// A template can insert several named tokens, in any position.
class HfTemplate {
  final List<_Step> _single;
  final List<_Step> _pair;
  final String _json;

  // Without a post-processor HF treats the entire padded single input as
  // sequence zero. Explicit templates track only the inserted sequence.
  final bool implicitSingle;

  HfTemplate._(this._single, this._pair, this._json, this.implicitSingle);

  static HfTemplate? parse(Object? source) {
    if (source is! Map || source['type'] != 'TemplateProcessing') return null;
    final specials = source['special_tokens'];
    List<_Step> read(String name) {
      final entries = source[name];
      if (entries == null) {
        return [
          (typeId: 0, sequence: 0, id: null, token: null),
          if (name == 'pair') (typeId: 1, sequence: 1, id: null, token: null),
        ];
      }
      if (entries is! List) throw FormatException('Invalid $name template');
      final steps = <_Step>[];
      for (final entry in entries) {
        if (entry is! Map || entry.length != 1) {
          throw FormatException('Invalid $name template entry');
        }
        final value = entry.values.single;
        if (value is! Map) {
          throw FormatException('Invalid template step in $name');
        }
        final typeId = value['type_id'] ?? 0;
        if (typeId is! int || typeId < 0 || typeId > 255) {
          throw const FormatException('Invalid template type_id');
        }
        final key = value['id'];
        if (entry.containsKey('Sequence')) {
          if (key != 'A' && !(name == 'pair' && key == 'B')) {
            throw FormatException('Invalid sequence $key');
          }
          steps.add((
            typeId: typeId,
            sequence: key == 'A' ? 0 : 1,
            id: null,
            token: null,
          ));
          continue;
        }
        if (!entry.containsKey('SpecialToken') ||
            specials is! Map ||
            specials[key] is! Map) {
          throw FormatException('Unknown template token $key');
        }
        final spec = specials[key] as Map;
        final ids = spec['ids'];
        final tokens = spec['tokens'];
        if (ids is! List ||
            tokens is! List ||
            ids.isEmpty ||
            ids.length != tokens.length) {
          throw FormatException('Invalid template token $key');
        }
        for (final (i, id) in ids.indexed) {
          final token = tokens[i];
          if (id is! int || id < 0 || id > 0x7fffffff || token is! String) {
            throw FormatException('Invalid template token $key');
          }
          steps.add((typeId: typeId, sequence: null, id: id, token: token));
        }
      }
      return steps;
    }

    return HfTemplate._(
      read('single'),
      read('pair'),
      jsonEncode(source),
      source['single'] == null,
    );
  }

  Map<String, dynamic> toJson() => jsonDecode(_json) as Map<String, dynamic>;

  int count(bool pair) =>
      (pair ? _pair : _single).where((s) => s.sequence == null).length;

  Encoding apply(Encoding a, {Encoding? b, required bool addSpecialTokens}) {
    final builder = EncodingBuilder();
    final steps = b == null ? _single : _pair;
    // The reference stores only the final range for each sequence ID.
    final lastA = steps.lastIndexWhere((step) => step.sequence == 0);
    final lastB = b == null
        ? -1
        : steps.lastIndexWhere((step) => step.sequence == 1);
    for (final (index, step) in steps.indexed) {
      final sequence = step.sequence;
      if (sequence == null) {
        if (addSpecialTokens) {
          builder.addSpecialToken(
            token: step.token!,
            id: step.id!,
            typeId: step.typeId,
          );
        }
        continue;
      }
      final e = sequence == 0 ? a : b!;
      for (var i = 0; i < e.length; i++) {
        builder.addTemplateToken(
          token: e.tokens[i],
          id: e.ids[i],
          typeId: step.typeId,
          offset: e.offsets[i],
          wordId: e.wordIds[i],
          sequenceId: sequence,
          includeSequence: index == (sequence == 0 ? lastA : lastB),
        );
      }
    }
    return builder.build();
  }
}
