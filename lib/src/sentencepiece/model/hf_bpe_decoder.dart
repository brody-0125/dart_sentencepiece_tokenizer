import '../literal_utf8.dart';

/// Ordered HF decoder steps. A missing decoder joins tokens with spaces,
/// whereas an empty Sequence concatenates them.
class HfBpeDecoder {
  final List<Map<String, Object>>? _steps;

  HfBpeDecoder.parse(Object? data)
    : _steps = data == null ? null : List.unmodifiable(_parse(data));

  Map<String, Object>? toJson() =>
      _steps == null ? null : {'type': 'Sequence', 'decoders': _steps};

  static Iterable<Map<String, Object>> _parse(Object? data) sync* {
    switch (data) {
      case {'type': 'Sequence', 'decoders': final List children}:
        for (final child in children) {
          yield* _parse(child);
        }
      case {'type': 'Fuse'}:
        yield const {'type': 'Fuse'};
      case {'type': 'ByteFallback'}:
        yield const {'type': 'ByteFallback'};
      case {
            'type': 'Replace',
            'pattern': {'String': final String from},
            'content': final String to,
          }
          when from.isNotEmpty:
        yield Map.unmodifiable({
          'type': 'Replace',
          'pattern': Map<String, String>.unmodifiable({'String': from}),
          'content': to,
        });
      case {
            'type': 'Strip',
            'content': final String char,
            'start': final int start,
            'stop': final int stop,
          }
          when char.runes.length == 1 && start >= 0 && stop >= 0:
        yield Map.unmodifiable({
          'type': 'Strip',
          'content': char,
          'start': start,
          'stop': stop,
        });
      case {'type': 'Metaspace', 'replacement': final String replacement}
          when replacement.runes.length == 1:
        final prefix =
            data['prepend_scheme'] ??
            (data['add_prefix_space'] == false ? 'never' : 'always');
        if (!const ['always', 'first', 'never'].contains(prefix)) {
          throw const FormatException('Invalid Metaspace prepend_scheme');
        }
        yield Map.unmodifiable({
          'type': 'Metaspace',
          'replacement': replacement,
          'prepend_scheme': prefix,
        });
      default:
        throw const FormatException('Unsupported or invalid HF BPE decoder');
    }
  }

  String decode(List<String> tokens, {required bool streaming}) {
    if (_steps == null) return tokens.join(' ');
    var fused = false;
    for (final step in _steps) {
      // A later operation may match across the growing fused token.
      if (streaming &&
          fused &&
          step['type'] != 'Strip' &&
          step['type'] != 'Fuse') {
        return '';
      }
      switch (step['type']) {
        case 'Fuse':
          tokens = [tokens.join()];
          fused = true;
        case 'ByteFallback':
          tokens = _decodeBytes(tokens, streaming);
        case 'Replace':
          final from = (step['pattern'] as Map)['String'] as String;
          final to = step['content'] as String;
          tokens = [for (final token in tokens) token.replaceAll(from, to)];
        case 'Strip':
          final char = step['content'] as String;
          final start = step['start'] as int;
          final stop = step['stop'] as int;
          tokens = [
            for (final token in tokens) _strip(token, char, start, stop),
          ];
        case 'Metaspace':
          final marker = step['replacement'] as String;
          tokens = [
            for (final (i, token) in tokens.indexed)
              token.replaceAll(
                marker,
                i == 0 && step['prepend_scheme'] != 'never' ? '' : ' ',
              ),
          ];
      }
    }
    return tokens.join();
  }

  static String _strip(String text, String char, int start, int stop) {
    var left = 0;
    var right = text.length;
    while (start-- > 0 && text.startsWith(char, left)) {
      left += char.length;
    }
    while (stop-- > 0 &&
        right - left >= char.length &&
        text.startsWith(char, right - char.length)) {
      right -= char.length;
    }
    return text.substring(left, right);
  }

  static final _label = RegExp(r'^<0x([0-9a-fA-F+][0-9a-fA-F])>$');

  static List<String> _decodeBytes(List<String> tokens, bool streaming) {
    final result = <String>[];
    final bytes = <int>[];
    void flush() {
      if (bytes.isEmpty) return;
      try {
        result.add(decodeLiteralUtf8(bytes, allowMalformed: false));
      } on FormatException {
        // A single invalid byte invalidates the entire contiguous run.
        result.addAll(List.filled(bytes.length, '\uFFFD'));
      }
      bytes.clear();
    }

    for (final token in tokens) {
      final match = token.length == 6 ? _label.firstMatch(token) : null;
      if (match != null) {
        bytes.add(int.parse(match[1]!, radix: 16));
      } else {
        flush();
        result.add(token);
      }
    }
    // Even a valid UTF-8 prefix can be invalidated by the next byte.
    if (!streaming) flush();
    return result;
  }
}
