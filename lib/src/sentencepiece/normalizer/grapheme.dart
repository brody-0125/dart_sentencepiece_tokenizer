// Extended grapheme cluster boundaries, UAX #29 revision 47.
// Used only by the opt-in HF precompiled normalizer.
part 'grapheme_data.dart';

enum _Break {
  other,
  cr,
  lf,
  control,
  extend,
  zwj,
  regional,
  prepend,
  spacing,
  l,
  v,
  t,
  lv,
  lvt,
}

int _properties(int rune) {
  if (rune >= 0x20 && rune < 0x7f) return 0;
  if (rune >= 0xac00 && rune <= 0xd7a3) {
    return (rune - 0xac00) % 28 == 0 ? _Break.lv.index : _Break.lvt.index;
  }
  var lo = 0;
  var hi = _ranges.length;
  while (lo + 1 < hi) {
    final mid = (lo + hi) ~/ 2;
    if (_ranges[mid] >> 7 <= rune) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return _ranges[lo] & 127;
}

/// Exclusive rune boundaries, without the initial zero. No lookbehind scans.
Iterable<int> graphemeEnds(String input) sync* {
  var left = _Break.other;
  var regionals = 0;
  var pictograph = false;
  var afterEmojiJoiner = false;
  var consonant = false;
  var linked = false;
  var i = 0;
  for (final rune in input.runes) {
    final props = _properties(rune);
    final right = _Break.values[props & 15];
    final indic = (props >> 4) & 3;
    final emoji = (props & 64) != 0;
    final join = switch ((left, right)) {
      (_Break.cr, _Break.lf) => true, // GB3
      (_Break.cr || _Break.lf || _Break.control, _) ||
      (_, _Break.cr || _Break.lf || _Break.control) => false, // GB4-5
      (_Break.l, _Break.l || _Break.v || _Break.lv || _Break.lvt) ||
      (_Break.lv || _Break.v, _Break.v || _Break.t) ||
      (_Break.lvt || _Break.t, _Break.t) => true, // GB6-8
      (_, _Break.extend || _Break.zwj || _Break.spacing) ||
      (_Break.prepend, _) => true, // GB9-9b
      _ when linked && indic == 1 => true, // GB9c
      _ when afterEmojiJoiner && emoji => true, // GB11
      (_, _Break.regional) => regionals.isOdd, // GB12-13
      _ => false,
    };
    if (i > 0 && !join) yield i;
    regionals = right == _Break.regional ? regionals + 1 : 0;
    afterEmojiJoiner = pictograph && right == _Break.zwj;
    pictograph = emoji || (pictograph && right == _Break.extend);
    if (indic == 0 || indic == 1) {
      consonant = indic == 1;
      linked = false;
    } else if (indic == 3 && consonant) {
      linked = true;
    }
    left = right;
    i++;
  }
  if (i > 0) yield i;
}
