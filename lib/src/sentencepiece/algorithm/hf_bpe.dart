import 'dart:convert';

import '../vocabulary/sp_vocabulary.dart';
import 'bpe_priority_queue.dart';

class _Symbol {
  int id;
  int width;
  final int position;
  _Symbol? prev;
  _Symbol? next;
  bool removed = false;
  _Symbol(this.id, this.width, this.position);
}

class _Candidate implements Comparable<_Candidate> {
  final _Symbol left;
  final _Symbol right;
  final int rank;
  final int result;
  _Candidate(this.left, this.right, this.rank, this.result);

  @override
  int compareTo(_Candidate other) {
    final order = rank.compareTo(other.rank);
    return order != 0 ? order : left.position.compareTo(other.left.position);
  }
}

/// Both entry points use HF's ranked neighbor queue and byte-length accounting.
List<int> tokenizeHfBpe(
  SpVocabulary vocab,
  String text,
  void Function(int, int, int)? emit,
) {
  final rules = vocab.hfBpe!;
  if (text.isEmpty) return [];
  if (rules.ignoreMerges) {
    final id = vocab.modelPieceId(text);
    if (id != null) {
      emit?.call(id, 0, text.runes.length);
      return [id];
    }
  }
  final queue = BpePriorityQueue<_Candidate>();
  void enqueue(_Symbol? left) {
    final right = left?.next;
    if (left == null || right == null) return;
    final rule = rules.lookup(left.id, right.id);
    if (rule != null) queue.add(_Candidate(left, right, rule.$1, rule.$2));
  }

  _Symbol? head;
  _Symbol? tail;
  var position = 0;
  void add(int id, int width) {
    final node = _Symbol(id, width, position++)..prev = tail;
    head ??= node;
    tail?.next = node;
    enqueue(tail);
    tail = node;
  }

  var pending = 0;
  void flushUnknown() {
    if (pending > 0) add(vocab.unkId, pending);
    pending = 0;
  }

  final byteRunes = <int>[];
  var index = 0;
  for (final rune in text.runes) {
    final char = String.fromCharCode(rune);
    final width = rune < 128
        ? 1
        : rune < 2048
        ? 2
        : rune < 65536
        ? 3
        : 4;
    if (emit != null) {
      for (var i = 0; i < width; i++) {
        byteRunes.add(index);
      }
      index++;
    }
    final id = vocab.modelPieceId(char);
    if (id != null) {
      flushUnknown();
      add(id, width);
      continue;
    }
    if (vocab.hasByteFallback) {
      final bytes = utf8.encode(char).map(vocab.valueToByteToken).toList();
      // HF 0.23.3 leaves any pending UNK buffered on successful fallback.
      if (!bytes.contains(null)) {
        for (final byte in bytes) {
          add(byte!, 1);
        }
        continue;
      }
    }
    if (rules.hasUnknown) {
      if (!vocab.fuseBpeUnknowns) flushUnknown();
      pending += width;
    }
  }
  flushUnknown();
  while (queue.isNotEmpty) {
    final candidate = queue.removeFirst();
    final left = candidate.left;
    final right = candidate.right;
    if (left.removed ||
        right.removed ||
        left.next != right ||
        rules.lookup(left.id, right.id)?.$1 != candidate.rank) {
      continue;
    }
    left.id = candidate.result;
    left.width += right.width;
    right.removed = true;
    left.next = right.next;
    left.next?.prev = left;
    enqueue(left.prev);
    enqueue(left);
  }
  final result = <int>[];
  var cursor = 0;
  for (var node = head; node != null; node = node.next) {
    result.add(node.id);
    if (emit != null) {
      final end = cursor + node.width;
      emit(node.id, byteRunes[cursor], byteRunes[end - 1] + 1);
      cursor = end;
    }
  }
  return result;
}
