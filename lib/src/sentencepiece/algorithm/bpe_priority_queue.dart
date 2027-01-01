/// Simple heap-based priority queue for BPE merge operations.
class BpePriorityQueue<E extends Comparable<E>> {
  final List<E> _heap = [];

  bool get isEmpty => _heap.isEmpty;
  bool get isNotEmpty => _heap.isNotEmpty;
  int get length => _heap.length;

  void add(E element) {
    _heap.add(element);
    _siftUp(_heap.length - 1);
  }

  E removeFirst() {
    if (_heap.isEmpty) {
      throw StateError('Cannot remove from empty queue');
    }
    final result = _heap.first;
    if (_heap.length == 1) {
      _heap.removeLast();
    } else {
      _heap[0] = _heap.removeLast();
      _siftDown(0);
    }
    return result;
  }

  void _siftUp(int index) {
    var child = index;
    while (child > 0) {
      final parent = (child - 1) ~/ 2;
      if (_heap[child].compareTo(_heap[parent]) >= 0) break;
      _swap(child, parent);
      child = parent;
    }
  }

  void _siftDown(int index) {
    var parent = index;
    while (true) {
      final left = 2 * parent + 1;
      final right = 2 * parent + 2;
      var smallest = parent;

      if (left < _heap.length && _heap[left].compareTo(_heap[smallest]) < 0) {
        smallest = left;
      }
      if (right < _heap.length && _heap[right].compareTo(_heap[smallest]) < 0) {
        smallest = right;
      }

      if (smallest == parent) break;
      _swap(parent, smallest);
      parent = smallest;
    }
  }

  void _swap(int i, int j) {
    final temp = _heap[i];
    _heap[i] = _heap[j];
    _heap[j] = temp;
  }
}
