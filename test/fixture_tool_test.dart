import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:test/test.dart';

import '../tool/fixtures/report.dart';
import '../tool/fixtures/store.dart';

void main() {
  final bytes = Uint8List.fromList([1, 2, 3]);
  final other = Uint8List.fromList([4, 5]);
  Artifact artifact(Uint8List data) => Artifact(
    Uri.https('example.invalid', 'model'),
    sha256.convert(data).toString(),
    'FIXTURE_TEST_UNUSED',
  );

  group('fixture cache', () {
    late Directory cache;
    late int calls;
    setUp(() {
      cache = Directory.systemTemp.createTempSync('fixture-');
      calls = 0;
    });
    tearDown(() => cache.deleteSync(recursive: true));

    Future<Uint8List> download() async {
      calls++;
      return bytes;
    }

    test('cold, warm, corrupt and changed digest', () async {
      final model = artifact(bytes);
      Future<File> fetch() =>
          model.obtain(cache: cache.path, download: download);
      final file = await fetch();
      expect(file.readAsBytesSync(), bytes);
      await fetch();
      expect(calls, 1);
      file.writeAsBytesSync(other);
      await fetch();
      expect(file.readAsBytesSync(), bytes);
      expect(calls, 2);
      final updated = await artifact(
        other,
      ).obtain(cache: cache.path, download: () async => other);
      expect(updated.path, isNot(file.path));
      expect(updated.readAsBytesSync(), other);
    });

    test(
      'failed recovery discards corrupt bytes after three attempts',
      () async {
        final model = artifact(other);
        File('${cache.path}/${model.digest}').writeAsBytesSync(bytes);
        await expectLater(
          model.obtain(cache: cache.path, download: download),
          throwsFormatException,
        );
        expect(calls, 3);
        expect(cache.listSync(), isEmpty);
      },
    );

    test(
      'timeout retries are bounded and never publish partial data',
      () async {
        await expectLater(
          artifact(bytes).obtain(
            cache: cache.path,
            timeout: const Duration(milliseconds: 5),
            download: () {
              calls++;
              return Completer<Uint8List>().future;
            },
          ),
          throwsA(isA<TimeoutException>()),
        );
        expect(calls, 3);
        expect(cache.listSync(), isEmpty);
      },
    );
  });

  test('manifest pins each model and all external dependencies', () {
    expect(
      fixtures.keys,
      containsAll([
        'hf-xlm-r',
        'hf-e5',
        'hf-minilm',
        'hf-t5',
        'hf-siglip2',
        'hf-gemma',
        'hf-llama',
        'native-t5',
        'native-xlm-r',
        'native-embeddinggemma',
      ]),
    );
    for (final id in ['native-t5', 'native-embeddinggemma']) {
      expect(fixtures[id]!.parity, isTrue, reason: id);
      expect(fixtures[id]!.checks, contains('routes'), reason: id);
    }
    expect(fixtures['native-embeddinggemma']!.checks, contains('vocabulary'));
    expect(fixtures['native-embeddinggemma']!.files, hasLength(2));
    for (final model in fixtures.values) {
      for (final suite in model.suites) {
        expect(File('test/${suite}_test.dart').existsSync(), isTrue);
      }
      for (final file in model.files) {
        expect(file.url.pathSegments, contains(model.revision));
      }
    }
  });

  test('skipped, missing and mismatched required checks fail separately', () {
    final report = Report(fixtures['hf-xlm-r']!);
    final events = [
      for (var i = 0; i < 2; i++) ...[
        {
          'type': 'testStart',
          'test': {'id': i, 'name': '[hf-xlm-r] single/$i'},
        },
        if (i == 1)
          {
            'type': 'error',
            'testID': i,
            'isFailure': true,
            'error': 'Expected: [1] Actual: [2]',
          },
        {
          'type': 'testDone',
          'testID': i,
          'skipped': i == 0,
          'result': i == 0 ? 'success' : 'failure',
        },
      ],
      {'type': 'done', 'success': false},
    ];
    report.dartResults(
      ProcessResult(0, 1, events.map(jsonEncode).join('\n'), ''),
    );
    expect(report.summary(), contains('Missing 7'));
    expect(report.errors, unorderedEquals(['skipped', 'missing', 'mismatch']));
    expect(
      report.details.join(),
      contains('single/1\nExpected: [1] Actual: [2]'),
    );
    expect((report.skipped, report.failed, report.passed), (1, 1, 0));
  });

  test('a missing Python report cannot pass as an empty suite', () {
    final report = Report(fixtures['native-t5']!);
    report.pythonResults(ProcessResult(0, 0, '{}', ''));
    expect(report.summary(), contains('python/empty'));
    expect(report.errors, contains('missing'));
  });

  test('replacement checks cannot hide missing IDs at the same total', () {
    final report = Report(fixtures['native-embeddinggemma']!);
    final events = [
      for (var i = 0; i < 503; i++) ...[
        {
          'type': 'testStart',
          'test': {'id': i, 'name': '[native-embeddinggemma] corpus/$i'},
        },
        {
          'type': 'testDone',
          'testID': i,
          'result': 'success',
          'skipped': false,
        },
      ],
      {'type': 'done', 'success': true},
    ];
    report.dartResults(
      ProcessResult(0, 0, events.map(jsonEncode).join('\n'), ''),
    );
    report.pythonResults(
      ProcessResult(
        0,
        0,
        jsonEncode({for (var i = 0; i < 9; i++) 'dummy$i': null}),
        '',
      ),
    );
    final output = report.summary();
    expect(report.passed, 501);
    expect(output, contains('Missing 11'));
    expect(output, contains('vocabulary, routes'));
    expect(output, contains('python/emoji'));
    expect(report.errors, unorderedEquals(['runner', 'python', 'missing']));
  });

  test('a truncated stream fails even after the last required case', () {
    final fixture = fixtures['hf-llama']!;
    final report = Report(fixture);
    final events = [
      for (final (index, key) in fixture.checks.indexed) ...[
        {
          'type': 'testStart',
          'test': {'id': index, 'name': '[hf-llama] $key'},
        },
        {
          'type': 'testDone',
          'testID': index,
          'result': 'success',
          'skipped': false,
        },
      ],
    ];
    report.dartResults(
      ProcessResult(0, 0, events.map(jsonEncode).join('\n'), ''),
    );
    expect(report.pending, isEmpty);
    expect(report.errors, contains('runner'));
  });

  test('Python ID differences include the case and both sequences', () {
    final report = Report(fixtures['native-t5']!);
    report.pythonResults(
      ProcessResult(0, 1, '{"ascii":{"expected":[1,2],"actual":[2,1]}}', ''),
    );
    final summary = report.summary();
    expect(report.failed, 1);
    expect(summary, contains('python/ascii {"expected":[1,2],"actual":[2,1]}'));
    expect(report.errors, contains('mismatch'));
    expect(report.pending, isNot(contains('python/ascii')));
  });
}
