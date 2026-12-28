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

  Map<String, dynamic> entries() =>
      jsonDecode(File('test/fixtures/manifest.json').readAsStringSync());

  test('invalid pin is isolated from single selection and valid siblings', () {
    final data = entries();
    data['hf-t5']['files'][0]['sha256'] = 'bad';
    final manifest = FixtureManifest(data);
    final single = manifest.select('native-xlm-r');
    expect(single.errors, isEmpty);
    expect(single.models.single.id, 'native-xlm-r');
    expect(manifest['native-xlm-r'].id, 'native-xlm-r');
    final full = manifest.select('all');
    expect(full.errors.single, contains('Invalid fixture hf-t5'));
    expect(
      full.models.map((m) => m.id),
      unorderedEquals(data.keys.where((id) => id != 'hf-t5')),
    );
    expect(manifest.select('hf-t5').models, isEmpty);
  });

  test(
    'full selection detects missing required fixtures and malformed rows',
    () {
      final data = entries()..remove('hf-t5');
      data['hf-e5'] = null;
      data['hf-minilm']['files'] = [null];
      final manifest = FixtureManifest(data);
      final plan = manifest.select('all');
      expect(
        plan.errors,
        unorderedEquals([
          contains('Missing required fixture: hf-t5'),
          contains('Invalid fixture hf-e5'),
          contains('Invalid fixture hf-minilm'),
        ]),
      );
      expect(plan.models.map((m) => m.id), contains('native-embeddinggemma'));
      expect(
        manifest.select('hf-t5').errors.single,
        contains('Missing required fixture'),
      );
      expect(manifest.select('native-xlm-r').errors, isEmpty);
    },
  );

  test('manifest pins each model and all external dependencies', () {
    final plan = fixtures.select('all');
    expect(plan.errors, isEmpty);
    expect(plan.models.map((m) => m.id), containsAll(requiredFixtureIds));
    expect(fixtures['hf-minilm'].checks, contains('file'));
    expect(fixtures['hf-minilm'].suites, contains('tokenizer_json_acceptance'));
    for (final id in ['native-t5', 'native-embeddinggemma']) {
      expect(fixtures[id].parity, isTrue, reason: id);
      expect(fixtures[id].checks, contains('routes'), reason: id);
    }
    expect(fixtures['native-embeddinggemma'].checks, contains('vocabulary'));
    expect(fixtures['native-embeddinggemma'].files, hasLength(2));
    for (final model in plan.models) {
      for (final suite in model.suites) {
        expect(File('test/${suite}_test.dart').existsSync(), isTrue);
      }
      for (final file in model.files) {
        expect(file.url.pathSegments, contains(model.revision));
      }
    }
  });

  test('skipped, missing and mismatched required checks fail separately', () {
    final report = Report(fixtures['hf-xlm-r']);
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

  test('a successful but empty Dart run fails every required MiniLM check', () {
    final report = Report(fixtures['hf-minilm']);
    report.dartResults(
      ProcessResult(0, 0, '{"type":"done","success":true}', ''),
    );
    expect(report.summary(), contains('Missing 5'));
    expect(report.errors, contains('missing'));
  });

  test('a missing Python report cannot pass as an empty suite', () {
    final report = Report(fixtures['native-t5']);
    report.pythonResults(ProcessResult(0, 0, '{}', ''));
    expect(report.summary(), contains('python/empty'));
    expect(report.errors, contains('missing'));
  });

  test('replacement checks cannot hide missing IDs at the same total', () {
    final report = Report(fixtures['native-embeddinggemma']);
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
    final fixture = fixtures['hf-llama'];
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
    final report = Report(fixtures['native-t5']);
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
