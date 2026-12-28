import 'dart:convert';
import 'dart:io';

import 'fixtures/store.dart';
import 'fixtures/report.dart';

Future<void> main(List<String> args) async {
  if (args.length != 2 ||
      !['fetch', 'run', 'matrix'].contains(args.first) ||
      (args.last != 'all' && !fixtures.ids.contains(args.last))) {
    stderr.writeln(
      'Usage: dart run tool/fixtures.dart fetch|run|matrix all|${fixtures.ids.join('|')}',
    );
    exitCode = 64;
    return;
  }
  final (:models, :errors) = fixtures.select(args.last);
  if (errors.isNotEmpty) {
    exitCode = 1;
    final message = errors.map((error) => '    manifest — $error').join('\n');
    stderr.writeln(message);
    final summary = Platform.environment['GITHUB_STEP_SUMMARY'];
    if (summary != null) {
      File(summary).writeAsStringSync(
        '### Fixture configuration failed\n\n$message\n\n',
        mode: FileMode.append,
      );
    }
    if (models.isEmpty) return;
  }
  if (args.first == 'matrix') {
    print(
      jsonEncode({
        'include': [
          for (final model in models)
            {
              'id': model.id,
              'key': model.files.map((file) => file.digest).join('-'),
              'parity': model.parity,
            },
        ],
      }),
    );
    return;
  }
  for (final model in models) {
    final report = Report(model);
    final paths = <String, String>{};
    try {
      for (final file in model.files) {
        paths[file.env] = (await file.obtain()).absolute.path;
      }
    } catch (e) {
      report.problem(
        e is FormatException
            ? 'integrity'
            : e is FileSystemException
            ? 'file'
            : 'download',
        '$e',
      );
    }
    if (args.first == 'fetch' && report.errors.isEmpty) {
      print('${model.id}: verified ${paths.values.join(', ')}');
      continue;
    }
    if (report.errors.isEmpty) {
      try {
        final result = await Process.run(
          Platform.resolvedExecutable,
          [
            'test',
            '-j',
            '1',
            '-r',
            'json',
            '-N',
            '[${model.id}]',
            for (final suite in model.suites) 'test/${suite}_test.dart',
          ],
          environment: {
            ...paths,
            'RUN_HF_NETWORK_TESTS': '1',
            'FIXTURE_ID': model.id,
          },
          stdoutEncoding: utf8,
        );
        report.dartResults(result);
      } catch (e) {
        report.problem('runner', '$e');
      }
      if (model.parity) {
        try {
          final file = model.files.first;
          final path = paths[file.env]!;
          file.read(File(path));
          final result = await Process.run('python', [
            'scripts/python_parity.py',
            '--strict',
            '--json',
            path,
          ], stdoutEncoding: utf8);
          report.pythonResults(result);
        } catch (e) {
          report.problem('python', '$e');
        }
      }
    }
    report.finish();
    if (report.errors.isNotEmpty) exitCode = 1;
  }
}
