import 'dart:convert';
import 'dart:io';

import 'store.dart';

class Report {
  Report(this.model)
    : pending = {
        ...model.checks,
        if (model.parity)
          for (final key in const [
            'empty',
            'ascii',
            'whitespace',
            'line-break',
            'Korean',
            'CJK',
            'combining',
            'emoji',
            'uncommon-pair',
          ])
            'python/$key',
      };
  final Set<String> pending;
  final Fixture model;
  final Set<String> errors = {};
  final List<String> details = [];
  int passed = 0;
  int failed = 0;
  int skipped = 0;

  void problem(String category, String detail) {
    errors.add(category);
    details.add('$category — $detail');
  }

  void dartResults(ProcessResult result) {
    final prefix = '[${model.id}] ';
    final names = <int, String>{};
    var done = false;
    for (final line in const LineSplitter().convert(result.stdout)) {
      final event = jsonDecode(line);
      final id = event['testID'];
      switch (event['type']) {
        case 'testStart':
          final test = event['test'];
          names[test['id']] = test['name'];
        case 'error':
          final message = event['error'] as String;
          problem(
            message.contains('integrity:')
                ? 'integrity'
                : event['isFailure'] == true
                ? 'mismatch'
                : 'runner',
            '${names[id]}\n$message',
          );
        case 'testDone':
          if (event['hidden'] == true) continue;
          final name = names[id];
          final key = name != null && name.startsWith(prefix)
              ? name.substring(prefix.length).split(' ').first
              : null;
          if (!model.checks.contains(key) || !pending.remove(key)) {
            problem('runner', 'Unexpected or duplicate test: $name');
            continue;
          }
          if (event['skipped'] == true) {
            skipped++;
            problem('skipped', '${names[id]}');
          } else if (event['result'] == 'success') {
            passed++;
          } else {
            failed++;
          }
        case 'done':
          done = event['success'] == true;
      }
    }
    if ((!done || result.exitCode != 0 || failed > 0) && errors.isEmpty) {
      problem('runner', 'Incomplete or failed Dart run. ${result.stderr}');
    }
  }

  void pythonResults(ProcessResult result) {
    if (result.stdout.toString().trim().isEmpty) {
      problem('python', '${result.stderr}');
      return;
    }
    final cases = jsonDecode(result.stdout) as Map;
    for (final entry in cases.entries) {
      if (!pending.remove('python/${entry.key}')) {
        problem('python', 'Unexpected case: ${entry.key}');
        continue;
      }
      if (entry.value == null) {
        passed++;
      } else {
        failed++;
        problem('mismatch', 'python/${entry.key} ${jsonEncode(entry.value)}');
      }
    }
    if (result.exitCode != 0 && !cases.values.any((v) => v != null)) {
      problem('python', '${result.stderr}');
    }
  }

  String summary() {
    if (pending.isNotEmpty) {
      problem('missing', 'Required checks did not run: ${pending.join(', ')}');
    }
    final heading =
        '### ${model.id} @ ${model.revision}\n\n'
        'Passed $passed · Failed $failed · Skipped $skipped · '
        'Missing ${pending.length} · ${errors.isEmpty ? 'OK' : errors.join(', ')}\n';
    final body = details.join('\n\n');
    final excerpt = body.length > 60000
        ? '${body.substring(0, 60000)}… See job log'
        : body;
    final output = StringBuffer(heading)..writeln();
    if (excerpt.isNotEmpty) {
      for (final line in const LineSplitter().convert(excerpt)) {
        output.writeln('    $line');
      }
      output.writeln();
    }
    return output.toString();
  }

  void finish() {
    final output = summary();
    print(output);
    final path = Platform.environment['GITHUB_STEP_SUMMARY'];
    if (path != null) {
      File(path).writeAsStringSync(output, mode: FileMode.append);
    }
    if (details.join('\n\n').length > 60000) {
      for (final detail in details) {
        stderr.writeln(detail);
      }
    }
  }
}
