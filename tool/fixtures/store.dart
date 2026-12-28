import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';

bool selected(String id) =>
    Platform.environment['FIXTURE_ID'] == null ||
    Platform.environment['FIXTURE_ID'] == id;

final Map<String, Fixture> fixtures =
    (jsonDecode(File('test/fixtures/manifest.json').readAsStringSync()) as Map)
        .map((id, entry) => MapEntry(id as String, Fixture(id, entry)));

class Fixture {
  Fixture(this.id, Map<String, dynamic> entry)
    : revision = entry['revision'],
      suites = List<String>.from(entry['suites']),
      checks = {
        ...List<String>.from(entry['checks']),
        for (final group in Map<String, int>.from(
          entry['indexed'] ?? {},
        ).entries)
          for (var i = 0; i < group.value; i++) '${group.key}/$i',
      },
      parity = entry['parity'] ?? false,
      files = [
        for (final f in entry['files'])
          Artifact(
            Uri.parse('${entry['source']}/${entry['revision']}/${f['path']}'),
            f['sha256'],
            f['env'],
          ),
      ] {
    if (!RegExp(r'^[a-z0-9-]+$').hasMatch(id) ||
        !RegExp(r'^[a-f0-9]{40}$').hasMatch(revision) ||
        checks.isEmpty ||
        id == 'all' ||
        checks.any((key) => !RegExp(r'^[a-z0-9_/-]+$').hasMatch(key)) ||
        files.map((f) => f.env).toSet().length != files.length ||
        suites.isEmpty ||
        files.isEmpty ||
        files.any(
          (f) =>
              f.url.scheme != 'https' ||
              !RegExp(r'^[a-f0-9]{64}$').hasMatch(f.digest),
        )) {
      throw FormatException('Invalid fixture $id');
    }
  }

  final String id;
  final String revision;
  final List<String> suites;
  final Set<String> checks;
  final bool parity;
  final List<Artifact> files;
}

class Artifact {
  Artifact(this.url, this.digest, this.env);
  final Uri url;
  final String digest;
  final String env;

  Uint8List verify(Uint8List bytes) {
    final actual = sha256.convert(bytes).toString();
    if (actual != digest) {
      throw FormatException('integrity: $url expected $digest, actual $actual');
    }
    return bytes;
  }

  Uint8List read(File file) => verify(file.readAsBytesSync());

  Future<Uint8List> _download(HttpClient client) async {
    final response = await (await client.getUrl(url)).close();
    if (response.statusCode != 200) {
      throw HttpException('HTTP ${response.statusCode}', uri: url);
    }
    final bytes = BytesBuilder(copy: false);
    await response.forEach(bytes.add);
    return bytes.takeBytes();
  }

  Future<File> obtain({
    String cache = '.dart_tool/fixtures',
    Future<Uint8List> Function()? download,
    Duration timeout = const Duration(seconds: 90),
  }) async {
    final override = Platform.environment[env];
    if (override != null) {
      final file = File(override);
      read(file);
      return file;
    }

    final file = File('$cache/$digest');
    if (file.existsSync()) {
      try {
        read(file);
        return file;
      } on FormatException catch (error) {
        stderr.writeln('Discarding corrupt cache entry: $error');
        file.deleteSync();
      }
    }
    file.parent.createSync(recursive: true);
    for (var attempt = 1; ; attempt++) {
      final client = HttpClient();
      late Uint8List bytes;
      try {
        bytes = verify(
          await (download?.call() ?? _download(client)).timeout(timeout),
        );
      } catch (error) {
        if (attempt == 3) rethrow;
        stderr.writeln('$url attempt $attempt failed: $error');
        await Future<void>.delayed(Duration(milliseconds: 250 * attempt));
        continue;
      } finally {
        client.close(force: true);
      }
      final temp = file.parent.createTempSync('download-');
      try {
        File('${temp.path}/part')
          ..writeAsBytesSync(bytes)
          ..renameSync(file.path);
        return file;
      } finally {
        temp.deleteSync(recursive: true);
      }
    }
  }
}
