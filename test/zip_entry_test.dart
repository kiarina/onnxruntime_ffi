// The build hook's download path: one entry out of a zip archive over HTTP,
// with range requests and without.
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:test/test.dart';

import '../hook_src/zip_entry.dart';

void main() {
  final archive = File('test/fixtures/archive.zip').readAsBytesSync();
  late Directory temp;
  late HttpClient client;

  setUp(() async {
    temp = await Directory.systemTemp.createTemp('onnxruntime_ffi_zip');
    client = HttpClient();
  });
  tearDown(() async {
    client.close(force: true);
    await temp.delete(recursive: true);
  });

  /// Serves the archive; honours `Range: bytes=a-b` when [ranges] is true.
  Future<(Uri, List<String>)> serve({required bool ranges}) async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(() => server.close(force: true));
    final seen = <String>[];
    server.listen((request) async {
      final range = request.headers.value(HttpHeaders.rangeHeader);
      seen.add(range ?? 'all');
      final match = range == null ? null : RegExp(r'bytes=(\d+)-(\d+)').firstMatch(range);
      if (ranges && match != null) {
        final start = int.parse(match[1]!);
        final end = int.parse(match[2]!);
        request.response
          ..statusCode = HttpStatus.partialContent
          ..headers.set(HttpHeaders.contentRangeHeader, 'bytes $start-$end/${archive.length}')
          ..add(archive.sublist(start, end + 1));
      } else {
        request.response.add(archive);
      }
      await request.response.close();
    });
    return (Uri.parse('http://127.0.0.1:${server.port}/archive.zip'), seen);
  }

  for (final ranges in [true, false]) {
    group(ranges ? 'with range requests' : 'without range requests', () {
      for (final (entry, content) in [
        ('dir/stored.txt', 'stored entry\n' * 10),
        ('dir/deflated.txt', 'deflated entry\n' * 1000),
      ]) {
        test(entry, () async {
          final (url, seen) = await serve(ranges: ranges);
          final out = File('${temp.path}/out.txt');
          final digest = await extractZipEntry(
            client: client,
            url: url,
            entry: entry,
            destination: out,
            scratch: Directory('${temp.path}/scratch'),
          );
          expect(out.readAsStringSync(), content);
          expect(digest, sha256.convert(utf8.encode(content)).toString());
          if (ranges) {
            expect(seen, everyElement(startsWith('bytes=')));
          } else {
            expect(File('${temp.path}/scratch/archive.zip').existsSync(), isTrue);
          }
        });
      }

      test('a missing entry', () async {
        final (url, _) = await serve(ranges: ranges);
        expect(
          extractZipEntry(
            client: client,
            url: url,
            entry: 'nope',
            destination: File('${temp.path}/x'),
            scratch: Directory('${temp.path}/scratch'),
          ),
          throwsA(isA<FetchException>()),
        );
      });
    });
  }
}
