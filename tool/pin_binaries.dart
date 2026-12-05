// Downloads every file pinned in hook_src/binaries.dart and prints its size
// and SHA-256, marking the ones that differ from the pins. Run it after
// changing a package version, and paste the new values into binaries.dart.
//
//   dart run tool/pin_binaries.dart
import 'dart:io';

import '../hook_src/binaries.dart';
import '../hook_src/zip_entry.dart';

Future<void> main() async {
  final temp = await Directory.systemTemp.createTemp('onnxruntime_ffi_pin');
  final client = HttpClient();
  var mismatches = 0;
  try {
    final seen = <String>{};
    for (final MapEntry(key: target, value: files) in [...cpuBuilds.entries, ...directMLBuilds.entries]) {
      for (final pinned in files) {
        if (!seen.add('${pinned.package.url} ${pinned.entry}')) continue;
        final out = File('${temp.path}/${seen.length}-${pinned.fileName}');
        final sha = await extractZipEntry(
          client: client,
          url: pinned.package.url,
          entry: pinned.entry,
          destination: out,
          scratch: Directory('${temp.path}/archive'),
        );
        final size = out.lengthSync();
        final ok = sha == pinned.sha256 && size == pinned.size;
        if (!ok) mismatches++;
        print(
          '${ok ? 'ok ' : 'NEW'} $target ${pinned.package} ${pinned.entry}\n    size: $size,\n    sha256: \'$sha\',',
        );
      }
    }
  } finally {
    client.close(force: true);
    await temp.delete(recursive: true);
  }
  if (mismatches > 0) {
    print('$mismatches file(s) differ from the pins.');
    exitCode = 1;
  }
}
