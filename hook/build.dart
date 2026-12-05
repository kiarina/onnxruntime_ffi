// Bundles the ONNX Runtime shared library as the code asset
// `package:onnxruntime_ffi/onnxruntime` (and, for the DirectML build,
// DirectML.dll as `package:onnxruntime_ffi/directml`).
//
// The files are downloaded from nuget.org on the first build, checked against
// the SHA-256 pinned in hook_src/binaries.dart, and kept in the hook's shared
// output directory. Nothing outside the hook's own directories is bundled:
// a user-supplied library is copied in first.
//
// User-defines (in the root package's pubspec.yaml):
//
//   hooks:
//     user_defines:
//       onnxruntime_ffi:
//         build: auto        # auto | cpu | directml | none
//         library: path/to/onnxruntime.dll   # bundle this instead
//         directml_library: path/to/DirectML.dll
//
// `auto` is the DirectML build on Windows and the CPU build elsewhere.
// `none` bundles nothing; open a library with `OnnxRuntime.open(path)`.
import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:crypto/crypto.dart';
import 'package:hooks/hooks.dart';

import '../hook_src/binaries.dart';
import '../hook_src/zip_entry.dart';

const _builds = {'auto', 'cpu', 'directml', 'none'};

void main(List<String> args) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) return;
    final code = input.config.code;
    if (code.linkModePreference == LinkModePreference.static) {
      throw UnsupportedError('onnxruntime_ffi: ONNX Runtime can only be bundled as a dynamic library.');
    }

    final buildName = input.userDefines['build'] ?? 'auto';
    if (buildName is! String || !_builds.contains(buildName)) {
      throw ArgumentError(
        'hooks.user_defines.onnxruntime_ffi.build must be one of ${_builds.join(', ')}, not "$buildName".',
      );
    }
    final outDir = Directory.fromUri(input.outputDirectory);
    await outDir.create(recursive: true);

    void add(String assetName, File file) => output.assets.code.add(
      CodeAsset(
        package: input.packageName,
        name: assetName,
        linkMode: DynamicLoadingBundled(),
        file: file.uri,
      ),
    );

    // A library of the user's own: copy it into the hook's directory.
    final userLibrary = input.userDefines.path('library');
    if (userLibrary != null) {
      output.dependencies.add(userLibrary);
      add('onnxruntime', await _copyInto(File.fromUri(userLibrary), outDir));
      final userDirectML = input.userDefines.path('directml_library');
      if (userDirectML != null) {
        output.dependencies.add(userDirectML);
        add('directml', await _copyInto(File.fromUri(userDirectML), outDir));
      }
      return;
    }
    if (buildName == 'none') return;

    final target = '${_osName(code.targetOS)}-${_archName(code.targetArchitecture)}';
    final isWindows = code.targetOS == OS.windows;
    if (buildName == 'directml' && !isWindows) {
      throw ArgumentError('onnxruntime_ffi: the DirectML build is only for Windows (target: $target).');
    }
    final useDirectML = isWindows && buildName != 'cpu';
    final files = (useDirectML ? directMLBuilds : cpuBuilds)[target];
    if (files == null) {
      // Not fatal, so that an app that also targets other platforms still
      // builds. OnnxRuntime() explains at run time.
      print(
        'onnxruntime_ffi: no prebuilt ONNX Runtime for $target; nothing bundled. '
        'Use OnnxRuntime.open(path), or set hooks.user_defines.onnxruntime_ffi.library.',
      );
      return;
    }

    final cache = Directory.fromUri(input.outputDirectoryShared.resolve('downloads/'));
    final client = HttpClient()..connectionTimeout = const Duration(seconds: 30);
    try {
      for (final pinned in files) {
        final cached = await _fetch(client, pinned, cache);
        final bundled = await _copyInto(cached, outDir);
        if (code.targetOS == OS.macOS) await _resignAdHoc(bundled);
        add(pinned.assetName, bundled);
      }
    } finally {
      client.close(force: true);
    }
  });
}

/// Returns the verified file from the cache, downloading it if needed.
Future<File> _fetch(HttpClient client, PinnedFile pinned, Directory cache) async {
  final dir = Directory.fromUri(cache.uri.resolve('${pinned.sha256.substring(0, 16)}/'));
  final file = File.fromUri(dir.uri.resolve(pinned.fileName));
  final archive = Directory.fromUri(dir.uri.resolve('archive/'));
  if (file.existsSync() && file.lengthSync() == pinned.size && await _sha256(file) == pinned.sha256) {
    return file;
  }
  final String actual;
  try {
    actual = await extractZipEntry(
      client: client,
      url: pinned.package.url,
      entry: pinned.entry,
      destination: file,
      scratch: archive,
    );
  } on IOException catch (e) {
    throw FetchException(
      'onnxruntime_ffi: could not download ${pinned.fileName} from ${pinned.package} '
      '(${pinned.package.url}): $e\n'
      'The first build needs network access to nuget.org. To build offline, put your own '
      'library in place with hooks.user_defines.onnxruntime_ffi.library, or set build: none '
      'and call OnnxRuntime.open(path).',
    );
  }
  if (actual != pinned.sha256) {
    await file.delete();
    throw FetchException(
      'onnxruntime_ffi: SHA-256 mismatch for ${pinned.entry} of ${pinned.package}: '
      'expected ${pinned.sha256}, got $actual.',
    );
  }
  if (archive.existsSync()) await archive.delete(recursive: true);
  return file;
}

/// Copies [source] into [dir].
Future<File> _copyInto(File source, Directory dir) async {
  if (!source.existsSync()) throw ArgumentError('onnxruntime_ffi: ${source.path} does not exist.');
  return source.copy(dir.uri.resolve(source.uri.pathSegments.last).toFilePath());
}

/// Replaces Microsoft's signature of a macOS library with an ad-hoc one.
///
/// `dart` re-signs bundled dylibs ad hoc (`codesign --force --sign -`), and
/// the codesign of some Xcode versions refuses to replace the signature of
/// the 1.32.0 dylib ("timestamps differ by 181 seconds": its signing time and
/// its timestamp are 3 minutes apart). codesign_allocate drops the signature
/// without checking it; an arm64 dylib must then be signed again to load.
Future<void> _resignAdHoc(File dylib) async {
  final stripped = File('${dylib.path}.unsigned');
  for (final (tool, args) in [
    ('/usr/bin/codesign_allocate', ['-i', dylib.path, '-r', '-o', stripped.path]),
    ('/usr/bin/codesign', ['--force', '--sign', '-', stripped.path]),
  ]) {
    final result = await Process.run(tool, args);
    if (result.exitCode != 0) {
      if (stripped.existsSync()) await stripped.delete();
      print('onnxruntime_ffi: keeping the original signature; $tool failed: ${result.stderr}');
      return;
    }
  }
  await stripped.rename(dylib.path);
}

Future<String> _sha256(File file) async => (await sha256.bind(file.openRead()).first).toString();

String _osName(OS os) => switch (os) {
  OS.macOS => 'macos',
  OS.linux => 'linux',
  OS.windows => 'windows',
  _ => os.name,
};

String _archName(Architecture arch) => switch (arch) {
  Architecture.arm64 => 'arm64',
  Architecture.x64 => 'x64',
  _ => arch.name,
};
