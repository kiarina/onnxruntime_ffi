// The ONNX Runtime binaries the build hook downloads, pinned by URL and
// SHA-256. All come from Microsoft's NuGet packages on nuget.org: one package
// carries the libraries of every desktop target, and only the needed file is
// fetched from it (see zip_entry.dart).
//
// To update: change the versions and URLs, then run
// `dart run tool/pin_binaries.dart` (prints the sizes and SHA-256 to paste
// here), and regenerate the bindings if the CPU build's version changed.

/// A file inside a NuGet package (a zip archive).
final class PinnedFile {
  const PinnedFile({
    required this.assetName,
    required this.package,
    required this.entry,
    required this.size,
    required this.sha256,
  });

  /// The code asset name: `onnxruntime` or `directml`.
  final String assetName;
  final NuGetPackage package;

  /// The path inside the package.
  final String entry;
  final int size;
  final String sha256;

  /// The file name the asset gets on disk.
  String get fileName => entry.substring(entry.lastIndexOf('/') + 1);
}

final class NuGetPackage {
  const NuGetPackage(this.id, this.version);

  final String id;
  final String version;

  Uri get url {
    final lower = id.toLowerCase();
    return Uri.parse('https://api.nuget.org/v3-flatcontainer/$lower/$version/$lower.$version.nupkg');
  }

  @override
  String toString() => '$id $version';
}

/// `Microsoft.ML.OnnxRuntime`: the CPU build, newest release.
const cpuPackage = NuGetPackage('Microsoft.ML.OnnxRuntime', '1.32.0');

/// `Microsoft.ML.OnnxRuntime.DirectML`: the DirectML build. 1.24.4 is the last
/// release (DirectML is in maintenance mode); it also runs the CPU provider.
const directMLOrtPackage = NuGetPackage('Microsoft.ML.OnnxRuntime.DirectML', '1.24.4');

/// `Microsoft.AI.DirectML`: DirectML.dll, which the DirectML build loads.
const directMLPackage = NuGetPackage('Microsoft.AI.DirectML', '1.15.4');

/// The builds the hook can bundle. Keys are `<os>-<arch>`.
const cpuBuilds = <String, List<PinnedFile>>{
  'macos-arm64': [
    PinnedFile(
      assetName: 'onnxruntime',
      package: cpuPackage,
      entry: 'runtimes/osx-arm64/native/libonnxruntime.dylib',
      size: 47622768,
      sha256: '21ff304871400e846a30c8a1165d15173add56598afb45f98227e2dfc716a497',
    ),
  ],
  'linux-x64': [
    PinnedFile(
      assetName: 'onnxruntime',
      package: cpuPackage,
      entry: 'runtimes/linux-x64/native/libonnxruntime.so',
      size: 34824680,
      sha256: '4213d6d8c42ac4754865849cb139d31fc39127db6a326babf90bbc81a6eb52fc',
    ),
  ],
  'linux-arm64': [
    PinnedFile(
      assetName: 'onnxruntime',
      package: cpuPackage,
      entry: 'runtimes/linux-arm64/native/libonnxruntime.so',
      size: 27165936,
      sha256: 'fd1db07c49cb1ad11370ef4393a405eef959fa9622fb5b2880f85d025757e719',
    ),
  ],
  'windows-x64': [
    PinnedFile(
      assetName: 'onnxruntime',
      package: cpuPackage,
      entry: 'runtimes/win-x64/native/onnxruntime.dll',
      size: 20602168,
      sha256: '348c3d29d6995eee37e3451825eaddb7ea7400be3afda6ca2286b12bc775f042',
    ),
  ],
  'windows-arm64': [
    PinnedFile(
      assetName: 'onnxruntime',
      package: cpuPackage,
      entry: 'runtimes/win-arm64/native/onnxruntime.dll',
      size: 19053920,
      sha256: 'd9db6113549a3bd1eae55dbcb96bd95ee1f35c2823f39a42972664abab6517d2',
    ),
  ],
};

const directMLBuilds = <String, List<PinnedFile>>{
  'windows-x64': [
    PinnedFile(
      assetName: 'onnxruntime',
      package: directMLOrtPackage,
      entry: 'runtimes/win-x64/native/onnxruntime.dll',
      size: 17328152,
      sha256: 'e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40',
    ),
    PinnedFile(
      assetName: 'directml',
      package: directMLPackage,
      entry: 'bin/x64-win/DirectML.dll',
      size: 18527776,
      sha256: '9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1',
    ),
  ],
  'windows-arm64': [
    PinnedFile(
      assetName: 'onnxruntime',
      package: directMLOrtPackage,
      entry: 'runtimes/win-arm64/native/onnxruntime.dll',
      size: 17546784,
      sha256: '939fa0be435d253eadd9e394ee94ad6b6ac1878c83b64118bb4bda669eb0e28c',
    ),
    PinnedFile(
      assetName: 'directml',
      package: directMLPackage,
      entry: 'bin/arm64-win/DirectML.dll',
      size: 18444832,
      sha256: '77b0db83ff903f2323f5caf538499d75af6038bbea23b7959f7d232d9a4ab9d4',
    ),
  ],
};
