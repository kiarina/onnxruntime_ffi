// Opens the ONNX Runtime library (the build hook's code asset, or a file the
// caller names) and picks the C API version to use.
//
// OrtApi is a table of function pointers that only grows at the end, so a
// library older than the generated header still works if it is asked for its
// own version: min(ORT_API_VERSION, the library's minor version). That matters
// because the DirectML build stopped at 1.24 while the CPU builds went on.

import 'dart:ffi';
import 'dart:io';
import 'dart:math' as math;

import 'package:ffi/ffi.dart';

import 'bindings.g.dart';
import 'errors.dart';

const _assetId = 'package:onnxruntime_ffi/onnxruntime';
const _directMLAssetId = 'package:onnxruntime_ffi/directml';

/// The oldest C API version this package calls into (ONNX Runtime 1.16).
const minimumApiVersion = 16;

typedef AppendDmlNative = Pointer<OrtStatus> Function(Pointer<OrtSessionOptions>, Int);

@Native<Pointer<OrtApiBase> Function()>(symbol: 'OrtGetApiBase', assetId: _assetId)
external Pointer<OrtApiBase> _bundledGetApiBase();

@Native<AppendDmlNative>(symbol: 'OrtSessionOptionsAppendExecutionProvider_DML', assetId: _assetId)
external Pointer<OrtStatus> _bundledAppendDml(Pointer<OrtSessionOptions> options, int deviceId);

// Only its address is taken: that loads DirectML.dll from the bundle, so that
// the DirectML build's own LoadLibrary("DirectML.dll") finds it loaded.
@Native<Int32 Function(Pointer<Void>, Int32, Pointer<Void>, Pointer<Pointer<Void>>)>(
  symbol: 'DMLCreateDevice',
  assetId: _directMLAssetId,
)
external int _dmlCreateDevice(
  Pointer<Void> device,
  int flags,
  Pointer<Void> riid,
  Pointer<Pointer<Void>> out,
);

/// Where the library came from, and the few exported functions outside
/// OrtApi.
abstract base class OrtLibrary {
  OrtLibrary._();

  /// Opens the library bundled by the build hook.
  factory OrtLibrary.bundled() = _BundledLibrary;

  /// Opens the library at [path]. On Windows, [directMLPath] (or
  /// DirectML.dll next to [path]) is loaded first when it exists.
  factory OrtLibrary.open(String path, {String? directMLPath}) = _PathLibrary;

  String get description;

  Pointer<OrtApiBase> getApiBase();

  /// The DirectML build's `OrtSessionOptionsAppendExecutionProvider_DML`, or
  /// null if this library has none.
  Pointer<NativeFunction<AppendDmlNative>>? get appendDirectML;

  /// Loads DirectML.dll ahead of the DirectML provider, if it is known.
  void preloadDirectML();
}

final class _BundledLibrary extends OrtLibrary {
  _BundledLibrary() : super._();

  @override
  String get description => 'the library bundled by the build hook ($_assetId)';

  @override
  Pointer<OrtApiBase> getApiBase() {
    try {
      return _bundledGetApiBase();
    } on ArgumentError catch (e) {
      throw OrtLoadException(
        'No ONNX Runtime library is bundled for ${Platform.operatingSystem} '
        '(${Abi.current()}): $e. The build hook has no prebuilt library for this target, '
        'or hooks.user_defines.onnxruntime_ffi.build is "none". '
        'Use OnnxRuntime.open(path) with a library of your own.',
      );
    }
  }

  @override
  Pointer<NativeFunction<AppendDmlNative>>? get appendDirectML {
    try {
      return Native.addressOf<NativeFunction<AppendDmlNative>>(_bundledAppendDml);
    } on ArgumentError {
      return null;
    }
  }

  @override
  void preloadDirectML() {
    try {
      Native.addressOf<
        NativeFunction<Int32 Function(Pointer<Void>, Int32, Pointer<Void>, Pointer<Pointer<Void>>)>
      >(_dmlCreateDevice);
    } on ArgumentError {
      // Not bundled; leave it to the DLL search path.
    }
  }
}

final class _PathLibrary extends OrtLibrary {
  _PathLibrary(this.path, {this.directMLPath}) : super._() {
    try {
      _library = DynamicLibrary.open(path);
    } on ArgumentError catch (e) {
      throw OrtLoadException('Could not open ONNX Runtime at $path: $e');
    }
  }

  final String path;
  final String? directMLPath;
  late final DynamicLibrary _library;

  @override
  String get description => path;

  @override
  Pointer<OrtApiBase> getApiBase() {
    if (!_library.providesSymbol('OrtGetApiBase')) {
      throw OrtLoadException('$path is not an ONNX Runtime library (no OrtGetApiBase).');
    }
    return _library.lookupFunction<Pointer<OrtApiBase> Function(), Pointer<OrtApiBase> Function()>(
      'OrtGetApiBase',
    )();
  }

  @override
  Pointer<NativeFunction<AppendDmlNative>>? get appendDirectML {
    const symbol = 'OrtSessionOptionsAppendExecutionProvider_DML';
    return _library.providesSymbol(symbol) ? _library.lookup<NativeFunction<AppendDmlNative>>(symbol) : null;
  }

  @override
  void preloadDirectML() {
    if (!Platform.isWindows) return;
    final candidate = directMLPath ?? File(path).parent.uri.resolve('DirectML.dll').toFilePath();
    if (File(candidate).existsSync()) DynamicLibrary.open(candidate);
  }
}

/// Negotiates the C API version with [library].
({Pointer<OrtApi> api, int apiVersion, String version}) resolveApi(OrtLibrary library) {
  final base = library.getApiBase();
  if (base == nullptr) throw OrtLoadException('OrtGetApiBase returned null (${library.description}).');
  final version = base.ref.GetVersionString
      .asFunction<Pointer<Char> Function()>()()
      .cast<Utf8>()
      .toDartString();
  final minor = int.tryParse(version.split('.').elementAtOrNull(1) ?? '');
  if (minor == null) throw OrtLoadException('Unrecognised ONNX Runtime version "$version".');
  final apiVersion = math.min(ORT_API_VERSION, minor);
  if (apiVersion < minimumApiVersion) {
    throw OrtLoadException(
      'ONNX Runtime $version is too old: onnxruntime_ffi needs 1.$minimumApiVersion or later.',
    );
  }
  final api = base.ref.GetApi.asFunction<Pointer<OrtApi> Function(int)>()(apiVersion);
  if (api == nullptr) {
    throw OrtLoadException('ONNX Runtime $version does not offer C API version $apiVersion.');
  }
  return (api: api, apiVersion: apiVersion, version: version);
}
