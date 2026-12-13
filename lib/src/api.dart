// The OrtApi functions this package calls, turned into Dart functions once.
// All of them exist since C API version 16 (see minimumApiVersion), so they
// are valid whatever version was negotiated.

import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'bindings.g.dart';
import 'errors.dart';

typedef _Status = Pointer<OrtStatus>;

final class Api {
  Api(this.pointer, this.apiVersion) : _t = pointer.ref;

  final Pointer<OrtApi> pointer;
  final int apiVersion;
  final OrtApi _t;

  late final getErrorCode = _t.GetErrorCode.asFunction<int Function(Pointer<OrtStatus>)>();
  late final getErrorMessage = _t.GetErrorMessage.asFunction<Pointer<Char> Function(Pointer<OrtStatus>)>();
  late final releaseStatus = _t.ReleaseStatus.asFunction<void Function(Pointer<OrtStatus>)>();

  late final createEnv =
      _t.CreateEnv.asFunction<_Status Function(int, Pointer<Char>, Pointer<Pointer<OrtEnv>>)>();
  late final releaseEnv = _t.ReleaseEnv.asFunction<void Function(Pointer<OrtEnv>)>();
  late final getAvailableProviders =
      _t.GetAvailableProviders.asFunction<_Status Function(Pointer<Pointer<Pointer<Char>>>, Pointer<Int>)>();
  late final releaseAvailableProviders =
      _t.ReleaseAvailableProviders.asFunction<_Status Function(Pointer<Pointer<Char>>, int)>();

  late final createSessionOptions =
      _t.CreateSessionOptions.asFunction<_Status Function(Pointer<Pointer<OrtSessionOptions>>)>();
  late final releaseSessionOptions =
      _t.ReleaseSessionOptions.asFunction<void Function(Pointer<OrtSessionOptions>)>();
  late final setIntraOpNumThreads =
      _t.SetIntraOpNumThreads.asFunction<_Status Function(Pointer<OrtSessionOptions>, int)>();
  late final setInterOpNumThreads =
      _t.SetInterOpNumThreads.asFunction<_Status Function(Pointer<OrtSessionOptions>, int)>();
  late final setSessionGraphOptimizationLevel =
      _t.SetSessionGraphOptimizationLevel.asFunction<_Status Function(Pointer<OrtSessionOptions>, int)>();
  late final setSessionExecutionMode =
      _t.SetSessionExecutionMode.asFunction<_Status Function(Pointer<OrtSessionOptions>, int)>();
  late final disableMemPattern =
      _t.DisableMemPattern.asFunction<_Status Function(Pointer<OrtSessionOptions>)>();
  late final setSessionLogSeverityLevel =
      _t.SetSessionLogSeverityLevel.asFunction<_Status Function(Pointer<OrtSessionOptions>, int)>();
  late final sessionOptionsAppendExecutionProvider =
      _t.SessionOptionsAppendExecutionProvider.asFunction<
        _Status Function(
          Pointer<OrtSessionOptions>,
          Pointer<Char>,
          Pointer<Pointer<Char>>,
          Pointer<Pointer<Char>>,
          int,
        )
      >();

  late final createSession =
      _t.CreateSession.asFunction<
        _Status Function(
          Pointer<OrtEnv>,
          Pointer<Char>,
          Pointer<OrtSessionOptions>,
          Pointer<Pointer<OrtSession>>,
        )
      >();
  late final createSessionFromArray =
      _t.CreateSessionFromArray.asFunction<
        _Status Function(
          Pointer<OrtEnv>,
          Pointer<Void>,
          int,
          Pointer<OrtSessionOptions>,
          Pointer<Pointer<OrtSession>>,
        )
      >();
  late final releaseSession = _t.ReleaseSession.asFunction<void Function(Pointer<OrtSession>)>();
  Pointer<NativeFunction<Void Function(Pointer<Void>)>> get releaseSessionPointer => _t.ReleaseSession.cast();

  late final sessionGetInputCount =
      _t.SessionGetInputCount.asFunction<_Status Function(Pointer<OrtSession>, Pointer<Size>)>();
  late final sessionGetOutputCount =
      _t.SessionGetOutputCount.asFunction<_Status Function(Pointer<OrtSession>, Pointer<Size>)>();
  late final sessionGetInputName =
      _t.SessionGetInputName.asFunction<
        _Status Function(Pointer<OrtSession>, int, Pointer<OrtAllocator>, Pointer<Pointer<Char>>)
      >();
  late final sessionGetOutputName =
      _t.SessionGetOutputName.asFunction<
        _Status Function(Pointer<OrtSession>, int, Pointer<OrtAllocator>, Pointer<Pointer<Char>>)
      >();
  late final sessionGetInputTypeInfo =
      _t.SessionGetInputTypeInfo.asFunction<
        _Status Function(Pointer<OrtSession>, int, Pointer<Pointer<OrtTypeInfo>>)
      >();
  late final sessionGetOutputTypeInfo =
      _t.SessionGetOutputTypeInfo.asFunction<
        _Status Function(Pointer<OrtSession>, int, Pointer<Pointer<OrtTypeInfo>>)
      >();
  late final releaseTypeInfo = _t.ReleaseTypeInfo.asFunction<void Function(Pointer<OrtTypeInfo>)>();
  late final getOnnxTypeFromTypeInfo =
      _t.GetOnnxTypeFromTypeInfo.asFunction<_Status Function(Pointer<OrtTypeInfo>, Pointer<UnsignedInt>)>();
  late final castTypeInfoToTensorInfo =
      _t.CastTypeInfoToTensorInfo.asFunction<
        _Status Function(Pointer<OrtTypeInfo>, Pointer<Pointer<OrtTensorTypeAndShapeInfo>>)
      >();

  late final getTensorElementType =
      _t.GetTensorElementType.asFunction<
        _Status Function(Pointer<OrtTensorTypeAndShapeInfo>, Pointer<UnsignedInt>)
      >();
  late final getDimensionsCount =
      _t.GetDimensionsCount.asFunction<_Status Function(Pointer<OrtTensorTypeAndShapeInfo>, Pointer<Size>)>();
  late final getDimensions = _t
      .GetDimensions.asFunction<_Status Function(Pointer<OrtTensorTypeAndShapeInfo>, Pointer<Int64>, int)>();
  late final getSymbolicDimensions =
      _t.GetSymbolicDimensions.asFunction<
        _Status Function(Pointer<OrtTensorTypeAndShapeInfo>, Pointer<Pointer<Char>>, int)
      >();
  late final getTensorShapeElementCount =
      _t.GetTensorShapeElementCount.asFunction<
        _Status Function(Pointer<OrtTensorTypeAndShapeInfo>, Pointer<Size>)
      >();
  late final getTensorTypeAndShape =
      _t.GetTensorTypeAndShape.asFunction<
        _Status Function(Pointer<OrtValue>, Pointer<Pointer<OrtTensorTypeAndShapeInfo>>)
      >();
  late final releaseTensorTypeAndShapeInfo =
      _t.ReleaseTensorTypeAndShapeInfo.asFunction<void Function(Pointer<OrtTensorTypeAndShapeInfo>)>();

  late final getAllocatorWithDefaultOptions =
      _t.GetAllocatorWithDefaultOptions.asFunction<_Status Function(Pointer<Pointer<OrtAllocator>>)>();
  late final allocatorFree =
      _t.AllocatorFree.asFunction<_Status Function(Pointer<OrtAllocator>, Pointer<Void>)>();
  late final createTensorAsOrtValue =
      _t.CreateTensorAsOrtValue.asFunction<
        _Status Function(Pointer<OrtAllocator>, Pointer<Int64>, int, int, Pointer<Pointer<OrtValue>>)
      >();
  late final getTensorMutableData =
      _t.GetTensorMutableData.asFunction<_Status Function(Pointer<OrtValue>, Pointer<Pointer<Void>>)>();
  late final getValueType =
      _t.GetValueType.asFunction<_Status Function(Pointer<OrtValue>, Pointer<UnsignedInt>)>();
  late final releaseValue = _t.ReleaseValue.asFunction<void Function(Pointer<OrtValue>)>();
  Pointer<NativeFunction<Void Function(Pointer<Void>)>> get releaseValuePointer => _t.ReleaseValue.cast();
  late final createTensorWithDataAsOrtValue =
      _t.CreateTensorWithDataAsOrtValue.asFunction<
        _Status Function(
          Pointer<OrtMemoryInfo>,
          Pointer<Void>,
          int,
          Pointer<Int64>,
          int,
          int,
          Pointer<Pointer<OrtValue>>,
        )
      >();
  late final createCpuMemoryInfo =
      _t.CreateCpuMemoryInfo.asFunction<_Status Function(int, int, Pointer<Pointer<OrtMemoryInfo>>)>();
  late final releaseMemoryInfo = _t.ReleaseMemoryInfo.asFunction<void Function(Pointer<OrtMemoryInfo>)>();

  late final createIoBinding =
      _t.CreateIoBinding.asFunction<_Status Function(Pointer<OrtSession>, Pointer<Pointer<OrtIoBinding>>)>();
  late final releaseIoBinding = _t.ReleaseIoBinding.asFunction<void Function(Pointer<OrtIoBinding>)>();
  Pointer<NativeFunction<Void Function(Pointer<Void>)>> get releaseIoBindingPointer =>
      _t.ReleaseIoBinding.cast();
  late final bindInput =
      _t.BindInput.asFunction<_Status Function(Pointer<OrtIoBinding>, Pointer<Char>, Pointer<OrtValue>)>();
  late final bindOutput =
      _t.BindOutput.asFunction<_Status Function(Pointer<OrtIoBinding>, Pointer<Char>, Pointer<OrtValue>)>();
  late final runWithBinding =
      _t.RunWithBinding.asFunction<
        _Status Function(Pointer<OrtSession>, Pointer<OrtRunOptions>, Pointer<OrtIoBinding>)
      >();

  late final run =
      _t.Run.asFunction<
        _Status Function(
          Pointer<OrtSession>,
          Pointer<OrtRunOptions>,
          Pointer<Pointer<Char>>,
          Pointer<Pointer<OrtValue>>,
          int,
          Pointer<Pointer<Char>>,
          int,
          Pointer<Pointer<OrtValue>>,
        )
      >();

  /// The process-wide CPU allocator (not to be released).
  late final Pointer<OrtAllocator> allocator = () {
    final out = calloc<Pointer<OrtAllocator>>();
    try {
      check(getAllocatorWithDefaultOptions(out));
      return out.value;
    } finally {
      calloc.free(out);
    }
  }();

  /// Throws an [OrtException] for a non-null status, and releases it.
  void check(Pointer<OrtStatus> status) {
    if (status == nullptr) return;
    final code = getErrorCode(status);
    final message = getErrorMessage(status).cast<Utf8>().toDartString();
    releaseStatus(status);
    throw OrtException(code, message);
  }

  /// Copies a string ONNX Runtime allocated with [allocator], and frees it.
  String takeString(Pointer<Char> p) {
    try {
      return p.cast<Utf8>().toDartString();
    } finally {
      check(allocatorFree(allocator, p.cast()));
    }
  }
}
