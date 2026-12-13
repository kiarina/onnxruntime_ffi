import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'api.dart';
import 'bindings.g.dart';
import 'errors.dart';
import 'library.dart';
import 'options.dart';
import 'tensor.dart';

part 'native.dart';

const _onnxTypeTensor = 1;
const _executionSequential = 0;

/// A loaded ONNX Runtime library and its environment (`OrtEnv`).
///
/// One per process is enough. Sessions keep it open; [close] closes the
/// sessions that are still open and then the environment.
final class OnnxRuntime {
  OnnxRuntime._(this._library, LoggingLevel logLevel) {
    final resolved = resolveApi(_library);
    _api = Api(resolved.api, resolved.apiVersion);
    version = resolved.version;
    _env = using((arena) {
      final out = arena<Pointer<OrtEnv>>();
      _api.check(
        _api.createEnv(logLevel.value, 'onnxruntime_ffi'.toNativeUtf8(allocator: arena).cast(), out),
      );
      return out.value;
    });
  }

  /// Opens the library bundled by the build hook.
  factory OnnxRuntime({LoggingLevel logLevel = LoggingLevel.warning}) =>
      OnnxRuntime._(OrtLibrary.bundled(), logLevel);

  /// Opens the ONNX Runtime library at [libraryPath] (for example a build
  /// with other execution providers). On Windows, [directMLPath] or a
  /// `DirectML.dll` next to the library is loaded first when present.
  factory OnnxRuntime.open(
    String libraryPath, {
    String? directMLPath,
    LoggingLevel logLevel = LoggingLevel.warning,
  }) => OnnxRuntime._(OrtLibrary.open(libraryPath, directMLPath: directMLPath), logLevel);

  final OrtLibrary _library;
  late final Api _api;
  late final Pointer<OrtEnv> _env;
  final _sessions = <WeakReference<Session>>{};
  bool _closed = false;

  /// The library's version, such as `1.32.0`.
  late final String version;

  /// The C API version in use: the generated header's, or the library's own
  /// if it is older.
  int get apiVersion => _api.apiVersion;

  /// Where the library came from.
  String get libraryDescription => _library.description;

  /// The execution providers compiled into the library, such as
  /// `CPUExecutionProvider` and `DmlExecutionProvider`.
  List<String> get availableProviders {
    _checkOpen();
    return using((arena) {
      final list = arena<Pointer<Pointer<Char>>>();
      final count = arena<Int>();
      _api.check(_api.getAvailableProviders(list, count));
      try {
        return [for (var i = 0; i < count.value; i++) list.value[i].cast<Utf8>().toDartString()];
      } finally {
        _api.check(_api.releaseAvailableProviders(list.value, count.value));
      }
    });
  }

  /// Loads the model at [modelPath].
  Session createSession(String modelPath, [SessionOptions options = const SessionOptions()]) {
    _checkOpen();
    return using((arena) {
      final path = Platform.isWindows
          ? modelPath
                .toNativeUtf16(allocator: arena)
                .cast<Char>() // ORTCHAR_T is wchar_t
          : modelPath.toNativeUtf8(allocator: arena).cast<Char>();
      return _newSession(options, arena, (native, out) => _api.createSession(_env, path, native, out));
    });
  }

  /// Loads a model from its bytes.
  Session createSessionFromBytes(Uint8List model, [SessionOptions options = const SessionOptions()]) {
    _checkOpen();
    return using((arena) {
      final bytes = arena<Uint8>(model.isEmpty ? 1 : model.length);
      bytes.asTypedList(model.length).setAll(0, model);
      return _newSession(
        options,
        arena,
        (native, out) => _api.createSessionFromArray(_env, bytes.cast(), model.length, native, out),
      );
    });
  }

  Session _newSession(
    SessionOptions options,
    Arena arena,
    Pointer<OrtStatus> Function(Pointer<OrtSessionOptions>, Pointer<Pointer<OrtSession>>) create,
  ) {
    final nativeOptions = _sessionOptions(options, arena);
    try {
      final out = arena<Pointer<OrtSession>>();
      _api.check(create(nativeOptions, out));
      final session = Session._(this, out.value);
      _sessions.add(WeakReference(session));
      return session;
    } finally {
      _api.releaseSessionOptions(nativeOptions);
    }
  }

  Pointer<OrtSessionOptions> _sessionOptions(SessionOptions options, Arena arena) {
    final out = arena<Pointer<OrtSessionOptions>>();
    _api.check(_api.createSessionOptions(out));
    final native = out.value;
    try {
      _api.check(_api.setSessionGraphOptimizationLevel(native, options.graphOptimization.value));
      if (options.intraOpThreads case final n?) _api.check(_api.setIntraOpNumThreads(native, n));
      if (options.interOpThreads case final n?) _api.check(_api.setInterOpNumThreads(native, n));
      if (options.logLevel case final level?) {
        _api.check(_api.setSessionLogSeverityLevel(native, level.value));
      }
      for (final provider in options.providers) {
        switch (provider) {
          case CpuExecutionProvider():
            break;
          case DirectMLExecutionProvider(:final deviceId):
            final append = _library.appendDirectML;
            if (append == null) {
              throw OrtLoadException(
                'ONNX Runtime $version (${_library.description}) has no DirectML provider. '
                'On Windows the build hook bundles the DirectML build unless '
                'hooks.user_defines.onnxruntime_ffi.build is "cpu".',
              );
            }
            // DirectML does not support memory patterns or parallel execution.
            _api.check(_api.disableMemPattern(native));
            _api.check(_api.setSessionExecutionMode(native, _executionSequential));
            _library.preloadDirectML();
            _api.check(
              append.asFunction<Pointer<OrtStatus> Function(Pointer<OrtSessionOptions>, int)>()(
                native,
                deviceId,
              ),
            );
          case CoreMLExecutionProvider():
            _appendNamed(native, 'CoreML', provider.options, arena);
          case NamedExecutionProvider(:final name, :final options):
            _appendNamed(native, name, options, arena);
        }
      }
      return native;
    } catch (_) {
      _api.releaseSessionOptions(native);
      rethrow;
    }
  }

  void _appendNamed(
    Pointer<OrtSessionOptions> native,
    String name,
    Map<String, String> options,
    Arena arena,
  ) {
    final keys = arena<Pointer<Char>>(options.isEmpty ? 1 : options.length);
    final values = arena<Pointer<Char>>(options.isEmpty ? 1 : options.length);
    var i = 0;
    options.forEach((k, v) {
      keys[i] = k.toNativeUtf8(allocator: arena).cast();
      values[i] = v.toNativeUtf8(allocator: arena).cast();
      i++;
    });
    _api.check(
      _api.sessionOptionsAppendExecutionProvider(
        native,
        name.toNativeUtf8(allocator: arena).cast(),
        keys,
        values,
        options.length,
      ),
    );
  }

  /// A tensor of [type] and [shape] in memory from ONNX Runtime's CPU
  /// allocator, for [Session.bind]. Its elements start out undefined; write
  /// them through [NativeTensor.data].
  NativeTensor allocateTensor(TensorElementType type, List<int> shape) {
    _checkOpen();
    _checkNativeShape(type, shape);
    return using((arena) {
      final out = arena<Pointer<OrtValue>>();
      _api.check(
        _api.createTensorAsOrtValue(
          _api.allocator,
          _nativeShape(shape, arena),
          shape.length,
          type.onnxValue,
          out,
        ),
      );
      final value = out.value;
      final data = arena<Pointer<Void>>();
      try {
        _api.check(_api.getTensorMutableData(value, data));
      } catch (_) {
        _api.releaseValue(value);
        rethrow;
      }
      return NativeTensor._(_api, type, shape, value, data.value, owned: true);
    });
  }

  /// A tensor of [type] and [shape] over native memory you own, starting at
  /// [data] (CPU memory, at least as many bytes as the shape needs, aligned
  /// for the element type). Nothing is copied: ONNX Runtime reads and writes
  /// [data] directly.
  ///
  /// The tensor does not own [data]. Keep it alive, and do not move or free
  /// it, until the tensor and every binding that uses it are closed.
  NativeTensor wrapTensor(TensorElementType type, Pointer<Void> data, List<int> shape) {
    _checkOpen();
    _checkNativeShape(type, shape);
    if (data == nullptr) throw ArgumentError.value(data, 'data', 'must not be null');
    final bytes = shape.fold(1, (a, b) => a * b) * type.byteSize;
    return using((arena) {
      final infoOut = arena<Pointer<OrtMemoryInfo>>();
      _api.check(_api.createCpuMemoryInfo(_ortDeviceAllocator, _ortMemTypeDefault, infoOut));
      try {
        final out = arena<Pointer<OrtValue>>();
        _api.check(
          _api.createTensorWithDataAsOrtValue(
            infoOut.value,
            data,
            bytes,
            _nativeShape(shape, arena),
            shape.length,
            type.onnxValue,
            out,
          ),
        );
        return NativeTensor._(_api, type, shape, out.value, data, owned: false);
      } finally {
        _api.releaseMemoryInfo(infoOut.value); // the tensor keeps its own copy
      }
    });
  }

  /// Closes the sessions that are still open, then the environment.
  void close() {
    if (_closed) return;
    for (final ref in _sessions) {
      ref.target?.close();
    }
    _sessions.clear();
    _api.releaseEnv(_env);
    _closed = true;
  }

  void _checkOpen() {
    if (_closed) throw StateError('OnnxRuntime is closed');
  }
}

/// The name, element type and shape of a model input or output.
final class TensorInfo {
  const TensorInfo({
    required this.name,
    required this.type,
    required this.shape,
    required this.symbolicShape,
  });

  final String name;

  /// The element type, or null if the value is not a tensor (a sequence or a
  /// map) or of a type this package does not know.
  final TensorElementType? type;

  /// The dimensions; -1 where the model leaves one free.
  final List<int> shape;

  /// The names of free dimensions (such as `batch`), null where a dimension
  /// has none.
  final List<String?> symbolicShape;

  @override
  String toString() => '$name: ${type?.name ?? 'non-tensor'} $shape';
}

/// A loaded model (`OrtSession`).
///
/// [close] releases it; a session that is dropped without [close] is
/// released when it is garbage collected.
final class Session implements Finalizable {
  Session._(this._runtime, this._session) {
    _finalizerFor(_api).attach(this, _session.cast(), detach: this);
    inputs = List.unmodifiable(_infos(input: true));
    outputs = List.unmodifiable(_infos(input: false));
  }

  static final _finalizers = <int, NativeFinalizer>{};

  static NativeFinalizer _finalizerFor(Api api) =>
      _finalizers.putIfAbsent(api.pointer.address, () => NativeFinalizer(api.releaseSessionPointer));

  final OnnxRuntime _runtime;
  final Pointer<OrtSession> _session;
  final _bindings = <WeakReference<IoBinding>>{};
  bool _closed = false;

  Api get _api => _runtime._api;

  late final List<TensorInfo> inputs;
  late final List<TensorInfo> outputs;

  List<String> get inputNames => [for (final i in inputs) i.name];
  List<String> get outputNames => [for (final o in outputs) o.name];

  bool get isClosed => _closed;

  /// Runs the model on [inputs] (by input name) and returns the outputs named
  /// in [outputNames], or all outputs.
  Map<String, Tensor> run(Map<String, Tensor> inputs, {List<String>? outputNames}) {
    if (_closed) throw StateError('Session is closed');
    final names = outputNames ?? this.outputNames;
    return using((arena) {
      final inNames = arena<Pointer<Char>>(inputs.isEmpty ? 1 : inputs.length);
      final inValues = arena<Pointer<OrtValue>>(inputs.isEmpty ? 1 : inputs.length);
      final outNames = arena<Pointer<Char>>(names.isEmpty ? 1 : names.length);
      final outValues = arena<Pointer<OrtValue>>(names.isEmpty ? 1 : names.length);
      try {
        var i = 0;
        for (final MapEntry(:key, :value) in inputs.entries) {
          inNames[i] = key.toNativeUtf8(allocator: arena).cast();
          inValues[i] = _toValue(value, arena);
          i++;
        }
        for (var o = 0; o < names.length; o++) {
          outNames[o] = names[o].toNativeUtf8(allocator: arena).cast();
        }
        _api.check(
          _api.run(_session, nullptr, inNames, inValues, inputs.length, outNames, names.length, outValues),
        );
        return {for (var o = 0; o < names.length; o++) names[o]: _fromValue(outValues[o], names[o], arena)};
      } finally {
        for (var i = 0; i < inputs.length; i++) {
          if (inValues[i] != nullptr) _api.releaseValue(inValues[i]);
        }
        for (var o = 0; o < names.length; o++) {
          if (outValues[o] != nullptr) _api.releaseValue(outValues[o]);
        }
      }
    });
  }

  /// [OnnxRuntime.allocateTensor] for this session's runtime.
  NativeTensor allocateTensor(TensorElementType type, List<int> shape) =>
      _runtime.allocateTensor(type, shape);

  /// Binds [inputs] and [outputs] (by name) to this session once, for running
  /// it again and again with [IoBinding.run]: ONNX Runtime reads the inputs
  /// from, and writes the outputs into, the tensors' own memory, with nothing
  /// allocated or copied per run.
  ///
  /// Every model input must be bound. [outputs] may be any non-empty subset
  /// of the model's outputs; the others are not computed unless a bound one
  /// needs them. Each tensor's element type must match the model's, and its
  /// shape too, where a dimension the model leaves free (-1) takes the
  /// tensor's size. The outputs' shapes must be what the model produces for
  /// those inputs, or [IoBinding.run] throws an [OrtException].
  ///
  /// Closing the session closes its bindings.
  IoBinding bind({required Map<String, NativeTensor> inputs, required Map<String, NativeTensor> outputs}) {
    if (_closed) throw StateError('Session is closed');
    _checkBound('input', inputs, this.inputs);
    _checkBound('output', outputs, this.outputs);
    final missing = [
      for (final i in this.inputs)
        if (!inputs.containsKey(i.name)) i.name,
    ];
    if (missing.isNotEmpty) throw ArgumentError('inputs ${missing.join(', ')} are not bound');
    if (outputs.isEmpty) throw ArgumentError('bind at least one output');
    return using((arena) {
      final out = arena<Pointer<OrtIoBinding>>();
      _api.check(_api.createIoBinding(_session, out));
      final native = out.value;
      try {
        for (final MapEntry(:key, :value) in inputs.entries) {
          _api.check(_api.bindInput(native, key.toNativeUtf8(allocator: arena).cast(), value._value));
        }
        for (final MapEntry(:key, :value) in outputs.entries) {
          _api.check(_api.bindOutput(native, key.toNativeUtf8(allocator: arena).cast(), value._value));
        }
      } catch (_) {
        _api.releaseIoBinding(native);
        rethrow;
      }
      final binding = IoBinding._(this, native, inputs, outputs);
      _bindings
        ..removeWhere((ref) => ref.target == null)
        ..add(WeakReference(binding));
      return binding;
    });
  }

  /// Releases the session, and closes its bindings first. Further calls do
  /// nothing.
  void close() {
    if (_closed) return;
    _closed = true;
    for (final ref in _bindings) {
      ref.target?.close();
    }
    _bindings.clear();
    _finalizerFor(_api).detach(this);
    _api.releaseSession(_session);
  }

  Pointer<OrtValue> _toValue(Tensor tensor, Arena arena) {
    final shape = arena<Int64>(tensor.shape.isEmpty ? 1 : tensor.shape.length);
    for (var d = 0; d < tensor.shape.length; d++) {
      shape[d] = tensor.shape[d];
    }
    final out = arena<Pointer<OrtValue>>();
    _api.check(
      _api.createTensorAsOrtValue(_api.allocator, shape, tensor.shape.length, tensor.type.onnxValue, out),
    );
    final value = out.value;
    final bytes = tensor.data.lengthInBytes;
    if (bytes > 0) {
      try {
        final data = arena<Pointer<Void>>();
        _api.check(_api.getTensorMutableData(value, data));
        data.value
            .cast<Uint8>()
            .asTypedList(bytes)
            .setAll(0, tensor.data.buffer.asUint8List(tensor.data.offsetInBytes, bytes));
      } catch (_) {
        _api.releaseValue(value);
        rethrow;
      }
    }
    return value;
  }

  Tensor _fromValue(Pointer<OrtValue> value, String name, Arena arena) {
    final kind = arena<UnsignedInt>();
    _api.check(_api.getValueType(value, kind));
    if (kind.value != _onnxTypeTensor) throw UnsupportedError('output $name is not a tensor');
    final infoOut = arena<Pointer<OrtTensorTypeAndShapeInfo>>();
    _api.check(_api.getTensorTypeAndShape(value, infoOut));
    final info = infoOut.value;
    final TensorElementType type;
    final List<int> shape;
    try {
      final element = arena<UnsignedInt>();
      _api.check(_api.getTensorElementType(info, element));
      final known = TensorElementType.fromOnnx(element.value);
      if (known == null || !known.isSupported) {
        throw UnsupportedError('output $name has element type ${known?.name ?? element.value}');
      }
      type = known;
      shape = _dimensions(info, arena);
    } finally {
      _api.releaseTensorTypeAndShapeInfo(info);
    }
    final count = shape.fold(1, (a, b) => a * b);
    final data = _newData(type, count);
    final bytes = data.lengthInBytes;
    if (bytes > 0) {
      final pointer = arena<Pointer<Void>>();
      _api.check(_api.getTensorMutableData(value, pointer));
      data.buffer.asUint8List().setAll(0, pointer.value.cast<Uint8>().asTypedList(bytes));
    }
    return Tensor(type, data, shape);
  }

  List<int> _dimensions(Pointer<OrtTensorTypeAndShapeInfo> info, Arena arena) {
    final rank = arena<Size>();
    _api.check(_api.getDimensionsCount(info, rank));
    final dims = arena<Int64>(rank.value == 0 ? 1 : rank.value);
    _api.check(_api.getDimensions(info, dims, rank.value));
    return [for (var d = 0; d < rank.value; d++) dims[d]];
  }

  List<TensorInfo> _infos({required bool input}) => using((arena) {
    final count = arena<Size>();
    _api.check(
      input ? _api.sessionGetInputCount(_session, count) : _api.sessionGetOutputCount(_session, count),
    );
    final result = <TensorInfo>[];
    for (var i = 0; i < count.value; i++) {
      final namePointer = arena<Pointer<Char>>();
      _api.check(
        input
            ? _api.sessionGetInputName(_session, i, _api.allocator, namePointer)
            : _api.sessionGetOutputName(_session, i, _api.allocator, namePointer),
      );
      final name = _api.takeString(namePointer.value);
      final typeOut = arena<Pointer<OrtTypeInfo>>();
      _api.check(
        input
            ? _api.sessionGetInputTypeInfo(_session, i, typeOut)
            : _api.sessionGetOutputTypeInfo(_session, i, typeOut),
      );
      try {
        final kind = arena<UnsignedInt>();
        _api.check(_api.getOnnxTypeFromTypeInfo(typeOut.value, kind));
        if (kind.value != _onnxTypeTensor) {
          result.add(TensorInfo(name: name, type: null, shape: const [], symbolicShape: const []));
          continue;
        }
        final tensorOut = arena<Pointer<OrtTensorTypeAndShapeInfo>>();
        _api.check(_api.castTypeInfoToTensorInfo(typeOut.value, tensorOut)); // owned by the type info
        final element = arena<UnsignedInt>();
        _api.check(_api.getTensorElementType(tensorOut.value, element));
        final shape = _dimensions(tensorOut.value, arena);
        final symbols = arena<Pointer<Char>>(shape.isEmpty ? 1 : shape.length);
        _api.check(_api.getSymbolicDimensions(tensorOut.value, symbols, shape.length));
        result.add(
          TensorInfo(
            name: name,
            type: TensorElementType.fromOnnx(element.value),
            shape: List.unmodifiable(shape),
            symbolicShape: List.unmodifiable([
              for (var d = 0; d < shape.length; d++)
                switch (symbols[d]) {
                  final p when p == nullptr => null,
                  final p => p.cast<Utf8>().toDartString().nullIfEmpty,
                },
            ]),
          ),
        );
      } finally {
        _api.releaseTypeInfo(typeOut.value);
      }
    }
    return result;
  });
}

extension on String {
  String? get nullIfEmpty => isEmpty ? null : this;
}

TypedData _newData(TensorElementType type, int count) => switch (type) {
  TensorElementType.float32 => Float32List(count),
  TensorElementType.float64 => Float64List(count),
  TensorElementType.int8 => Int8List(count),
  TensorElementType.uint8 || TensorElementType.boolean => Uint8List(count),
  TensorElementType.int16 => Int16List(count),
  TensorElementType.uint16 || TensorElementType.float16 || TensorElementType.bfloat16 => Uint16List(count),
  TensorElementType.int32 => Int32List(count),
  TensorElementType.uint32 => Uint32List(count),
  TensorElementType.int64 => Int64List(count),
  TensorElementType.uint64 => Uint64List(count),
  TensorElementType.string ||
  TensorElementType.complex64 ||
  TensorElementType.complex128 => throw UnsupportedError('${type.name} tensors'),
};
