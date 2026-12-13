part of 'runtime.dart';

// The opt-in path that keeps tensors in native memory: NativeTensor (an
// OrtValue that lives until close) and IoBinding (inputs and outputs bound to
// a session once, then run again and again). Session.run and Tensor do not
// use any of this.

const _ortDeviceAllocator = 0; // OrtAllocatorType.OrtDeviceAllocator
const _ortMemTypeDefault = 0; // OrtMemType.OrtMemTypeDefault

/// A tensor whose elements live in native memory, for reuse across runs.
///
/// Make one with [OnnxRuntime.allocateTensor] (memory from ONNX Runtime's
/// CPU allocator) or [OnnxRuntime.wrapTensor] (memory you own), write into
/// [data], and bind it to a session with [Session.bind]. Nothing is copied:
/// [data] is a view of the tensor's memory, so writes go straight to ONNX
/// Runtime and outputs can be read straight back.
///
/// Unlike a [Tensor], a [NativeTensor] points into native memory:
///
/// - The views returned by [data] and `as...List()` must not be used after
///   [close], and a view does not keep its tensor alive: hold on to the
///   [NativeTensor] (or a binding that uses it) for as long as you use its
///   views. They cannot be sent to another isolate without a copy; use
///   [toTensor] to keep or send a result.
/// - A bound output is overwritten by every run.
///
/// [close] releases it; a tensor that is dropped without [close] is released
/// when it is garbage collected.
final class NativeTensor implements Finalizable {
  NativeTensor._(
    this._api,
    this.type,
    List<int> shape,
    this._value,
    Pointer<Void> pointer, {
    required bool owned,
  }) : shape = List.unmodifiable(shape),
       length = shape.fold(1, (a, b) => a * b),
       _pointer = pointer {
    _view = length == 0 ? _newData(type, 0) : _viewOf(type, pointer, length);
    _finalizerFor(_api).attach(this, _value.cast(), detach: this, externalSize: owned ? lengthInBytes : 0);
  }

  static final _finalizers = <int, NativeFinalizer>{};

  static NativeFinalizer _finalizerFor(Api api) =>
      _finalizers.putIfAbsent(api.pointer.address, () => NativeFinalizer(api.releaseValuePointer));

  final Api _api;
  final Pointer<OrtValue> _value;
  final Pointer<Void> _pointer;
  late final TypedData _view;
  bool _closed = false;

  final TensorElementType type;
  final List<int> shape;

  /// The number of elements.
  final int length;

  int get lengthInBytes => length * type.byteSize;

  bool get isClosed => _closed;

  /// The elements in row-major order: a typed-list view of the native memory
  /// (a [Float32List] for float32, a [Uint8List] for uint8 and bool, a
  /// [Uint16List] for float16, and so on).
  TypedData get data {
    _checkOpen();
    return _view;
  }

  /// The address of the first element, for handing to other native code.
  Pointer<Void> get pointer {
    _checkOpen();
    return _pointer;
  }

  Float32List asFloat32List() => _as(TensorElementType.float32);
  Float64List asFloat64List() => _as(TensorElementType.float64);
  Int64List asInt64List() => _as(TensorElementType.int64);
  Int32List asInt32List() => _as(TensorElementType.int32);
  Uint8List asUint8List() => _as(TensorElementType.uint8);

  /// The raw bit patterns of a float16 tensor.
  Uint16List asFloat16Bits() => _as(TensorElementType.float16);

  /// A copy in Dart memory, which outlives this tensor and the next run.
  Tensor toTensor() {
    _checkOpen();
    final copy = _newData(type, length);
    if (length > 0) copy.buffer.asUint8List().setAll(0, _pointer.cast<Uint8>().asTypedList(lengthInBytes));
    return Tensor(type, copy, shape);
  }

  /// Releases the tensor (and its memory, if ONNX Runtime allocated it).
  /// Further calls do nothing.
  void close() {
    if (_closed) return;
    _closed = true;
    _finalizerFor(_api).detach(this);
    _api.releaseValue(_value);
  }

  T _as<T extends TypedData>(TensorElementType expected) {
    if (type != expected) throw StateError('this is a ${type.name} tensor, not ${expected.name}');
    return data as T;
  }

  void _checkOpen() {
    if (_closed) throw StateError('NativeTensor is closed');
  }

  @override
  String toString() => 'NativeTensor(${type.name}, $shape${_closed ? ', closed' : ''})';
}

/// Inputs and outputs bound to a session once (`OrtIoBinding`), for running
/// it again and again without allocating or copying.
///
/// Made by [Session.bind]. Every [run] reads the bound input tensors and
/// writes the bound output tensors in place. The binding does not own the
/// tensors: close it before them, or at least do not [run] it after closing
/// one (that throws a [StateError]).
///
/// [close] releases it, and so does closing its session; a binding that is
/// dropped without [close] is released when it is garbage collected.
final class IoBinding implements Finalizable {
  IoBinding._(
    this._session,
    this._binding,
    Map<String, NativeTensor> inputs,
    Map<String, NativeTensor> outputs,
  ) : inputs = Map.unmodifiable(inputs),
      outputs = Map.unmodifiable(outputs),
      _tensors = List.unmodifiable([...inputs.entries, ...outputs.entries]) {
    _finalizerFor(_api).attach(this, _binding.cast(), detach: this);
  }

  static final _finalizers = <int, NativeFinalizer>{};

  static NativeFinalizer _finalizerFor(Api api) =>
      _finalizers.putIfAbsent(api.pointer.address, () => NativeFinalizer(api.releaseIoBindingPointer));

  final Session _session;
  final Pointer<OrtIoBinding> _binding;
  final List<MapEntry<String, NativeTensor>> _tensors;
  bool _closed = false;

  Api get _api => _session._api;

  /// The bound input tensors, by input name.
  final Map<String, NativeTensor> inputs;

  /// The bound output tensors, by output name. Each [run] overwrites them.
  final Map<String, NativeTensor> outputs;

  bool get isClosed => _closed;

  /// Runs the session on the bound inputs, writing the bound outputs.
  void run() {
    if (_closed) throw StateError('IoBinding is closed');
    for (var i = 0; i < _tensors.length; i++) {
      final entry = _tensors[i];
      if (entry.value._closed) throw StateError('the tensor bound to ${entry.key} is closed');
    }
    _api.check(_api.runWithBinding(_session._session, nullptr, _binding));
  }

  /// Releases the binding (not its tensors). Further calls do nothing.
  void close() {
    if (_closed) return;
    _closed = true;
    _finalizerFor(_api).detach(this);
    _api.releaseIoBinding(_binding);
  }
}

TypedData _viewOf(TensorElementType type, Pointer<Void> p, int count) => switch (type) {
  TensorElementType.float32 => p.cast<Float>().asTypedList(count),
  TensorElementType.float64 => p.cast<Double>().asTypedList(count),
  TensorElementType.int8 => p.cast<Int8>().asTypedList(count),
  TensorElementType.uint8 || TensorElementType.boolean => p.cast<Uint8>().asTypedList(count),
  TensorElementType.int16 => p.cast<Int16>().asTypedList(count),
  TensorElementType.uint16 ||
  TensorElementType.float16 ||
  TensorElementType.bfloat16 => p.cast<Uint16>().asTypedList(count),
  TensorElementType.int32 => p.cast<Int32>().asTypedList(count),
  TensorElementType.uint32 => p.cast<Uint32>().asTypedList(count),
  TensorElementType.int64 => p.cast<Int64>().asTypedList(count),
  TensorElementType.uint64 => p.cast<Uint64>().asTypedList(count),
  TensorElementType.string ||
  TensorElementType.complex64 ||
  TensorElementType.complex128 => throw UnsupportedError('${type.name} tensors'),
};

void _checkNativeShape(TensorElementType type, List<int> shape) {
  if (!type.isSupported) throw ArgumentError.value(type, 'type', 'not supported');
  if (shape.any((d) => d < 0)) throw ArgumentError.value(shape, 'shape', 'dimensions must not be negative');
}

Pointer<Int64> _nativeShape(List<int> shape, Arena arena) {
  final native = arena<Int64>(shape.isEmpty ? 1 : shape.length);
  for (var d = 0; d < shape.length; d++) {
    native[d] = shape[d];
  }
  return native;
}

/// Checks [bound] against the model's [infos] and says what is wrong, naming
/// the input or output.
void _checkBound(String kind, Map<String, NativeTensor> bound, List<TensorInfo> infos) {
  for (final MapEntry(key: name, value: tensor) in bound.entries) {
    final info = infos.where((i) => i.name == name).firstOrNull;
    if (info == null) {
      throw ArgumentError(
        'the model has no $kind named $name (it has ${infos.map((i) => i.name).join(', ')})',
      );
    }
    if (tensor.isClosed) throw ArgumentError('the tensor for $kind $name is closed');
    if (info.type != tensor.type) {
      throw ArgumentError(
        '$kind $name is ${info.type?.name ?? 'not a tensor'}, the tensor is ${tensor.type.name}',
      );
    }
    final fits =
        info.shape.length == tensor.shape.length &&
        Iterable.generate(
          info.shape.length,
        ).every((d) => info.shape[d] < 0 || info.shape[d] == tensor.shape[d]);
    if (!fits) throw ArgumentError('$kind $name has shape ${info.shape}, the tensor has ${tensor.shape}');
  }
}
