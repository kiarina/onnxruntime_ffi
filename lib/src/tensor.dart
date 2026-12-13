import 'dart:typed_data';

/// The element types of a tensor, with their ONNX values.
enum TensorElementType {
  float32(1, 4),
  uint8(2, 1),
  int8(3, 1),
  uint16(4, 2),
  int16(5, 2),
  int32(6, 4),
  int64(7, 8),
  string(8, 0),

  /// One byte per element, 0 or 1.
  boolean(9, 1),

  /// IEEE 754 half precision, as raw 16-bit patterns.
  float16(10, 2),
  float64(11, 8),
  uint32(12, 4),
  uint64(13, 8),
  complex64(14, 8),
  complex128(15, 16),
  bfloat16(16, 2);

  const TensorElementType(this.onnxValue, this.byteSize);

  /// The `ONNXTensorElementDataType` value.
  final int onnxValue;

  /// Bytes per element; 0 for strings.
  final int byteSize;

  /// The type for an `ONNXTensorElementDataType` value, or null if this
  /// package does not know it (such as the 8-bit and 4-bit float types).
  static TensorElementType? fromOnnx(int value) {
    for (final type in values) {
      if (type.onnxValue == value) return type;
    }
    return null;
  }

  /// Whether [Tensor] can carry this type (all but strings and complex).
  bool get isSupported => this != string && this != complex64 && this != complex128;
}

/// A dense tensor in Dart memory: an element type, a shape and the data.
///
/// Inputs are copied into ONNX Runtime when a session runs, and outputs are
/// copied out, so a [Tensor] never points into native memory.
/// To reuse buffers in native memory across runs instead, see `NativeTensor`
/// and `Session.bind`.
final class Tensor {
  /// A tensor of [type] whose [data] holds the elements in row-major order.
  /// [data]'s element size must match [type] (for example a [Float32List]
  /// for [TensorElementType.float32], a [Uint8List] for
  /// [TensorElementType.boolean]).
  Tensor(this.type, this.data, List<int> shape) : shape = List.unmodifiable(shape) {
    if (!type.isSupported) throw ArgumentError.value(type, 'type', 'not supported');
    if (data.elementSizeInBytes != type.byteSize) {
      throw ArgumentError('${data.runtimeType} does not hold ${type.name} elements');
    }
    if (shape.any((d) => d < 0)) throw ArgumentError.value(shape, 'shape', 'dimensions must not be negative');
    final count = shape.fold(1, (a, b) => a * b);
    if (count != data.lengthInBytes ~/ type.byteSize) {
      throw ArgumentError(
        'shape $shape needs $count elements, data has ${data.lengthInBytes ~/ type.byteSize}',
      );
    }
  }

  Tensor.float32(List<double> data, List<int> shape)
    : this(TensorElementType.float32, data is Float32List ? data : Float32List.fromList(data), shape);

  Tensor.float64(List<double> data, List<int> shape)
    : this(TensorElementType.float64, data is Float64List ? data : Float64List.fromList(data), shape);

  Tensor.int64(List<int> data, List<int> shape)
    : this(TensorElementType.int64, data is Int64List ? data : Int64List.fromList(data), shape);

  Tensor.int32(List<int> data, List<int> shape)
    : this(TensorElementType.int32, data is Int32List ? data : Int32List.fromList(data), shape);

  Tensor.int8(List<int> data, List<int> shape)
    : this(TensorElementType.int8, data is Int8List ? data : Int8List.fromList(data), shape);

  Tensor.uint8(List<int> data, List<int> shape)
    : this(TensorElementType.uint8, data is Uint8List ? data : Uint8List.fromList(data), shape);

  Tensor.boolean(List<bool> data, List<int> shape)
    : this(TensorElementType.boolean, Uint8List.fromList([for (final b in data) b ? 1 : 0]), shape);

  /// A float16 tensor from raw half-precision bit patterns.
  Tensor.float16Bits(Uint16List bits, List<int> shape) : this(TensorElementType.float16, bits, shape);

  /// A float16 tensor from doubles, rounded to the nearest half.
  Tensor.float16(List<double> data, List<int> shape)
    : this(TensorElementType.float16, Uint16List.fromList([for (final v in data) doubleToHalf(v)]), shape);

  final TensorElementType type;
  final List<int> shape;

  /// The elements in row-major order, as the typed list for [type].
  final TypedData data;

  int get length => data.lengthInBytes ~/ type.byteSize;

  Float32List asFloat32List() => _as(TensorElementType.float32);
  Float64List asFloat64List() => _as(TensorElementType.float64);
  Int64List asInt64List() => _as(TensorElementType.int64);
  Int32List asInt32List() => _as(TensorElementType.int32);
  Uint8List asUint8List() => _as(TensorElementType.uint8);

  /// The elements of a bool tensor.
  List<bool> asBoolList() => [for (final b in _as<Uint8List>(TensorElementType.boolean)) b != 0];

  /// The raw bit patterns of a float16 tensor.
  Uint16List asFloat16Bits() => _as(TensorElementType.float16);

  /// The elements of a float16 tensor as doubles.
  List<double> float16ToDoubles() => [for (final h in asFloat16Bits()) halfToDouble(h)];

  T _as<T extends TypedData>(TensorElementType expected) {
    if (type != expected) throw StateError('this is a ${type.name} tensor, not ${expected.name}');
    return data as T;
  }

  @override
  String toString() => 'Tensor(${type.name}, $shape)';
}

/// Converts an IEEE 754 half-precision bit pattern to a double.
double halfToDouble(int h) {
  final sign = (h & 0x8000) != 0 ? -1.0 : 1.0;
  final exponent = (h >> 10) & 0x1f;
  final mantissa = h & 0x3ff;
  if (exponent == 0) return sign * mantissa * 5.960464477539063e-8; // 2^-24
  if (exponent == 31) return mantissa == 0 ? sign * double.infinity : double.nan;
  return sign * (1 + mantissa / 1024) * _pow2(exponent - 15);
}

/// Converts a double to the nearest IEEE 754 half-precision bit pattern
/// (round half to even).
int doubleToHalf(double value) {
  final bits = (ByteData(4)..setFloat32(0, value)).getUint32(0);
  final sign = (bits >> 16) & 0x8000;
  final exponent = (bits >> 23) & 0xff;
  var mantissa = bits & 0x7fffff;
  if (exponent == 0xff) return sign | 0x7c00 | (mantissa != 0 ? 0x200 : 0);
  final e = exponent - 127 + 15;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mantissa |= 0x800000;
    final shift = 14 - e;
    var half = mantissa >> shift;
    final rest = mantissa & ((1 << shift) - 1);
    final halfway = 1 << (shift - 1);
    if (rest > halfway || (rest == halfway && (half & 1) == 1)) half++;
    return sign | half;
  }
  var half = (e << 10) | (mantissa >> 13);
  final rest = mantissa & 0x1fff;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1) == 1)) half++;
  return sign | half;
}

double _pow2(int e) {
  var r = 1.0;
  if (e >= 0) {
    for (var i = 0; i < e; i++) {
      r *= 2;
    }
  } else {
    for (var i = 0; i < -e; i++) {
      r /= 2;
    }
  }
  return r;
}
