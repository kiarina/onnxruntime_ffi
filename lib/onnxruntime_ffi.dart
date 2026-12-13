/// ONNX Runtime for Dart without Flutter, through `dart:ffi`.
///
/// ```dart
/// final ort = OnnxRuntime();
/// final session = ort.createSession('model.onnx');
/// final outputs = session.run({'x': Tensor.float32([1, 2, 3], [1, 3])});
/// print(outputs['y']!.asFloat32List());
/// session.close();
/// ```
library;

export 'src/cpu.dart' show performanceCoreCount;
export 'src/errors.dart' show OrtException, OrtLoadException;
export 'src/options.dart';
export 'src/runtime.dart' show IoBinding, NativeTensor, OnnxRuntime, Session, TensorInfo;
export 'src/tensor.dart' show Tensor, TensorElementType, doubleToHalf, halfToDouble;
