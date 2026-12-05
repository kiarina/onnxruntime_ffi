// Runs a model on the chosen execution provider and prints what it did.
//
//   dart run example/onnxruntime_ffi_example.dart [cpu|directml|coreml] [model.onnx]
//
// Without a model it runs a built-in one (c = a + b). With a model it prints
// the inputs and outputs, then runs it once on zeros (free dimensions as 1).
import 'dart:convert';
import 'dart:typed_data';

import 'package:onnxruntime_ffi/onnxruntime_ffi.dart';

// A 126-byte ONNX model: c = a + b, both float32 [batch, 3].
const _addModel =
    'CAgSD29ubnhydW50aW1lX2ZmaTpjCg4KAWEKAWISAWMiA0FkZBIDYWRkWhgKAWESEwoRCAESDQoHEgViYXRjaAoCCANaGAoBYhIT'
    'ChEIARINCgcSBWJhdGNoCgIIA2IYCgFjEhMKEQgBEg0KBxIFYmF0Y2gKAggDQgQKABAR';

void main(List<String> args) {
  final provider = switch (args.firstOrNull ?? 'cpu') {
    'cpu' => ExecutionProvider.cpu,
    'directml' => const ExecutionProvider.directML(),
    'coreml' => const ExecutionProvider.coreML(),
    final other => throw ArgumentError('unknown provider $other (cpu, directml, coreml)'),
  };
  final modelPath = args.elementAtOrNull(1);

  final ort = OnnxRuntime();
  print(
    'ONNX Runtime ${ort.version} (C API ${ort.apiVersion}), providers: ${ort.availableProviders.join(', ')}',
  );

  final options = SessionOptions(providers: [provider]);
  final watch = Stopwatch()..start();
  final session = modelPath == null
      ? ort.createSessionFromBytes(base64.decode(_addModel), options)
      : ort.createSession(modelPath, options);
  print('loaded on $provider in ${watch.elapsedMilliseconds} ms');
  for (final input in session.inputs) {
    print('  input  $input');
  }
  for (final output in session.outputs) {
    print('  output $output');
  }

  final inputs = modelPath == null
      ? {
          'a': Tensor.float32([1, 2, 3, 4, 5, 6], [2, 3]),
          'b': Tensor.float32([10, 20, 30, 40, 50, 60], [2, 3]),
        }
      : {for (final input in session.inputs) input.name: _zeros(input)};
  watch.reset();
  final outputs = session.run(inputs);
  print('ran in ${watch.elapsedMicroseconds / 1000} ms');
  for (final MapEntry(:key, :value) in outputs.entries) {
    final preview = value.data is List ? (value.data as List).take(8).toList() : value.data;
    print('  $key ${value.type.name}${value.shape}: $preview');
  }

  session.close();
  ort.close();
}

Tensor _zeros(TensorInfo info) {
  final type = info.type;
  if (type == null || !type.isSupported) throw UnsupportedError('input ${info.name} is not a plain tensor');
  final shape = [for (final d in info.shape) d < 0 ? 1 : d];
  final count = shape.fold(1, (a, b) => a * b);
  return Tensor(type, Uint8List(count * type.byteSize).buffer.asTypedListFor(type, count), shape);
}

extension on ByteBuffer {
  TypedData asTypedListFor(TensorElementType type, int count) => switch (type.byteSize) {
    1 => asUint8List(),
    2 => asUint16List(),
    4 => type == TensorElementType.float32 ? asFloat32List() : asInt32List(),
    _ => type == TensorElementType.float64 ? asFloat64List() : asInt64List(),
  };
}
