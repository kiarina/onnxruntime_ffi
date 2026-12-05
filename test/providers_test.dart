import 'dart:io';

import 'package:onnxruntime_ffi/onnxruntime_ffi.dart';
import 'package:test/test.dart';

void main() {
  late OnnxRuntime ort;

  setUpAll(() => ort = OnnxRuntime());
  tearDownAll(() => ort.close());

  final inputs = {
    'a': Tensor.float32([1, 2, 3, 4, 5, 6], [2, 3]),
    'b': Tensor.float32([1, 1, 1, 1, 1, 1], [2, 3]),
  };

  test('DirectML runs a model (Windows, DirectML build)', () {
    if (!Platform.isWindows) {
      markTestSkipped('DirectML is Windows only');
      return;
    }
    if (!ort.availableProviders.contains('DmlExecutionProvider')) {
      markTestSkipped('this ONNX Runtime is the CPU build (${ort.version})');
      return;
    }
    final Session session;
    try {
      session = ort.createSession(
        'test/models/add.onnx',
        const SessionOptions(providers: [ExecutionProvider.directML()]),
      );
    } on OrtException catch (e) {
      // CI runners have no Direct3D 12 adapter.
      markTestSkipped('no DirectML device: $e');
      return;
    }
    addTearDown(session.close);
    expect(session.run(inputs)['c']!.asFloat32List(), [2, 3, 4, 5, 6, 7]);
  });

  test('asking for DirectML in a CPU build says so', () {
    if (ort.availableProviders.contains('DmlExecutionProvider')) {
      markTestSkipped('this is the DirectML build');
      return;
    }
    expect(
      () => ort.createSession(
        'test/models/add.onnx',
        const SessionOptions(providers: [ExecutionProvider.directML()]),
      ),
      throwsA(isA<OrtLoadException>()),
    );
  });

  test('CoreML runs a model (macOS)', () {
    if (!ort.availableProviders.contains('CoreMLExecutionProvider')) {
      markTestSkipped('no CoreML provider in this build');
      return;
    }
    final session = ort.createSession(
      'test/models/add.onnx',
      const SessionOptions(providers: [ExecutionProvider.coreML()]),
    );
    addTearDown(session.close);
    expect(session.run(inputs)['c']!.asFloat32List(), [2, 3, 4, 5, 6, 7]);
  });

  test('session options are applied', () {
    final session = ort.createSession(
      'test/models/add.onnx',
      const SessionOptions(
        providers: [ExecutionProvider.cpu],
        intraOpThreads: 1,
        interOpThreads: 1,
        graphOptimization: GraphOptimization.disabled,
        logLevel: LoggingLevel.error,
      ),
    );
    addTearDown(session.close);
    expect(session.run(inputs)['c']!.asFloat32List(), [2, 3, 4, 5, 6, 7]);
  });

  test('an unknown provider name is an OrtException', () {
    expect(
      () => ort.createSession(
        'test/models/add.onnx',
        const SessionOptions(providers: [ExecutionProvider.named('NoSuchProvider')]),
      ),
      throwsA(isA<OrtException>()),
    );
  });

  test('a library that is not ONNX Runtime is refused', () {
    expect(() => OnnxRuntime.open('no/such/library'), throwsA(isA<OrtLoadException>()));
  });
}
