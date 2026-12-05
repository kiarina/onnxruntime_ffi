import 'dart:io';
import 'dart:typed_data';

import 'package:onnxruntime_ffi/onnxruntime_ffi.dart';
import 'package:test/test.dart';

String model(String name) => 'test/models/$name.onnx';

void main() {
  late OnnxRuntime ort;

  setUpAll(() => ort = OnnxRuntime());
  tearDownAll(() => ort.close());

  test('loads the bundled library and negotiates the API version', () {
    final minor = int.parse(ort.version.split('.')[1]);
    expect(ort.apiVersion, lessThanOrEqualTo(minor));
    expect(ort.apiVersion, greaterThanOrEqualTo(16));
    expect(ort.availableProviders, contains('CPUExecutionProvider'));
    printOnFailure('ONNX Runtime ${ort.version}, API ${ort.apiVersion}, ${ort.availableProviders}');
  });

  test('adds float32 tensors and reports metadata', () {
    final session = ort.createSession(model('add'));
    addTearDown(session.close);
    expect(session.inputNames, ['a', 'b']);
    expect(session.outputNames, ['c']);
    final a = session.inputs.first;
    expect(a.type, TensorElementType.float32);
    expect(a.shape, [-1, 3]);
    expect(a.symbolicShape, ['batch', null]);

    final out = session.run({
      'a': Tensor.float32([1, 2, 3, 4, 5, 6], [2, 3]),
      'b': Tensor.float32(Float32List.fromList([10, 20, 30, 40, 50, 60]), [2, 3]),
    });
    expect(out.keys, ['c']);
    expect(out['c']!.shape, [2, 3]);
    expect(out['c']!.asFloat32List(), [11, 22, 33, 44, 55, 66]);
  });

  test('int64', () {
    final session = ort.createSession(model('int64_mul'));
    addTearDown(session.close);
    final y = session.run({
      'x': Tensor.int64([1, -2, 1 << 40], [3]),
    })['y']!;
    expect(y.type, TensorElementType.int64);
    expect(y.asInt64List(), [3, -6, 3 << 40]);
  });

  test('bool output is one byte per element', () {
    final session = ort.createSession(model('greater'));
    addTearDown(session.close);
    expect(session.outputs.single.type, TensorElementType.boolean);
    final positive = session.run({
      'x': Tensor.float32([-1, 0, 2, 3.5, -0.1], [5]),
    })['positive']!;
    expect(positive.data, isA<Uint8List>());
    expect(positive.asBoolList(), [false, false, true, true, false]);
  });

  test('several outputs, and a chosen subset', () {
    final session = ort.createSession(model('multi'));
    addTearDown(session.close);
    final inputs = {
      'a': Tensor.float32([1, 2, 3, 4], [2, 2]),
      'b': Tensor.float32([0.5, 0.5, 2, 2], [2, 2]),
    };
    final all = session.run(inputs);
    expect(all.keys, ['sum', 'product', 'count', 'half']);
    expect(all['sum']!.asFloat32List(), [1.5, 2.5, 5, 6]);
    expect(all['product']!.asFloat32List(), [0.5, 1, 6, 8]);
    expect(all['count']!.asInt32List(), [1, 2, 5, 6]);
    expect(all['half']!.float16ToDoubles(), [0.5, 1, 6, 8]);

    final some = session.run(inputs, outputNames: ['product']);
    expect(some.keys, ['product']);
  });

  test('float16 and int32 inputs', () {
    final session = ort.createSession(model('cast'));
    addTearDown(session.close);
    final y = session.run({
      'x': Tensor.float16([0.5, -1.25, 1000], [3]),
      'n': Tensor.int32([1, 2, 3], [3]),
    })['y']!;
    expect(y.asFloat32List(), [1.5, 0.75, 1003]);
  });

  test('a session from bytes', () {
    final session = ort.createSessionFromBytes(File(model('add')).readAsBytesSync());
    addTearDown(session.close);
    expect(session.inputNames, ['a', 'b']);
  });

  test('a wrong shape is an OrtException with ONNX Runtime\'s message', () {
    final session = ort.createSession(model('add'));
    addTearDown(session.close);
    expect(
      () => session.run({
        'a': Tensor.float32([1, 2, 3, 4], [2, 2]),
        'b': Tensor.float32([1, 2, 3, 4], [2, 2]),
      }),
      throwsA(
        isA<OrtException>()
            .having((e) => e.codeName, 'codeName', 'INVALID_ARGUMENT')
            .having((e) => e.message, 'message', contains('a')),
      ),
    );
    // The session still works afterwards.
    expect(
      session.run({
        'a': Tensor.float32([1, 2, 3], [1, 3]),
        'b': Tensor.float32([1, 1, 1], [1, 3]),
      })['c']!.asFloat32List(),
      [2, 3, 4],
    );
  });

  test('a missing model file is an OrtException', () {
    expect(() => ort.createSession(model('missing')), throwsA(isA<OrtException>()));
  });

  test('tensor data must match the shape and type', () {
    expect(() => Tensor.float32([1, 2, 3], [2, 2]), throwsArgumentError);
    expect(() => Tensor(TensorElementType.int64, Float32List(4), [4]), throwsArgumentError);
  });

  test('a closed session refuses to run', () {
    final session = ort.createSession(model('add'))..close();
    expect(session.isClosed, isTrue);
    expect(() => session.run({}), throwsStateError);
    session.close(); // twice is fine
  });

  test('many runs do not grow memory', () {
    final session = ort.createSession(model('add'));
    addTearDown(session.close);
    final inputs = {
      'a': Tensor.float32(Float32List(3 * 4096), [4096, 3]),
      'b': Tensor.float32(Float32List(3 * 4096), [4096, 3]),
    };
    for (var i = 0; i < 200; i++) {
      session.run(inputs);
    }
    final before = ProcessInfo.currentRss;
    for (var i = 0; i < 2000; i++) {
      session.run(inputs);
    }
    final grown = ProcessInfo.currentRss - before;
    // 2000 runs move 2000 * 3 * 48 KiB; a leak of any of them would show.
    expect(grown, lessThan(32 << 20), reason: 'RSS grew by $grown bytes');
  });

  test('half-precision conversion', () {
    for (final v in [0.0, 1.0, -2.5, 65504.0, 0.00006103515625, 5.960464477539063e-8]) {
      expect(halfToDouble(doubleToHalf(v)), v);
    }
    expect(halfToDouble(doubleToHalf(1e6)), double.infinity);
    expect(halfToDouble(doubleToHalf(double.nan)).isNaN, isTrue);
  });
}
