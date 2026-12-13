import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:onnxruntime_ffi/onnxruntime_ffi.dart';
import 'package:test/test.dart';

String model(String name) => 'test/models/$name.onnx';

void closeAll(List<NativeTensor> tensors) {
  for (final t in tensors) {
    t.close();
  }
}

void main() {
  late OnnxRuntime ort;

  setUpAll(() => ort = OnnxRuntime());
  tearDownAll(() => ort.close());

  group('NativeTensor', () {
    test('writes through data and reads back', () {
      final t = ort.allocateTensor(TensorElementType.float32, [2, 3]);
      addTearDown(t.close);
      expect(t.shape, [2, 3]);
      expect(t.length, 6);
      expect(t.lengthInBytes, 24);
      expect(t.data, isA<Float32List>());
      t.asFloat32List().setAll(0, [1, 2, 3, 4, 5, 6]);
      expect(t.data, [1, 2, 3, 4, 5, 6]);
      expect(identical(t.data, t.data), isTrue, reason: 'one view, not a new list per call');
      expect(() => t.asInt32List(), throwsStateError);
    });

    test('views match the element type', () {
      final cases = {
        TensorElementType.float64: isA<Float64List>(),
        TensorElementType.int64: isA<Int64List>(),
        TensorElementType.int32: isA<Int32List>(),
        TensorElementType.uint8: isA<Uint8List>(),
        TensorElementType.boolean: isA<Uint8List>(),
        TensorElementType.float16: isA<Uint16List>(),
        TensorElementType.int8: isA<Int8List>(),
      };
      for (final MapEntry(key: type, value: matcher) in cases.entries) {
        final t = ort.allocateTensor(type, [4]);
        expect(t.data, matcher, reason: type.name);
        expect(t.data.lengthInBytes, 4 * type.byteSize);
        t.close();
      }
    });

    test('toTensor copies', () {
      final t = ort.allocateTensor(TensorElementType.int64, [3]);
      addTearDown(t.close);
      t.asInt64List().setAll(0, [1, -2, 1 << 40]);
      final copy = t.toTensor();
      t.asInt64List()[0] = 99;
      expect(copy.asInt64List(), [1, -2, 1 << 40]);
      expect(copy.shape, [3]);
      expect(copy.type, TensorElementType.int64);
    });

    test('an empty tensor', () {
      final t = ort.allocateTensor(TensorElementType.float32, [0, 3]);
      addTearDown(t.close);
      expect(t.length, 0);
      expect(t.asFloat32List(), isEmpty);
      expect(t.toTensor().shape, [0, 3]);
    });

    test('close is idempotent and use after close throws', () {
      final t = ort.allocateTensor(TensorElementType.uint8, [8])..close();
      expect(t.isClosed, isTrue);
      t.close();
      expect(() => t.data, throwsStateError);
      expect(() => t.pointer, throwsStateError);
      expect(() => t.asUint8List(), throwsStateError);
      expect(() => t.toTensor(), throwsStateError);
    });

    test('bad arguments', () {
      expect(() => ort.allocateTensor(TensorElementType.float32, [-1, 3]), throwsArgumentError);
      expect(() => ort.allocateTensor(TensorElementType.string, [1]), throwsArgumentError);
      expect(() => ort.wrapTensor(TensorElementType.float32, nullptr, [1]), throwsArgumentError);
    });

    test('wrapTensor uses memory the caller owns', () {
      final memory = calloc<Float>(3);
      addTearDown(() => calloc.free(memory));
      final t = ort.wrapTensor(TensorElementType.float32, memory.cast(), [3]);
      addTearDown(t.close);
      expect(t.pointer, memory.cast<Void>());
      memory.asTypedList(3).setAll(0, [1, 2, 3]);
      expect(t.asFloat32List(), [1, 2, 3]);
    });
  });

  group('IoBinding', () {
    test('add.onnx: matches Session.run, reusing the same buffers', () {
      final session = ort.createSession(model('add'));
      addTearDown(session.close);
      final a = session.allocateTensor(TensorElementType.float32, [2, 3]);
      final b = session.allocateTensor(TensorElementType.float32, [2, 3]);
      final c = session.allocateTensor(TensorElementType.float32, [2, 3]);
      addTearDown(() => closeAll([a, b, c]));
      final binding = session.bind(inputs: {'a': a, 'b': b}, outputs: {'c': c});
      addTearDown(binding.close);
      expect(binding.inputs.keys, ['a', 'b']);
      expect(binding.outputs.keys, ['c']);

      final view = c.asFloat32List();
      for (var round = 0; round < 5; round++) {
        final av = [for (var i = 0; i < 6; i++) (i + round) * 1.5];
        final bv = [for (var i = 0; i < 6; i++) -i * round + 0.25];
        a.asFloat32List().setAll(0, av);
        b.asFloat32List().setAll(0, bv);
        binding.run();
        final expected = session.run({
          'a': Tensor.float32(av, [2, 3]),
          'b': Tensor.float32(bv, [2, 3]),
        })['c']!;
        expect(view, expected.asFloat32List(), reason: 'round $round');
      }
    });

    test('runs repeatedly with identical results', () {
      final session = ort.createSession(model('add'));
      addTearDown(session.close);
      final a = session.allocateTensor(TensorElementType.float32, [1, 3]);
      final c = session.allocateTensor(TensorElementType.float32, [1, 3]);
      addTearDown(() => closeAll([a, c]));
      a.asFloat32List().setAll(0, [1, 2, 3]);
      // The same tensor can feed both inputs.
      final binding = session.bind(inputs: {'a': a, 'b': a}, outputs: {'c': c});
      addTearDown(binding.close);
      for (var i = 0; i < 10; i++) {
        c.asFloat32List().fillRange(0, 3, -1);
        binding.run();
        expect(c.asFloat32List(), [2, 4, 6]);
      }
    });

    test('multi.onnx: several outputs of different types, and a subset', () {
      final session = ort.createSession(model('multi'));
      addTearDown(session.close);
      final a = session.allocateTensor(TensorElementType.float32, [2, 2]);
      final b = session.allocateTensor(TensorElementType.float32, [2, 2]);
      final sum = session.allocateTensor(TensorElementType.float32, [2, 2]);
      final product = session.allocateTensor(TensorElementType.float32, [2, 2]);
      final count = session.allocateTensor(TensorElementType.int32, [2, 2]);
      final half = session.allocateTensor(TensorElementType.float16, [2, 2]);
      addTearDown(() => closeAll([a, b, sum, product, count, half]));
      a.asFloat32List().setAll(0, [1, 2, 3, 4]);
      b.asFloat32List().setAll(0, [0.5, 0.5, 2, 2]);

      final all = session.bind(
        inputs: {'a': a, 'b': b},
        outputs: {'sum': sum, 'product': product, 'count': count, 'half': half},
      );
      addTearDown(all.close);
      all.run();
      expect(sum.asFloat32List(), [1.5, 2.5, 5, 6]);
      expect(product.asFloat32List(), [0.5, 1, 6, 8]);
      expect(count.asInt32List(), [1, 2, 5, 6]);
      expect(half.toTensor().float16ToDoubles(), [0.5, 1, 6, 8]);

      final other = session.allocateTensor(TensorElementType.float32, [2, 2]);
      addTearDown(other.close);
      final some = session.bind(inputs: {'a': a, 'b': b}, outputs: {'product': other});
      addTearDown(some.close);
      some.run();
      expect(other.asFloat32List(), [0.5, 1, 6, 8]);
    });

    test('bool output', () {
      final session = ort.createSession(model('greater'));
      addTearDown(session.close);
      final x = session.allocateTensor(TensorElementType.float32, [5]);
      final positive = session.allocateTensor(TensorElementType.boolean, [5]);
      addTearDown(() => closeAll([x, positive]));
      final binding = session.bind(inputs: {'x': x}, outputs: {'positive': positive});
      addTearDown(binding.close);
      x.asFloat32List().setAll(0, [-1, 0, 2, 3.5, -0.1]);
      binding.run();
      expect(positive.toTensor().asBoolList(), [false, false, true, true, false]);
    });

    test('wrapped caller memory as input and output', () {
      final session = ort.createSession(model('add'));
      addTearDown(session.close);
      final memory = calloc<Float>(9);
      addTearDown(() => calloc.free(memory));
      final a = ort.wrapTensor(TensorElementType.float32, memory.cast(), [1, 3]);
      final b = ort.wrapTensor(TensorElementType.float32, (memory + 3).cast(), [1, 3]);
      final c = ort.wrapTensor(TensorElementType.float32, (memory + 6).cast(), [1, 3]);
      addTearDown(() => closeAll([a, b, c]));
      final binding = session.bind(inputs: {'a': a, 'b': b}, outputs: {'c': c});
      addTearDown(binding.close);
      memory.asTypedList(6).setAll(0, [1, 2, 3, 10, 20, 30]);
      binding.run();
      expect(memory.asTypedList(9).sublist(6), [11, 22, 33]);
    });

    test('validation names the input or output', () {
      final session = ort.createSession(model('add'));
      addTearDown(session.close);
      final f23 = session.allocateTensor(TensorElementType.float32, [2, 3]);
      final f22 = session.allocateTensor(TensorElementType.float32, [2, 2]);
      final f3 = session.allocateTensor(TensorElementType.float32, [3]);
      final i23 = session.allocateTensor(TensorElementType.int32, [2, 3]);
      addTearDown(() => closeAll([f23, f22, f3, i23]));

      Matcher error(Matcher text) =>
          throwsA(isA<ArgumentError>().having((e) => '${e.message}', 'message', text));
      expect(
        () => session.bind(inputs: {'a': f23, 'b': f23, 'x': f23}, outputs: {'c': f23}),
        error(contains('no input named x')),
      );
      expect(
        () => session.bind(inputs: {'a': f23, 'b': f23}, outputs: {'d': f23}),
        error(contains('no output named d')),
      );
      expect(
        () => session.bind(inputs: {'a': f23, 'b': i23}, outputs: {'c': f23}),
        error(allOf(contains('input b is float32'), contains('int32'))),
      );
      expect(
        () => session.bind(inputs: {'a': f22, 'b': f23}, outputs: {'c': f23}),
        error(contains('input a has shape [-1, 3]')),
      );
      expect(
        () => session.bind(inputs: {'a': f3, 'b': f23}, outputs: {'c': f23}),
        error(contains('input a has shape')),
      );
      expect(
        () => session.bind(inputs: {'a': f23}, outputs: {'c': f23}),
        error(contains('inputs b are not bound')),
      );
      expect(() => session.bind(inputs: {'a': f23, 'b': f23}, outputs: {}), error(contains('at least one')));
    });

    test('an output of the wrong size for the inputs is an OrtException at run', () {
      final session = ort.createSession(model('add'));
      addTearDown(session.close);
      final ab = session.allocateTensor(TensorElementType.float32, [2, 3]);
      final c = session.allocateTensor(TensorElementType.float32, [1, 3]);
      addTearDown(() => closeAll([ab, c]));
      final binding = session.bind(inputs: {'a': ab, 'b': ab}, outputs: {'c': c});
      addTearDown(binding.close);
      expect(binding.run, throwsA(isA<OrtException>()));
    });

    test('use after close throws, and closing the session closes its bindings', () {
      final session = ort.createSession(model('add'));
      final a = session.allocateTensor(TensorElementType.float32, [1, 3]);
      final c = session.allocateTensor(TensorElementType.float32, [1, 3]);
      addTearDown(() => closeAll([a, c]));

      final binding = session.bind(inputs: {'a': a, 'b': a}, outputs: {'c': c})..close();
      expect(binding.isClosed, isTrue);
      expect(binding.run, throwsStateError);
      binding.close(); // twice is fine

      final other = session.bind(inputs: {'a': a, 'b': a}, outputs: {'c': c});
      session.close();
      expect(other.isClosed, isTrue);
      expect(other.run, throwsStateError);
      expect(() => session.bind(inputs: {'a': a, 'b': a}, outputs: {'c': c}), throwsStateError);
    });

    test('a closed tensor cannot be bound or run', () {
      final session = ort.createSession(model('add'));
      addTearDown(session.close);
      final a = session.allocateTensor(TensorElementType.float32, [1, 3]);
      final c = session.allocateTensor(TensorElementType.float32, [1, 3]);
      addTearDown(a.close);
      final binding = session.bind(inputs: {'a': a, 'b': a}, outputs: {'c': c});
      addTearDown(binding.close);
      c.close();
      expect(binding.run, throwsA(isA<StateError>().having((e) => e.message, 'message', contains('c'))));
      expect(() => session.bind(inputs: {'a': a, 'b': a}, outputs: {'c': c}), throwsArgumentError);
    });

    test('many runs do not grow memory', () {
      final session = ort.createSession(model('add'));
      addTearDown(session.close);
      final a = session.allocateTensor(TensorElementType.float32, [4096, 3]);
      final b = session.allocateTensor(TensorElementType.float32, [4096, 3]);
      final c = session.allocateTensor(TensorElementType.float32, [4096, 3]);
      addTearDown(() => closeAll([a, b, c]));
      final binding = session.bind(inputs: {'a': a, 'b': b}, outputs: {'c': c});
      addTearDown(binding.close);
      for (var i = 0; i < 200; i++) {
        binding.run();
      }
      final before = ProcessInfo.currentRss;
      for (var i = 0; i < 5000; i++) {
        a.asFloat32List()[0] = i.toDouble();
        binding.run();
      }
      expect(c.asFloat32List()[0], 4999);
      final grown = ProcessInfo.currentRss - before;
      expect(grown, lessThan(16 << 20), reason: 'RSS grew by $grown bytes');
    });

    test('many allocated and dropped tensors and bindings are released', () {
      final session = ort.createSession(model('add'));
      addTearDown(session.close);
      void churn(int n) {
        for (var i = 0; i < n; i++) {
          final a = session.allocateTensor(TensorElementType.float32, [4096, 3]);
          final c = session.allocateTensor(TensorElementType.float32, [4096, 3]);
          session.bind(inputs: {'a': a, 'b': a}, outputs: {'c': c})
            ..run()
            ..close();
          a.close();
          c.close();
        }
      }

      churn(200);
      final before = ProcessInfo.currentRss;
      churn(2000);
      final grown = ProcessInfo.currentRss - before;
      // 2000 rounds allocate 2000 * 2 * 48 KiB; a leak of either would show.
      expect(grown, lessThan(32 << 20), reason: 'RSS grew by $grown bytes');
    });

    test('Core ML gives the same results as the CPU (macOS)', () {
      if (!ort.availableProviders.contains('CoreMLExecutionProvider')) {
        markTestSkipped('no CoreML provider in this build');
        return;
      }
      final session = ort.createSession(
        model('multi'),
        const SessionOptions(providers: [ExecutionProvider.coreML()]),
      );
      addTearDown(session.close);
      final a = session.allocateTensor(TensorElementType.float32, [2, 2]);
      final b = session.allocateTensor(TensorElementType.float32, [2, 2]);
      final sum = session.allocateTensor(TensorElementType.float32, [2, 2]);
      final product = session.allocateTensor(TensorElementType.float32, [2, 2]);
      addTearDown(() => closeAll([a, b, sum, product]));
      final binding = session.bind(inputs: {'a': a, 'b': b}, outputs: {'sum': sum, 'product': product});
      addTearDown(binding.close);
      for (var round = 0; round < 3; round++) {
        final av = <double>[1.0 + round, 2, 3, 4];
        final bv = <double>[0.5, 0.5 * round, 2, 2];
        a.asFloat32List().setAll(0, av);
        b.asFloat32List().setAll(0, bv);
        binding.run();
        final expected = session.run({
          'a': Tensor.float32(av, [2, 2]),
          'b': Tensor.float32(bv, [2, 2]),
        });
        for (final (name, tensor) in [('sum', sum), ('product', product)]) {
          final want = expected[name]!.asFloat32List();
          final got = tensor.asFloat32List();
          for (var i = 0; i < want.length; i++) {
            expect(got[i], closeTo(want[i], 1e-3), reason: '$name[$i], round $round');
          }
        }
      }
    });
  });
}
