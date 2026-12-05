import 'dart:io';

import 'package:onnxruntime_ffi/onnxruntime_ffi.dart';
import 'package:test/test.dart';

void main() {
  test('performanceCoreCount is null or a plausible count', () {
    final count = performanceCoreCount();
    printOnFailure('performanceCoreCount: $count of ${Platform.numberOfProcessors} logical processors');
    if (count != null) {
      expect(count, greaterThan(0));
      expect(count, lessThanOrEqualTo(Platform.numberOfProcessors));
    }
    if (Platform.isMacOS) expect(count, isNull);
  });

  test('performanceCoreCount matches ONNXRUNTIME_FFI_PERFORMANCE_CORES when given', () {
    final expected = Platform.environment['ONNXRUNTIME_FFI_PERFORMANCE_CORES'];
    if (expected == null) {
      markTestSkipped('set ONNXRUNTIME_FFI_PERFORMANCE_CORES to check a known machine');
      return;
    }
    expect(performanceCoreCount()?.toString() ?? 'null', expected);
  });
}
