import 'bindings.g.dart' as bindings;

/// An error reported by ONNX Runtime (an `OrtStatus`), with its message.
final class OrtException implements Exception {
  OrtException(this.code, this.message);

  /// The `OrtErrorCode` value, such as 2 for `ORT_INVALID_ARGUMENT`.
  final int code;
  final String message;

  /// The name of [code], such as `INVALID_ARGUMENT`.
  String get codeName {
    for (final value in bindings.OrtErrorCode.values) {
      if (value.value == code) return value.name.replaceFirst('ORT_', '');
    }
    return 'code $code';
  }

  @override
  String toString() => 'OrtException($codeName): $message';
}

/// The ONNX Runtime library could not be found or used.
final class OrtLoadException implements Exception {
  OrtLoadException(this.message);

  final String message;

  @override
  String toString() => 'OrtLoadException: $message';
}
