import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

/// The number of physical performance cores on a hybrid CPU (such as Intel's
/// 12th generation and later, with P-cores and E-cores), or null if the CPU
/// is not hybrid, the platform is not supported, or the count is unknown.
///
/// ONNX Runtime's default intra-op thread count spreads work over every
/// physical core, and on a hybrid CPU the slow E-cores can hold back each
/// operator. Passing this as [SessionOptions.intraOpThreads] keeps the work
/// on the P-cores. The package does not do that on its own; measure your
/// model.
///
/// Windows: `GetLogicalProcessorInformationEx`, counting the cores of the
/// highest efficiency class. Linux: the cores listed in
/// `/sys/devices/cpu_core/cpus` when `/sys/devices/cpu_atom` also exists.
/// macOS and others: null.
int? performanceCoreCount() {
  try {
    if (Platform.isWindows) return _windows();
    if (Platform.isLinux) return _linux();
  } catch (_) {
    // Unknown is null.
  }
  return null;
}

typedef _GetInfoNative = Int32 Function(Int32 relationship, Pointer<Uint8> buffer, Pointer<Uint32> length);
typedef _GetInfo = int Function(int relationship, Pointer<Uint8> buffer, Pointer<Uint32> length);

const _relationProcessorCore = 0;

int? _windows() {
  final getInfo = DynamicLibrary.open(
    'kernel32.dll',
  ).lookupFunction<_GetInfoNative, _GetInfo>('GetLogicalProcessorInformationEx');
  return using((arena) {
    final length = arena<Uint32>();
    getInfo(_relationProcessorCore, nullptr, length); // fails with the size needed
    if (length.value == 0) return null;
    final buffer = arena<Uint8>(length.value);
    if (getInfo(_relationProcessorCore, buffer, length) == 0) return null;
    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship (4 bytes), Size
    // (4 bytes), then PROCESSOR_RELATIONSHIP: Flags (1 byte), EfficiencyClass.
    final bytes = buffer.asTypedList(length.value);
    final classes = <int>[];
    var offset = 0;
    while (offset + 10 <= bytes.length) {
      final size = ByteData.sublistView(bytes).getUint32(offset + 4, Endian.little);
      if (size == 0) break;
      classes.add(bytes[offset + 9]);
      offset += size;
    }
    return _countHighest(classes);
  });
}

int? _linux() {
  if (!Directory('/sys/devices/cpu_atom').existsSync()) return null;
  final list = File('/sys/devices/cpu_core/cpus');
  if (!list.existsSync()) return null;
  final cores = <String>{};
  for (final cpu in _parseCpuList(list.readAsStringSync())) {
    final topology = '/sys/devices/system/cpu/cpu$cpu/topology';
    final core = File('$topology/core_id').readAsStringSync().trim();
    final package = File('$topology/physical_package_id').readAsStringSync().trim();
    cores.add('$package:$core'); // SMT siblings share a core
  }
  return cores.isEmpty ? null : cores.length;
}

/// Parses a Linux CPU list such as `0-15,20`.
Iterable<int> _parseCpuList(String text) sync* {
  for (final part in text.trim().split(',')) {
    if (part.isEmpty) continue;
    final range = part.split('-').map(int.parse).toList();
    for (var i = range.first; i <= range.last; i++) {
      yield i;
    }
  }
}

int? _countHighest(List<int> classes) {
  if (classes.isEmpty) return null;
  final highest = classes.reduce((a, b) => a > b ? a : b);
  final lowest = classes.reduce((a, b) => a < b ? a : b);
  if (highest == lowest) return null;
  return classes.where((c) => c == highest).length;
}
