# onnxruntime_ffi

[ONNX Runtime](https://onnxruntime.ai) for Dart **without Flutter**, through `dart:ffi`. It works in `dart run`,
`dart test` and executables made with `dart build cli`, and in Flutter apps on desktop too.

- **Pick the execution provider:** CPU, DirectML on Windows (any Direct3D 12 GPU), Core ML on macOS, or any other
  provider your ONNX Runtime library has, by name.
- **No setup:** the build hook downloads the official ONNX Runtime binaries from Microsoft's NuGet packages and checks
  them against SHA-256 values pinned in the source. Or bring your own library.
- **Old and new libraries:** the C API version is negotiated at run time, so the DirectML build (which stopped at
  1.24) and the current CPU build (1.32) both work with the same bindings.
- **Small API:** load a model, read its inputs and outputs, run it on named tensors, get typed tensors back.

## Status

0.1.1. Checked on:

| Platform | Library bundled by default | Tests | Execution providers checked |
|---|---|---|---|
| macOS 27 (arm64) | CPU build 1.32.0 | ✓ | CPU, Core ML |
| Windows 11 (x64, NVIDIA RTX 3080 Ti) | DirectML build 1.24.4 + DirectML 1.15.4 | ✓ | CPU, DirectML |
| Linux x64, macOS arm64, Windows x64 (GitHub Actions runners) | as above | ✓ | CPU (DirectML is skipped: no GPU) |

Linux arm64 and Windows arm64 binaries are pinned but not tested yet. macOS x64 has no official binary in 1.32; use
your own library there. Android and iOS are not covered.

## Install

```sh
dart pub add onnxruntime_ffi
```

Requires Dart 3.10 or later. The first build downloads 13–30 MB (compressed) from nuget.org and caches it in
`.dart_tool/`.

## Usage

```dart
import 'package:onnxruntime_ffi/onnxruntime_ffi.dart';

final ort = OnnxRuntime(); // the library bundled by the build hook
print('ONNX Runtime ${ort.version}: ${ort.availableProviders}');

final session = ort.createSession('model.onnx');
for (final input in session.inputs) {
  print(input); // e.g. "x: float32 [-1, 3]" (-1 is a free dimension)
}

final outputs = session.run({
  'x': Tensor.float32([1, 2, 3, 4, 5, 6], [2, 3]),
  'mask': Tensor.boolean([true, false], [2]),
});
final y = outputs['y']!;
print('${y.shape} ${y.asFloat32List()}');

session.close();
ort.close();
```

- `run` takes inputs by name and returns all outputs, or the ones in `outputNames:`.
- Tensors hold Dart typed data: `Tensor.float32`, `float64`, `float16` (from doubles, or `float16Bits` from raw bits),
  `int64`, `int32`, `int8`, `uint8` and `boolean`, or `Tensor(type, typedData, shape)` for the rest. Read them back with
  `asFloat32List()`, `asInt64List()`, `asBoolList()` (bool tensors are one byte per element), `float16ToDoubles()` and
  so on. Inputs are copied into ONNX Runtime and outputs are copied out, so nothing points into native memory (see
  [Reusing native buffers](#reusing-native-buffers) for the opt-in alternative).
- Errors from ONNX Runtime are `OrtException`s carrying its error code and message.
- `close()` releases a session. A session you forget is released when it is garbage collected. `ort.close()` closes the
  sessions that are still open.
- `run` is synchronous: it blocks the isolate for as long as the model runs.

[example/onnxruntime_ffi_example.dart](example/onnxruntime_ffi_example.dart) is a complete program.

## Reusing native buffers

For a model you run again and again on inputs of the same shape (every camera frame, say), you can skip the per-run
allocation and copies of `run`: allocate the tensors once in native memory and bind them to the session (ONNX
Runtime's IO binding). This is opt-in; `run` and `Tensor` work as before.

```dart
final input = session.allocateTensor(TensorElementType.uint8, [1, 1, 736, 1312]);
final output = session.allocateTensor(TensorElementType.uint8, [1, 1, 736, 1312]);
final binding = session.bind(inputs: {'gray': input}, outputs: {'probability': output});

// every frame:
fillPixels(input.asUint8List()); // write straight into the input's native memory
binding.run();                   // no allocation, no copies
postprocess(output.asUint8List()); // read straight from the output's native memory

binding.close();
input.close();
output.close();
```

- A `NativeTensor`'s `data` (and `asFloat32List()` and so on) is a view of native memory, not a copy. Don't use it
  after `close()`, and keep the tensor (or its binding) alive while you use its views. A bound output is overwritten by
  the next run; `toTensor()` copies it into an ordinary `Tensor` when you need to keep it or send it to another
  isolate.
- `bind` checks names, element types and shapes (a free dimension takes the tensor's size), and needs every input but
  any subset of the outputs. The output tensors must have the shapes the model produces for those inputs.
- `ort.wrapTensor(type, pointer, shape)` makes a tensor over native memory you own (from another native library, for
  example), without copying. Keep that memory alive until the tensor and its bindings are closed.
- `binding.close()` releases the binding but not its tensors. Closing the session closes its bindings. Tensors and
  bindings you forget are released when they are garbage collected.

## Choosing an execution provider

```dart
final session = ort.createSession(
  'model.onnx',
  const SessionOptions(
    providers: [ExecutionProvider.directML()], // tried in order; the CPU takes what they cannot
    intraOpThreads: 4,
    graphOptimization: GraphOptimization.all,
  ),
);
```

| Provider | Where | Notes |
|---|---|---|
| `ExecutionProvider.cpu` (or nothing) | everywhere | The default. |
| `ExecutionProvider.directML(deviceId: 0)` | Windows | Needs the DirectML build, which the hook bundles on Windows by default. The package turns off memory patterns and parallel execution for you, as DirectML requires. |
| `ExecutionProvider.coreML(computeUnits: ..., cacheDirectory: ...)` | macOS | Converts the model on first load. |
| `ExecutionProvider.named('XNNPACK', options: {...})` | any | Any provider compiled into your library, through `SessionOptionsAppendExecutionProvider`. |

What we measured, for one workload: the [ARDY Mini](https://huggingface.co/intsuc/Llama-3-ARDY-Mini-Core40-Browser)
text-to-motion model (fp32), one "window" = 10 runs of a 590 MB denoiser + 1 decoder run. Details and the Python
comparison are in the [lab](https://github.com/kiarina/labs/tree/main/2026/12/05/ardy-mini-native-onnx).

| Machine | Provider | One window |
|---|---|---|
| Mac Studio M4 Max | CPU | 115–126 ms (0.3 s to load) |
| Mac Studio M4 Max | Core ML | about 100 ms, but **110–178 s** to convert the model on first load |
| Core i9-12900K | CPU | 0.7–1.0 s (0.39–0.43 s with 8 threads, see below) |
| RTX 3080 Ti | DirectML | 0.05 s |

Run through this package, the same graphs took 115–126 ms per window on the Mac CPU and 0.9–1.0 s on the Windows CPU
(both 1.32.0), and on DirectML matched Python's `onnxruntime-directml` 1.24.4 run side by side on the same machine.

So on Apple silicon the CPU is the better default (Core ML is barely faster and its first load is very slow), and on
Windows DirectML pays off. Measure your own model: this is one workload.

The Windows CPU numbers are from a program in the interactive desktop session. Run over plain SSH, the same program was
about 5 times slower.

## Choosing threads

ONNX Runtime's default intra-op thread count uses every physical core. On a hybrid CPU (performance and efficiency
cores, such as Intel's 12th generation and later) the efficiency cores can hold the work back. `performanceCoreCount()`
returns the number of physical performance cores (Windows, and Linux on Intel hybrid CPUs), or null when the CPU is not
hybrid or the platform is not covered (macOS), so you can pass it on:

```dart
final session = ort.createSession(
  'model.onnx',
  SessionOptions(intraOpThreads: performanceCoreCount()), // null keeps ONNX Runtime's default
);
```

The package never changes the thread count by itself. For the ARDY Mini workload above on a Core i9-12900K (8
performance + 8 efficiency cores), one window on the CPU took 0.94–1.06 s with the default and 0.39–0.43 s with 8
threads (`performanceCoreCount()` returns 8 there), measured with the machine otherwise idle. Measure your own model;
this is one workload ([lab](https://github.com/kiarina/labs/tree/main/2026/12/05/ardy-mini-native-onnx)). Apple
silicon ran well with the default.

## The bundled library

The build hook picks a library for the target, downloads it from nuget.org (only the one file, using HTTP range
requests), checks its SHA-256 and bundles it as a code asset:

| Target | Default | From |
|---|---|---|
| macOS arm64, Linux x64 and arm64 | CPU build 1.32.0 | `Microsoft.ML.OnnxRuntime` |
| Windows x64 and arm64 | DirectML build 1.24.4 (runs CPU and DirectML) and `DirectML.dll` 1.15.4 | `Microsoft.ML.OnnxRuntime.DirectML`, `Microsoft.AI.DirectML` |

On Windows the DirectML build is the default because it is the only official build with a GPU provider that works on
any Direct3D 12 GPU, and it runs the CPU provider too. The catch is the version: DirectML is in maintenance mode and its
ONNX Runtime build stopped at **1.24.4**, while the CPU build is at 1.32.0. A model that needs an operator or opset newer
than 1.24 supports will not load in the DirectML build; choose the CPU build then.

Choose with user-defines in your application's `pubspec.yaml`:

```yaml
hooks:
  user_defines:
    onnxruntime_ffi:
      build: cpu          # auto (default) | cpu | directml | none
```

- `auto`: DirectML build on Windows, CPU build elsewhere. `cpu`: the newest CPU build everywhere. `directml`: Windows
  only. `none`: bundle nothing; open a library yourself with `OnnxRuntime.open(path)`.
- `library: path/to/onnxruntime.dll` bundles your own build instead (for example one with CUDA or other providers), and
  `directml_library:` its DirectML.dll. They are copied into the hook's output directory, never used in place.

You can also skip the hook's library at run time:

```dart
final ort = OnnxRuntime.open('/opt/onnxruntime/lib/libonnxruntime.so');
```

The first build needs network access to nuget.org; after that the download is cached. To build offline, use `library:`
or `build: none`.

## Updating ONNX Runtime

Maintainers: `hook_src/binaries.dart` pins the packages, files and SHA-256 values. Change the versions, run
`dart run tool/pin_binaries.dart` to get the new values, and if the CPU build's version changed, put its headers in
`third_party/onnxruntime/include/` and regenerate the bindings:

```sh
cd tool/ffigen && dart pub get && dart run ffigen.dart
```

`tool/make_test_models.py` writes the test models (`uv run tool/make_test_models.py`).

## License

MIT (see [LICENSE](LICENSE)). The binaries the build hook downloads have their own licenses: ONNX Runtime is MIT, and
DirectML is under Microsoft's DirectML license terms, which allow distributing it with your Windows application. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
