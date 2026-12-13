## 0.2.0

- Opt-in native buffers for running a model again and again without allocating or copying. `Session.run` and `Tensor`
  are unchanged.
  - `NativeTensor`: a tensor in native memory, made once with `OnnxRuntime.allocateTensor` / `Session.allocateTensor`
    (ONNX Runtime's CPU allocator) or `OnnxRuntime.wrapTensor` (memory you own). `data` is a typed-list view of that
    memory; `toTensor()` copies it into Dart memory. Released by `close()` or a finalizer.
  - `Session.bind(inputs:, outputs:)` returns an `IoBinding` (ONNX Runtime's IO binding): inputs and outputs are bound
    once, and `IoBinding.run()` reads and writes the tensors in place. Names, element types and shapes are checked at
    `bind`. Closing a session closes its bindings.
  - Every function used exists since C API version 16, so the DirectML build (1.24.4) supports it too.

## 0.1.1

- `performanceCoreCount()`: the number of performance cores on a hybrid CPU (Windows, and Linux on Intel hybrid CPUs),
  for `SessionOptions.intraOpThreads`. On a Core i9-12900K it more than halved the CPU time of one measured workload.
  The default thread count is unchanged.

## 0.1.0

- `OnnxRuntime` loads the library bundled by the build hook, or one at a path, and negotiates the C API version
  (`min(ORT_API_VERSION, the library's minor version)`), so the DirectML build 1.24 and the CPU build 1.32 both work.
- Sessions from a file or bytes, with execution providers (CPU, DirectML, Core ML, or any by name), intra- and
  inter-op threads, graph optimization level and logging level. Input and output metadata (names, element types,
  shapes, symbolic dimensions).
- `Session.run` with named tensors: float32, float64, float16, int8, uint8, int16, uint16, int32, uint32, int64, uint64
  and bool. Outputs are copied into Dart memory. Errors are `OrtException`s with ONNX Runtime's message.
- Build hook: downloads ONNX Runtime 1.32.0 (CPU) for macOS arm64, Linux x64 and arm64, and Windows x64 and arm64, or
  the DirectML build 1.24.4 with DirectML 1.15.4 on Windows, from nuget.org, verified against pinned SHA-256.
  User-defines choose the build or bundle a library of your own.
- Bindings generated with ffigen 23 from the ONNX Runtime 1.32.0 C API header.
