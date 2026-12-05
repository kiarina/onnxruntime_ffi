# Third-party notices

## In this repository

| Component | Version | License | Location |
|---|---|---|---|
| [ONNX Runtime](https://onnxruntime.ai) C API headers (`onnxruntime_c_api.h`, `onnxruntime_ep_c_api.h`, `onnxruntime_error_code.h`) | 1.32.0 | MIT, Copyright (c) Microsoft Corporation | `third_party/onnxruntime/` (the headers are in the Git repository, not in the pub package) |

`lib/src/bindings.g.dart` is generated from those headers by `tool/ffigen/ffigen.dart`, and carries the same notice.

## Downloaded by the build hook

The package does not contain any binaries. On the first build, `hook/build.dart` downloads them from Microsoft's
NuGet packages on nuget.org and bundles them with your program:

| File | From | License |
|---|---|---|
| `libonnxruntime.dylib`, `libonnxruntime.so`, `onnxruntime.dll` (CPU build) | [`Microsoft.ML.OnnxRuntime` 1.32.0](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.32.0) | MIT, Copyright (c) Microsoft Corporation |
| `onnxruntime.dll` (DirectML build, Windows) | [`Microsoft.ML.OnnxRuntime.DirectML` 1.24.4](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.DirectML/1.24.4) | MIT, Copyright (c) Microsoft Corporation |
| `DirectML.dll` (Windows, with the DirectML build) | [`Microsoft.AI.DirectML` 1.15.4](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4) | Microsoft Software License Terms for DirectML (proprietary) |

**ONNX Runtime** is MIT. Its binaries contain other open source components (protobuf, abseil, Eigen, flatbuffers and
others); their notices are in `ThirdPartyNotices.txt` inside each ONNX Runtime NuGet package. If you ship a program
that bundles the library, ship that file with it.

**DirectML** is not open source. In summary (read the full terms in `LICENSE.txt` of the `Microsoft.AI.DirectML`
package before you distribute it):

- You may use it on Windows and Xbox, and copy and distribute it as part of applications and services you develop with
  machine-learning tools and frameworks, and in games that run on Windows and Xbox.
- You may not distribute it on its own (as a stand-alone offering), reverse engineer it, or remove its notices.
- It may collect data and send it to Microsoft, as described in the terms.
- The terms include a binding-arbitration clause for the United States.

This package never redistributes `DirectML.dll` itself: the build hook fetches it from nuget.org on the developer's
machine, and `dart build` puts it next to the program, which is the kind of distribution the terms allow. If you do not
want DirectML, set `build: cpu` (see the README); nothing under these terms is then downloaded.
