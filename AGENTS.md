# AGENTS.md

このリポジトリで作業するエージェント向けのガイドラインです。

## 作業前に読むもの

- `README.md`（公開向けの説明。API・対応表・hook の選び方・計測の数字）
- `lib/onnxruntime_ffi.dart` と `lib/src/`（Dart の契約。ここが正典）
- `hook/build.dart` と `hook_src/binaries.dart`（何を・どこから取り、どの SHA-256 で確かめるか）
- `tasks/`（残っている作業。1 タスク 1 ファイル）
- `CHANGELOG.md`・`THIRD_PARTY_NOTICES.md`

実証の来歴は labs の `2026/12/05/ardy-mini-native-onnx`（ARDY Mini をブラウザの外の ONNX Runtime で動かした lab。
CPU・CoreML・DirectML の比較と、fonnx の生成物を借りた最小の FFI）。この repo はそれをもとに作り（2026-12-05）、以後はここが所有する。lab とは同期しない。
最初の利用者は `ardy_mini`（ARDY Mini のランタイムのパッケージ）。

## 設計の決まり

- Flutter に依存しない Dart のパッケージ。`dart run`・`dart test`・`dart build cli` で動くことを保つ
- C API の型は `ffigen` で `third_party/onnxruntime/include/onnxruntime_c_api.h` から作る（`tool/ffigen/`。別の pubspec にして、本体の依存に ffigen と
  その hook（objective_c など）を入れない）。生成するのは `OrtApi`・`OrtApiBase` の構造体と enum だけで、関数は生成しない。
  ヘッダーは **CPU 版の最新**（今は 1.32.0）に合わせ、生成物を commit する
- **C API の版は実行時に決める:** `min(ORT_API_VERSION, 本体の minor)` を `GetApi` に渡す。`OrtApi` は後ろにだけ伸びるので、古い本体にはその版の表を
  もらえば、生成した構造体の前のほうはそのまま使える。DirectML 版が 1.24.4 で止まり、CPU 版が 1.32 なのでこれが要る。
  呼ぶ関数は `lib/src/api.dart` に集め、**すべて API 16 までにあるものだけにする**（`minimumApiVersion`）。新しい関数を使うときは、その関数が入った版と
  交渉した版を比べて、足りなければ分かる例外にする
- 本体の開き方は 2 つ: hook の code asset（`@Native` の `assetId`）と、`OnnxRuntime.open(path)`（`DynamicLibrary`）。`OrtGetApiBase` と
  `OrtSessionOptionsAppendExecutionProvider_DML` だけが `OrtApi` の外の関数
- **Windows の既定は DirectML 版**（`build: auto`）。理由: 公式の Windows の GPU の実行プロバイダで、どの D3D12 の GPU でも動くのはこれだけで、
  CPU のプロバイダも同じ本体に入っている。ARDY Mini では CPU 0.7〜1.0 秒に対して DirectML 0.05 秒（lab）。代わりに版が 1.24.4 に止まるので、
  新しい演算子が要る人のために `build: cpu` で 1.32 系に切り替えられるようにし、README の対応表と「The bundled library」に書いている
- DirectML を足すときは、メモリのパターンを切り（`DisableMemPattern`）、逐次実行（`ORT_SEQUENTIAL`）にしてから
  `OrtSessionOptionsAppendExecutionProvider_DML` を呼ぶ。その前に `DirectML.dll` を読み込んでおく（code asset は `DMLCreateDevice` の
  アドレスを取って読み込ませ、パスで開いたときは隣の `DirectML.dll`）。1.24.4 は自分の隣の DirectML.dll を自分で見つけた（読み込みなしでも動いた）が、保険として残す
- 本体はすべて nuget.org の Microsoft のパッケージから取る（`hook_src/binaries.dart` に URL・中のパス・大きさ・SHA-256 を固定）。
  1 つの nupkg に全 OS の本体が入っていて大きい（CPU 版は約 180 MB）ので、HTTP の Range で central directory とその 1 ファイルだけを取る
  （`hook_src/zip_entry.dart`。Range に答えないサーバーなら全体を落として同じことをする）。確かめるのは展開後のファイルの SHA-256
- 取ったファイルは hook の `outputDirectoryShared/downloads/` に置き、hook の出力ディレクトリへ写してから code asset にする。
  **`file:` に hook の外のパスを指さない**（Flutter が、同梱物が減ったときに写す元を消そうとする不具合がある）。利用者が渡す `library:` も写してから使う
- **macOS の dylib は hook で署名を付け直す**（`codesign_allocate -r` で Microsoft の署名を外し、`codesign --sign -` で ad hoc）。
  `dart`（3.14 の `dart test` も）が同梱の dylib を `codesign --force --sign -` で付け直すとき、GitHub の macOS の runner の codesign は 1.32.0 の
  Microsoft の署名（署名の時刻と timestamp が 181 秒ずれている）を置き換えずに失敗した。手元の codesign は警告だけで通る
- 対象に本体が無いとき（macOS x64、Android、iOS など）、hook は失敗させずに何も同梱しない（ほかの OS も対象にするアプリの build を止めないため）。
  実行時に `OrtLoadException` で理由と `OnnxRuntime.open` を案内する
- テンソルは Dart のメモリに持つ。入力は `CreateTensorAsOrtValue`（既定の allocator）で作って写し、出力は写してすぐ `ReleaseValue` する。
  1 回の `run` で作ったものは `run` の中で全部解放する（`many runs do not grow memory` のテストで見ている）。bool は 1 要素 1 バイト
- **ネイティブのメモリに置くテンソルは別の口（opt-in）にする。** `Tensor` と `Session.run` は上のまま変えない。毎フレーム同じ形で回す人のために:
  - `NativeTensor`: `OnnxRuntime.allocateTensor`（`Session.allocateTensor` も同じ）は `CreateTensorAsOrtValue`（既定の allocator）で 1 度だけ確保し、
    `GetTensorMutableData` の指す先を `data`（typed list の view）として見せる。`wrapTensor` は呼ぶ側のメモリを `CreateTensorWithDataAsOrtValue`
    （`CreateCpuMemoryInfo` はその場で作って解放する）で包むだけで、そのメモリは持たない。どちらも `close` まで生き、忘れたら `NativeFinalizer`（`ReleaseValue`）
  - `IoBinding`: `Session.bind` が `CreateIoBinding`・`BindInput`・`BindOutput` を 1 度だけ呼び、`run` は `RunWithBinding` だけ（確保も写しも無い）。
    model の入力は全部束ねる。出力は一部でよい。型と形は `bind` の時に確かめ、名前を挙げて `ArgumentError` にする（-1 の次元はテンソルの大きさを受け入れる）
  - 寿命: view は `close` の後に使わない（`data` は `StateError`。前に取った view は守れないので dartdoc に書いた）。束ねた出力は毎回の `run` で上書きされるので、
    残す・別の isolate へ送るときは `toTensor()` で写す。binding はテンソルを持たない: `run` は閉じたテンソルがあれば `StateError`。
    `Session.close()` は自分の binding を先に閉じる（`WeakReference` で追う）。binding にも `NativeFinalizer`（`ReleaseIoBinding`）
  - 使う関数はどれも API 16 より前からある（`CreateTensorWithDataAndDeleterAsOrtValue` のような新しいものは使わない）
- セッションは `close()` か、忘れたら `NativeFinalizer`（`ReleaseSession`）で解放する。`OrtEnv` には finalizer を付けない
  （セッションより先に解放されると危ないため）。`OnnxRuntime.close()` が開いているセッションを閉じてから env を解放する
- エラーは `OrtStatus` を `OrtException`（コードと ONNX Runtime の文）にする。読み込みの失敗は `OrtLoadException`
- 認証値・個人環境のパス・ホスト名・PC 名を公開物に混ぜない。ハードウェアは機種で書く

## 検証

- `dart analyze` と `dart test`（`test/models/` の小さな ONNX。足し算・int64・bool の出力・複数の出力・float16 と int32・形の誤り・hook の Range の取り出し）
- `NativeTensor`・`IoBinding` は `test/native_test.dart`（`Session.run` と同じ結果・複数の出力と一部の出力・形と型と名前の誤り・閉じた後・メモリが増えないこと・CoreML）。
- 例: `dart run example/onnxruntime_ffi_example.dart [cpu|directml|coreml] [model.onnx]` と、`dart build cli -t example/onnxruntime_ffi_example.dart -o build/example`
  でできた `build/example/bundle/bin/onnxruntime_ffi_example` を別のディレクトリから動かす
- macOS: 手元でそのまま。CoreML のテストも走る
- Windows: 別の PC へ clone して、**デスクトップのセッションで** `dart test`（DirectML のテストは GPU があれば走る）と例を DirectML で動かす。
  ssh のセッションの中では CPU が約 5 倍遅かった（lab）ので、時間を測るときは必ずデスクトップのセッションで（手順はユーザーの環境のもので、ここには書かない）
- CI（`.github/workflows/ci.yml`）: macOS・Windows・Linux の runner で解析・テスト・例の build と実行。runner には GPU が無いので DirectML のテストは skip になる
- 本体の版を上げたら `dart run tool/pin_binaries.dart` で全部の固定値を確かめる。テストのモデルは `uv run tool/make_test_models.py` で作り直す
- README の対応表には、実際に確かめた OS と実行プロバイダだけを書く

## 踏んだ落とし穴

- **pub.dev は `hook/` の中に `build.dart` 以外のファイルを許さない**（2026-12-05、0.1.0 の公開で「Hook files are experimental and `hook/src/binaries.dart` is not allowed yet」と断られた。`dart pub publish --dry-run` では出ない、サーバー側の確かめ）。hook の補助のコードは `hook_src/` に置く（fonnx と同じ形）

- `github.com/microsoft/onnxruntime` が 404 を返した（2026-12-05。API・リリースの URL とも）。本体は nuget.org から取る形にした。
  pypi の `onnxruntime` は 1.32.0 で、nuget.org の `Microsoft.ML.OnnxRuntime` も 1.32.0 だった。1.32 の公式の本体に macOS x64 は無い
- ffigen 23 で YAML の設定は非推奨。`tool/ffigen/ffigen.dart` の Dart の設定で作る。`onnxruntime_c_api.h` は末尾で `onnxruntime_ep_c_api.h` を
  include するので、ヘッダーは 3 つ（`onnxruntime_error_code.h` も）置く。enum の大きさの警告は、関数の引数が `unsigned int` で生成されるので消してよい
- Windows で `CreateSession` のパスは UTF-16（`ORTCHAR_T` が `wchar_t`）
- `dart build cli` は code asset を元のファイル名のまま `bundle/lib/` に置く（Windows は `onnxruntime.dll` と `DirectML.dll` が並ぶ）。macOS は install name を
  `@rpath/lib/...` に書き換えて署名し直す
- Windows の PowerShell で出力を受けると UTF-16 や日本語のコードページになる。結果の JSON は Dart から直接ファイルへ書く
- 計測の時に Windows の GPU のメモリがほかのアプリでほぼ埋まっていると（12 GB 中 11.4 GB）、DirectML の 1 窓が 0.05 秒から 0.38 秒に落ちた。
  同じ条件で Python の onnxruntime-directml 1.24.4 も 0.36〜0.38 秒で、このパッケージの差ではなかった

## 公開

pub.dev への公開は取り消せない（discontinue しかできない）。公開の前に名前・版・公開内容・対応範囲をオーナーに示し、`dart pub publish --dry-run` の結果を見せる。
**`.pubignore` があると `.gitignore` は見られない**ので、build の生成物も `.pubignore` に書く。公開したら commit に `git tag -a v<版> -m "onnxruntime_ffi <版>"` を打って push する。
