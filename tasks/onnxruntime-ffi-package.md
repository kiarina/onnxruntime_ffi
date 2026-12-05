# onnxruntime_ffi（Dart から ONNX Runtime を呼ぶパッケージ）を作って pub.dev に出す

完了条件: GitHub の `kiarina/onnxruntime_ffi` に、純粋な Dart（Flutter に依存しない）で ONNX Runtime を呼び、実行プロバイダ（CPU・DirectML）を選べ、build hook で本体を取ってくるパッケージを作り、
macOS・Windows で確かめて、オーナーの了承を得て pub.dev に出す。

## 背景

- ARDY Mini（文から体の動きを作るモデル）を Spirits Garden の推論ノードで動かすために、ブラウザの外で動くかを labs `2026/12/05/ardy-mini-native-onnx` で確かめた（2026-12-05）。
  2 秒分の動きを Mac の CPU で 0.12 秒（M4 Max）・0.41 秒（M1 Max）、Windows の DirectML（RTX 3080 Ti）で 0.05 秒で作れた。**Mac は CPU が一番よく（CoreML は 1 割速いだけで最初の変換に 110〜178 秒）、Windows は DirectML が要る**（CPU は 0.7〜1.0 秒）
- 既存の [fonnx](https://pub.dev/packages/fonnx) 1.2.1 は純粋な Dart で CPU なら足りるが、実行プロバイダを選ぶ口が無く、Windows に取ってくる本体も CPU 用。lab では fonnx が生成した C API の構造体を借り、
  本体・C API の版・実行プロバイダを選べる最小の FFI（lab の `dart/lib/src/ort_direct.dart`、約 250 行）を書いて、DirectML で動かした
- 実行の速さは fonnx と自前の FFI で同じ（同じ本体）。fonnx の作者へ提案するより自前のほうが早く出せる（待ちが無く、版の食い違いを自分で決められる）ので、自前にする（オーナー、2026-12-05）
- ほかの Dart のパッケージ（pub.dev で調べた。2026-12-05）: `onnxruntime`（2 年更新なし）・`onnxruntime_v2`・`onnxruntime_plus` は Flutter に依存する。`flutter_onnxruntime`（Spirits Garden が使っている）も Flutter のプラグインで、名前の挙がった実行プロバイダの口が無い

## 決まったこと（オーナー、2026-12-05）

- 自前のパッケージを 2 つ作る: このパッケージと、ARDY Mini のランタイム `ardy_mini`。`ardy_mini` はこのパッケージに依存する
- リポジトリは分ける（ほかの人が貢献しやすい）。このパッケージは `kiarina/onnxruntime_ffi`
- 名前は `onnxruntime_ffi`（pub.dev で空いていることを 2026-12-05 に確かめた）
- リポジトリの作成（公開）とライセンス（MIT）は了承済み。pub.dev への公開は、文面と版を見せてから

## やること

1. [x] リポジトリを作る（公開）。英語の README、`AGENTS.md`、`tasks/` を置き、このタスクを移す（agent の `README.md` の一覧と `dotfiles-private` の VS Code のワークスペースへの追記は、agent 側のタスクが行う）
2. [x] C API の構造体の定義を自分で持つ（`ffigen` 23 で 1.32.0 の `onnxruntime_c_api.h` から `lib/src/bindings.g.dart`）。口は `OnnxRuntime`・`Session`・`SessionOptions`・`ExecutionProvider`・`Tensor`
3. [x] build hook で本体を取ってきて SHA-256 で確かめる。macOS arm64・Linux x64/arm64・Windows x64/arm64 の CPU 版 1.32.0、Windows の DirectML 版 1.24.4 と DirectML 1.15.4。
   すべて nuget.org から（GitHub の `microsoft/onnxruntime` は 404 だった）。利用者が自分の本体を渡す口（`library:`・`build: none`・`OnnxRuntime.open`）も置いた。C API の版は本体ごとに交渉する
4. [x] 実行プロバイダ: CPU・DirectML・CoreML（と名前で任意のもの）。Mac では CPU を勧めると README に書いた
5. [x] テスト: 小さな ONNX での単体テスト、`dart build cli` の実行ファイル。macOS（Mac Studio M4 Max）と Windows（Core i9-12900K + RTX 3080 Ti、デスクトップのセッションで DirectML も）で通した。CI（GitHub Actions の macOS・Windows・Linux）も通った
6. [x] pub.dev に出す: 0.1.0 を公開した（2026-12-05、司令塔のエージェントが公開。タグ `v0.1.0`）。0.1.1（`performanceCoreCount()`）も公開した（同日、タグ `v0.1.1`）

## 進み具合（2026-12-05）

- macOS（Mac Studio M4 Max、Dart 3.13.2）: `dart test` 全部通過（DirectML の 1 件は skip）。例を `dart run`（CPU・CoreML）と `dart build cli` の実行ファイルで動かした
- Windows 11（Core i9-12900K + RTX 3080 Ti、Dart 3.13.2、デスクトップのセッション）: `dart test` 全部通過し、DirectML のテストも実際に GPU で走った。例を DirectML・CPU で、`dart run` と実行ファイルの両方で動かした。
  実行ファイルの `bundle/lib/` には `onnxruntime.dll`（DirectML 版）と `DirectML.dll` が並ぶ
- CI: macOS・Windows・Linux（x64）の runner で解析・テスト・例が通る（Dart は stable の 3.14.2）
- ARDY Mini の 3 つのグラフ（fp32）をこのパッケージで動かした（lab の `py/bench.py` と同じ入力。1 窓 = denoiser 10 回 + デコーダー 1 回）:
  - Mac Studio M4 Max の CPU（1.32.0、API 32）: 1 窓 115〜126 ms、denoiser の読み込み 0.19 秒（lab の 115〜120 ms と同じ）
  - Core i9-12900K の CPU（1.32.0、`build: cpu`）: 0.90〜1.03 秒。DirectML 版の本体の CPU（1.24.4）: 0.93〜0.98 秒
  - RTX 3080 Ti の DirectML（1.24.4、API 24）: 1 窓 0.38 秒。**lab の 0.05 秒より遅いが、その時 GPU のメモリがほかのアプリで 12 GB 中 11.4 GB 埋まっていて**、
    同じ時に Python の onnxruntime-directml 1.24.4（lab の `bench.py`）も 0.36〜0.38 秒だった。このパッケージの差ではない
  - 出力は全部有限で、形はデコーダーの 7 つの出力どおり（`foot_contacts` は bool）

- **ハイブリッドの CPU のスレッド数（2026-12-05）:** Core i9-12900K（P コア 8・E コア 8）で、ほかのアプリを止めた状態の ARDY の 1 窓（CPU）は、
  ONNX Runtime の既定のスレッド数で 0.94〜1.06 秒、`intra_op_num_threads = 8` で 0.39〜0.43 秒（司令塔の計測）。DirectML は GPU のメモリが空いていれば 0.042〜0.050 秒
  （前の 0.38 秒はほかのアプリが VRAM を約 10.6 GB 持っていたため）。
  これを受けて 0.1.1 で `performanceCoreCount()` を足した（Windows は `GetLogicalProcessorInformationEx` の効率クラスが最大のコアの数、Linux は `/sys/devices/cpu_core/cpus` の物理コア、
  macOS は null）。既定のスレッド数は変えず、呼ぶ側が `SessionOptions(intraOpThreads: performanceCoreCount())` で選ぶ。
  Windows の PC で 8 を返すことを確かめ（`ONNXRUNTIME_FFI_PERFORMANCE_CORES=8` でテスト）、全テストも通った。このパッケージの ARDY の 1 窓は 8 スレッドで 0.39〜0.55 秒、
  既定で 0.90〜0.96 秒、DirectML で 0.049〜0.050 秒（このときも GPU のメモリはほかのアプリで 9.3 GB 使われていた）

## 未検証の懸念

- `performanceCoreCount()` の Linux の経路（Intel のハイブリッドの `/sys/devices/cpu_core`）は、その CPU の Linux で動かしていない。AMD のハイブリッド（Zen 5c）は Linux で null になる

- Linux arm64・Windows arm64 の本体は固定したが動かしていない。Linux x64 は CI だけ
- DirectML の速さを、GPU のメモリが空いた状態でこのパッケージから測っていない（上のとおり Python と同じなので同じ数字になるはず）
- macOS で hook が署名を付け直す（`codesign_allocate`・`codesign`）。Xcode のコマンドラインツールが無い Mac では元の署名のまま同梱する（警告を出す）。その場合、Dart 3.14 以降の
  `dart test`・`dart build` が署名で落ちるかは見ていない
- `run` は同期で isolate を止める。別の isolate から同じ `Session` を使う形（`Isolate.run`）は試していない
- 文字列のテンソル・sequence・map の出力は扱わない（`UnsupportedError`）
- 実行時に `OnnxRuntime` を何度も作ると `OrtEnv` は ONNX Runtime の中で 1 つにまとまる（ログの名前は最初のもの）
- DirectML の利用条件（`Microsoft.AI.DirectML` の `LICENSE.txt`）は、アプリに入れて配るのは許すが独立して配るのは禁じる。hook が既定で取りに行くので、利用者がその条件に同意したことになる。
  README と `THIRD_PARTY_NOTICES.md` に要約したが、公開の前にオーナーにこの既定（Windows では DirectML 版）でよいか確かめる

## 踏んだ落とし穴

- **pub.dev は `hook/` に `build.dart` 以外のファイルを置けない**（0.1.0 の公開で「Hook files are experimental and hook/src/binaries.dart is not allowed yet」と断られた。
  `dart pub publish --dry-run` では出ない）。hook の補助のコードを `hook_src/` に移した（`AGENTS.md` の落とし穴）

- GitHub の macOS の runner で、`dart test`（Dart 3.14.2）が同梱の dylib に `codesign --force --sign -` をかけるところで失敗した（「timestamps differ by 181 seconds」）。
  時計ではなく、1.32.0 の dylib の Microsoft の署名の中の時刻と timestamp が 181 秒ずれていることが原因（手元の codesign は警告だけ）。hook で署名を外して ad hoc で付け直した
- 最初の CI で `dart analyze` が `tool/ffigen/` を見て失敗した（そこだけ別の pubspec で、`pub get` していない）。`analysis_options.yaml` で除いた
- そのほかは `AGENTS.md` の「踏んだ落とし穴」

## 次の一手

- **オーナーの作業: pub.dev の発行者を `kiarina.dev` へ移す**（今は個人のアカウントで出ている。pub.dev のパッケージの「Admin」から。flutter_vrm・tts_pcm と同じ発行者）
- `ardy_mini` 0.1.0 はこのパッケージの 0.1.1 に依存して公開済み（2026-12-05）。口を変えるときは、先にこちらを出してから `ardy_mini` を上げる
- Linux arm64・Windows arm64・Xcode のコマンドラインツールが無い Mac は未確認（上の「未検証の懸念」）
