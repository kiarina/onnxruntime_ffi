/// Where a session runs its operators. ONNX Runtime tries the providers in
/// the order given and runs what they cannot take on the CPU, which is always
/// available.
sealed class ExecutionProvider {
  const ExecutionProvider();

  /// The CPU provider. Listing it is the same as listing nothing.
  static const cpu = CpuExecutionProvider();

  /// DirectML (Windows, Direct3D 12 GPUs). Needs the DirectML build of ONNX
  /// Runtime, which the build hook bundles on Windows by default.
  const factory ExecutionProvider.directML({int deviceId}) = DirectMLExecutionProvider;

  /// Core ML (macOS). The first load of a model converts it, which can take
  /// minutes for a large model; give [CoreMLExecutionProvider.cacheDirectory]
  /// to keep the result.
  const factory ExecutionProvider.coreML({
    CoreMLComputeUnits computeUnits,
    bool mlProgram,
    String? cacheDirectory,
  }) = CoreMLExecutionProvider;

  /// Any provider the library has, by the name ONNX Runtime's
  /// `SessionOptionsAppendExecutionProvider` takes (such as `XNNPACK`), with
  /// its provider options.
  const factory ExecutionProvider.named(String name, {Map<String, String> options}) = NamedExecutionProvider;
}

final class CpuExecutionProvider extends ExecutionProvider {
  const CpuExecutionProvider();

  @override
  String toString() => 'cpu';
}

final class DirectMLExecutionProvider extends ExecutionProvider {
  const DirectMLExecutionProvider({this.deviceId = 0});

  /// The adapter index, as DXGI enumerates them; 0 is the default adapter.
  final int deviceId;

  @override
  String toString() => 'directML(deviceId: $deviceId)';
}

enum CoreMLComputeUnits {
  all('ALL'),
  cpuOnly('CPUOnly'),
  cpuAndGpu('CPUAndGPU'),
  cpuAndNeuralEngine('CPUAndNeuralEngine');

  const CoreMLComputeUnits(this.optionValue);

  final String optionValue;
}

final class CoreMLExecutionProvider extends ExecutionProvider {
  const CoreMLExecutionProvider({
    this.computeUnits = CoreMLComputeUnits.all,
    this.mlProgram = true,
    this.cacheDirectory,
  });

  final CoreMLComputeUnits computeUnits;

  /// The ML Program format (true) or the older NeuralNetwork format.
  final bool mlProgram;

  /// A directory where Core ML keeps compiled models between runs.
  final String? cacheDirectory;

  Map<String, String> get options => {
    'ModelFormat': mlProgram ? 'MLProgram' : 'NeuralNetwork',
    'MLComputeUnits': computeUnits.optionValue,
    'ModelCacheDirectory': ?cacheDirectory,
  };

  @override
  String toString() => 'coreML(${computeUnits.name})';
}

final class NamedExecutionProvider extends ExecutionProvider {
  const NamedExecutionProvider(this.name, {this.options = const {}});

  final String name;
  final Map<String, String> options;

  @override
  String toString() => name;
}

/// How much ONNX Runtime rewrites the graph before running it.
enum GraphOptimization {
  disabled(0),
  basic(1),
  extended(2),
  all(99);

  const GraphOptimization(this.value);

  final int value;
}

/// The severity of messages ONNX Runtime writes to standard error.
enum LoggingLevel {
  verbose(0),
  info(1),
  warning(2),
  error(3),
  fatal(4);

  const LoggingLevel(this.value);

  final int value;
}

/// Options for a session.
final class SessionOptions {
  const SessionOptions({
    this.providers = const [],
    this.intraOpThreads,
    this.interOpThreads,
    this.graphOptimization = GraphOptimization.all,
    this.logLevel,
  });

  /// The providers to try, in order. Empty means the CPU only.
  final List<ExecutionProvider> providers;

  /// Threads for running one operator; null leaves ONNX Runtime's default
  /// (the number of physical cores).
  final int? intraOpThreads;

  /// Threads for running independent operators in parallel; null leaves the
  /// default.
  final int? interOpThreads;
  final GraphOptimization graphOptimization;

  /// Overrides the runtime's logging level for this session.
  final LoggingLevel? logLevel;
}
