import 'package:llamadart/llamadart.dart';

/// Runs the GGUF model on-device through llama.cpp (llamadart).
class LocalLlmService {
  static const String systemPrompt =
      "You are a helpful AI assistant. You can communicate in Nepali and "
      "English. Respond in the same language as the user's message. Keep "
      "answers clear and helpful.";

  /// Small context keeps RAM low on phones; ChatSession trims old turns.
  static const int contextSize = 2048;

  /// SmolLM2 model-card sampling (temperature 0.2, top_p 0.9), plus a mild
  /// repeat penalty because 135M models loop easily.
  static const GenerationParams _params = GenerationParams(
    maxTokens: 512,
    temp: 0.2,
    topP: 0.9,
    penalty: 1.1,
  );

  LlamaEngine? _engine;
  ChatSession? _session;

  bool get isLoaded => _session != null;

  /// Loads the model from [modelPath]. Returns how long the load took.
  Future<Duration> load(String modelPath) async {
    await unload();
    final stopwatch = Stopwatch()..start();
    final engine = LlamaEngine(LlamaBackend());
    try {
      await engine.setModel(
        LlamaModel(ModelSource.path(modelPath)),
        params: const ModelParams(contextSize: contextSize),
      );
    } catch (_) {
      await engine.dispose();
      rethrow;
    }
    _engine = engine;
    _session = ChatSession(
      engine,
      systemPrompt: systemPrompt,
      maxContextTokens: contextSize,
    );
    return stopwatch.elapsed;
  }

  /// Streams the reply to [text]. The session keeps conversation history.
  ///
  /// Thinking is off: it has no effect on SmolLM2, and keeps a reasoning
  /// model (e.g. Qwen3) from emitting slow `<think>` blocks if swapped in.
  Stream<LlamaCompletionChunk> send(String text) {
    final session = _session;
    if (session == null) {
      throw StateError('Model is not loaded');
    }
    return session.create(
      [LlamaTextContent(text)],
      params: _params,
      enableThinking: false,
    );
  }

  void stop() => _engine?.cancelGeneration();

  void clearHistory() => _session?.reset();

  Future<void> unload() async {
    final engine = _engine;
    _engine = null;
    _session = null;
    if (engine != null) {
      engine.cancelGeneration();
      await engine.dispose();
    }
  }
}
