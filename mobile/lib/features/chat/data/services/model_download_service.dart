import 'dart:async';

import 'package:llamadart/llamadart.dart';
import 'package:path_provider/path_provider.dart';

/// The single model this app supports.
///
/// Verified on Hugging Face (2026-12-02):
/// - SmolLM2-135M-Instruct (Apache-2.0). The official HuggingFaceTB GGUF repo
///   is not publicly downloadable, so the Q4_K_M file comes from
///   `bartowski/SmolLM2-135M-Instruct-GGUF` (Apache-2.0).
/// - Pinned to a commit so the file cannot change under us, and checked
///   against the SHA-256 Hugging Face publishes for that LFS object.
///
/// Previously tried: Qwen3-0.6B Q4_K_M (unsloth, 397 MB) — too large.
class ModelSpec {
  const ModelSpec._();

  static const String displayName = 'SmolLM2-135M Q4_K_M';
  static const String repoId = 'bartowski/SmolLM2-135M-Instruct-GGUF';
  static const String revision = '09816acd5d99df7be770d85ea30822623dab342c';
  static const String fileName = 'SmolLM2-135M-Instruct-Q4_K_M.gguf';
  static const String sha256 =
      '2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d';
  static const int sizeBytes = 105454432;
  static const String license = 'Apache-2.0';

  static ModelSource get source => ModelSource.huggingFace(
    repoId: repoId,
    filePath: fileName,
    revision: revision,
  );
}

/// Downloads the model once and keeps it in app-private storage.
///
/// Uses the application *support* directory rather than the cache directory,
/// because Android and iOS may purge cache files when storage runs low.
class ModelDownloadService {
  DefaultModelDownloadManager? _manager;
  ModelDownloadController? _controller;

  Future<ModelDownloadController> _ensureController() async {
    final existing = _controller;
    if (existing != null) return existing;
    final dir = await getApplicationSupportDirectory();
    final manager = DefaultModelDownloadManager.appPrivate(
      cacheDirectory: '${dir.path}/models',
    );
    _manager = manager;
    return _controller = ModelDownloadController(manager: manager);
  }

  /// Returns the local path of the installed model, or null if it is missing
  /// or fails verification. Never touches the network.
  Future<String?> findInstalledModel() async {
    await _ensureController();
    try {
      final entry = await _manager!.ensureModel(
        ModelSpec.source,
        options: ModelLoadOptions(
          cachePolicy: ModelCachePolicy.cacheOnly,
          sha256: ModelSpec.sha256,
        ),
      );
      return entry.filePath;
    } on Exception {
      return null;
    }
  }

  /// Downloads (or resumes) the model and returns its local path.
  ///
  /// [onSnapshot] receives stage and byte progress updates.
  Future<String> download(
    void Function(ModelDownloadTaskSnapshot snapshot) onSnapshot,
  ) async {
    final controller = await _ensureController();
    final sub = controller.snapshots.listen(onSnapshot);
    try {
      final entry = await controller.start(
        ModelSpec.source,
        options: ModelLoadOptions(sha256: ModelSpec.sha256),
      );
      return entry.filePath;
    } finally {
      await sub.cancel();
    }
  }

  void cancel() => _controller?.cancel();

  Future<void> dispose() async {
    await _controller?.dispose();
  }
}
