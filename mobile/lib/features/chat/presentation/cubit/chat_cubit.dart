import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:llamadart/llamadart.dart';

import '../../data/services/local_llm_service.dart';
import '../../data/services/model_download_service.dart';
import '../../domain/entities/chat_message.dart';
import 'chat_state.dart';

class ChatCubit extends Cubit<ChatState> {
  ChatCubit({required this._llm, required this._downloader})
    : super(const ChatState());

  final LocalLlmService _llm;
  final ModelDownloadService _downloader;

  String? _modelPath;
  StreamSubscription<LlamaCompletionChunk>? _generation;
  bool _stopRequested = false;
  int _nextId = 0;

  /// Checks local storage for the model and loads it if present.
  Future<void> init() async {
    emit(state.copyWith(modelStatus: ModelStatus.checking, clearError: true));
    final path = await _downloader.findInstalledModel();
    if (isClosed) return;
    if (path == null) {
      emit(state.copyWith(modelStatus: ModelStatus.notInstalled));
      return;
    }
    _modelPath = path;
    await _loadModel();
  }

  Future<void> downloadModel() async {
    emit(
      state.copyWith(
        modelStatus: ModelStatus.downloading,
        receivedBytes: 0,
        clearError: true,
      ),
    );
    try {
      final path = await _downloader.download((snapshot) {
        if (isClosed) return;
        emit(
          state.copyWith(
            downloadFraction: snapshot.fraction,
            receivedBytes: snapshot.progress?.receivedBytes,
          ),
        );
      });
      if (isClosed) return;
      _modelPath = path;
      await _loadModel();
    } on Exception catch (e) {
      if (isClosed) return;
      emit(
        state.copyWith(
          modelStatus: ModelStatus.downloadFailed,
          errorMessage: _describe(e),
        ),
      );
    }
  }

  void cancelDownload() => _downloader.cancel();

  /// Retries whichever step failed last.
  Future<void> retry() async {
    if (state.modelStatus == ModelStatus.loadFailed && _modelPath != null) {
      await _loadModel();
    } else {
      await downloadModel();
    }
  }

  Future<void> _loadModel() async {
    emit(state.copyWith(modelStatus: ModelStatus.loading, clearError: true));
    try {
      final elapsed = await _llm.load(_modelPath!);
      debugPrint('[LocalAI] model loaded in ${elapsed.inMilliseconds} ms');
      if (isClosed) return;
      emit(state.copyWith(modelStatus: ModelStatus.ready, loadTime: elapsed));
    } catch (e) {
      if (isClosed) return;
      emit(
        state.copyWith(
          modelStatus: ModelStatus.loadFailed,
          errorMessage: _describe(e),
        ),
      );
    }
  }

  void sendMessage(String rawText) {
    final text = rawText.trim();
    if (text.isEmpty || !state.canSend || !_llm.isLoaded) return;

    final user = ChatMessage(id: '${_nextId++}', role: ChatRole.user, text: text);
    final reply = ChatMessage(
      id: '${_nextId++}',
      role: ChatRole.assistant,
      text: '',
      isStreaming: true,
    );
    emit(
      state.copyWith(
        messages: [...state.messages, user, reply],
        isGenerating: true,
      ),
    );

    _stopRequested = false;
    final buffer = StringBuffer();
    LlamaGenerationUsage? usage;

    final Stream<LlamaCompletionChunk> stream;
    try {
      stream = _llm.send(text);
    } catch (e) {
      _finishReply(reply.id, text: _describe(e), isError: true);
      return;
    }

    _generation = stream.listen(
      (chunk) {
        if (chunk.usage != null) usage = chunk.usage;
        if (chunk.text.isEmpty || isClosed) return;
        buffer.write(chunk.text);
        _updateReply(reply.id, buffer.toString());
      },
      onError: (Object e) {
        // A stop before the first token throws LlamaStateException; that is
        // not a real error.
        if (_stopRequested && e is LlamaStateException) {
          _finishReply(reply.id, text: buffer.isEmpty ? '(stopped)' : null);
        } else {
          _finishReply(reply.id, text: _describe(e), isError: true);
        }
      },
      onDone: () {
        final tps = _tokensPerSecond(usage);
        if (tps != null) {
          debugPrint(
            '[LocalAI] ${usage!.completionTokens} tokens, '
            '${tps.toStringAsFixed(1)} tok/s, '
            'ttft ${usage!.timeToFirstToken?.inMilliseconds} ms',
          );
        }
        _finishReply(
          reply.id,
          text: buffer.isEmpty ? '(no response)' : buffer.toString().trim(),
          tokensPerSecond: tps,
        );
      },
      cancelOnError: true,
    );
  }

  void stopGeneration() {
    if (!state.isGenerating) return;
    _stopRequested = true;
    _llm.stop();
  }

  void clearChat() {
    if (state.isGenerating) return;
    _llm.clearHistory();
    emit(state.copyWith(messages: const []));
  }

  void _updateReply(String id, String text) {
    emit(
      state.copyWith(
        messages: [
          for (final m in state.messages)
            if (m.id == id) m.copyWith(text: text) else m,
        ],
      ),
    );
  }

  void _finishReply(
    String id, {
    String? text,
    bool isError = false,
    double? tokensPerSecond,
  }) {
    _generation = null;
    if (isClosed) return;
    emit(
      state.copyWith(
        isGenerating: false,
        messages: [
          for (final m in state.messages)
            if (m.id == id)
              m.copyWith(
                text: text,
                isStreaming: false,
                isError: isError,
                tokensPerSecond: tokensPerSecond,
              )
            else
              m,
        ],
      ),
    );
  }

  static double? _tokensPerSecond(LlamaGenerationUsage? usage) {
    final duration = usage?.duration;
    if (usage == null || duration == null) return null;
    final decode = duration - (usage.timeToFirstToken ?? Duration.zero);
    // Exclude the first token, which is produced during prompt processing.
    final tokens = usage.completionTokens - 1;
    if (tokens <= 0 || decode.inMicroseconds <= 0) return null;
    return tokens / (decode.inMicroseconds / 1e6);
  }

  static String _describe(Object e) =>
      e is LlamaException ? e.message : e.toString();

  @override
  Future<void> close() async {
    _llm.stop();
    await _generation?.cancel();
    _downloader.cancel();
    await _llm.unload();
    await _downloader.dispose();
    return super.close();
  }
}
