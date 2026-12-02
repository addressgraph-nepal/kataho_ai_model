import 'package:equatable/equatable.dart';

import '../../domain/entities/chat_message.dart';

enum ModelStatus {
  checking,
  notInstalled,
  downloading,
  downloadFailed,
  loading,
  loadFailed,
  ready,
}

class ChatState extends Equatable {
  const ChatState({
    this.modelStatus = ModelStatus.checking,
    this.downloadFraction,
    this.receivedBytes = 0,
    this.errorMessage,
    this.messages = const [],
    this.isGenerating = false,
    this.loadTime,
  });

  final ModelStatus modelStatus;

  /// 0..1, or null while the total size is unknown.
  final double? downloadFraction;
  final int receivedBytes;
  final String? errorMessage;
  final List<ChatMessage> messages;
  final bool isGenerating;
  final Duration? loadTime;

  bool get canSend => modelStatus == ModelStatus.ready && !isGenerating;

  ChatState copyWith({
    ModelStatus? modelStatus,
    double? downloadFraction,
    int? receivedBytes,
    String? errorMessage,
    bool clearError = false,
    List<ChatMessage>? messages,
    bool? isGenerating,
    Duration? loadTime,
  }) {
    return ChatState(
      modelStatus: modelStatus ?? this.modelStatus,
      downloadFraction: downloadFraction ?? this.downloadFraction,
      receivedBytes: receivedBytes ?? this.receivedBytes,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      messages: messages ?? this.messages,
      isGenerating: isGenerating ?? this.isGenerating,
      loadTime: loadTime ?? this.loadTime,
    );
  }

  @override
  List<Object?> get props => [
    modelStatus,
    downloadFraction,
    receivedBytes,
    errorMessage,
    messages,
    isGenerating,
    loadTime,
  ];
}
