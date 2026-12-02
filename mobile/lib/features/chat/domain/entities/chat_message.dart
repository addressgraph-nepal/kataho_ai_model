import 'package:equatable/equatable.dart';

enum ChatRole { user, assistant }

class ChatMessage extends Equatable {
  const ChatMessage({
    required this.id,
    required this.role,
    required this.text,
    this.isStreaming = false,
    this.isError = false,
    this.tokensPerSecond,
  });

  final String id;
  final ChatRole role;
  final String text;

  /// True while the assistant reply is still being generated.
  final bool isStreaming;

  /// True when this bubble shows an inference error instead of a reply.
  final bool isError;

  /// Decode speed measured by the runtime for this reply, if available.
  final double? tokensPerSecond;

  bool get isUser => role == ChatRole.user;

  ChatMessage copyWith({
    String? text,
    bool? isStreaming,
    bool? isError,
    double? tokensPerSecond,
  }) {
    return ChatMessage(
      id: id,
      role: role,
      text: text ?? this.text,
      isStreaming: isStreaming ?? this.isStreaming,
      isError: isError ?? this.isError,
      tokensPerSecond: tokensPerSecond ?? this.tokensPerSecond,
    );
  }

  @override
  List<Object?> get props => [id, role, text, isStreaming, isError, tokensPerSecond];
}
