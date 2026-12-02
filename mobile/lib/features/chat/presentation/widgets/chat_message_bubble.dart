import 'package:material_ui/material_ui.dart';

import '../../domain/entities/chat_message.dart';

class ChatMessageBubble extends StatelessWidget {
  const ChatMessageBubble({super.key, required this.message});

  final ChatMessage message;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final isUser = message.isUser;
    final background = message.isError
        ? scheme.errorContainer
        : isUser
        ? scheme.primaryContainer
        : scheme.surfaceContainerHighest;
    final foreground = message.isError
        ? scheme.onErrorContainer
        : isUser
        ? scheme.onPrimaryContainer
        : scheme.onSurface;

    return Align(
      alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
      child: ConstrainedBox(
        constraints: BoxConstraints(
          maxWidth: MediaQuery.sizeOf(context).width * 0.82,
        ),
        child: Container(
          margin: const EdgeInsets.symmetric(vertical: 4),
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
          decoration: BoxDecoration(
            color: background,
            borderRadius: BorderRadius.only(
              topLeft: const Radius.circular(18),
              topRight: const Radius.circular(18),
              bottomLeft: Radius.circular(isUser ? 18 : 4),
              bottomRight: Radius.circular(isUser ? 4 : 18),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              if (message.text.isEmpty && message.isStreaming)
                const _TypingIndicator()
              else
                SelectableText(
                  message.text,
                  style: TextStyle(color: foreground, fontSize: 15, height: 1.35),
                ),
              if (message.isStreaming && message.text.isNotEmpty)
                Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: SizedBox(
                    width: 12,
                    height: 12,
                    child: CircularProgressIndicator(
                      strokeWidth: 2,
                      color: foreground.withValues(alpha: 0.6),
                    ),
                  ),
                ),
              if (message.tokensPerSecond != null)
                Padding(
                  padding: const EdgeInsets.only(top: 4),
                  child: Text(
                    '${message.tokensPerSecond!.toStringAsFixed(1)} tok/s',
                    style: TextStyle(
                      fontSize: 11,
                      color: foreground.withValues(alpha: 0.6),
                    ),
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}

class _TypingIndicator extends StatelessWidget {
  const _TypingIndicator();

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        const SizedBox(
          width: 14,
          height: 14,
          child: CircularProgressIndicator(strokeWidth: 2),
        ),
        const SizedBox(width: 10),
        Text('Thinking…', style: Theme.of(context).textTheme.bodyMedium),
      ],
    );
  }
}
