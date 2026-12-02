import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:material_ui/material_ui.dart';

import '../../data/services/model_download_service.dart';
import '../cubit/chat_cubit.dart';
import '../cubit/chat_state.dart';
import '../widgets/chat_input.dart';
import '../widgets/chat_message_bubble.dart';

class ChatScreen extends StatelessWidget {
  const ChatScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return BlocBuilder<ChatCubit, ChatState>(
      builder: (context, state) {
        final cubit = context.read<ChatCubit>();
        return Scaffold(
          appBar: AppBar(
            title: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('Local AI'),
                Text(
                  '${ModelSpec.displayName} · ${_statusLabel(state)}',
                  style: Theme.of(context).textTheme.bodySmall,
                ),
              ],
            ),
            actions: [
              IconButton(
                tooltip: 'Clear conversation',
                onPressed: state.messages.isNotEmpty && !state.isGenerating
                    ? cubit.clearChat
                    : null,
                icon: const Icon(Icons.delete_sweep_outlined),
              ),
            ],
          ),
          body: state.modelStatus == ModelStatus.ready
              ? Column(
                  children: [
                    Expanded(child: _MessageList(state: state)),
                    const Divider(height: 1),
                    ChatInput(
                      enabled: state.canSend,
                      isGenerating: state.isGenerating,
                      onSend: cubit.sendMessage,
                      onStop: cubit.stopGeneration,
                    ),
                  ],
                )
              : _ModelSetupView(state: state),
        );
      },
    );
  }

  static String _statusLabel(ChatState state) => switch (state.modelStatus) {
    ModelStatus.checking => 'Checking…',
    ModelStatus.notInstalled => 'Not installed',
    ModelStatus.downloading => 'Downloading…',
    ModelStatus.downloadFailed => 'Download failed',
    ModelStatus.loading => 'Loading…',
    ModelStatus.loadFailed => 'Load failed',
    ModelStatus.ready => state.isGenerating ? 'Generating…' : 'Ready',
  };
}

class _MessageList extends StatelessWidget {
  const _MessageList({required this.state});

  final ChatState state;

  @override
  Widget build(BuildContext context) {
    if (state.messages.isEmpty) {
      final theme = Theme.of(context);
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.check_circle, size: 48, color: theme.colorScheme.primary),
              const SizedBox(height: 12),
              Text('Model Ready — Start Chatting', style: theme.textTheme.titleMedium),
              if (state.loadTime != null) ...[
                const SizedBox(height: 4),
                Text(
                  'Loaded in ${(state.loadTime!.inMilliseconds / 1000).toStringAsFixed(1)} s · runs fully offline',
                  style: theme.textTheme.bodySmall,
                ),
              ],
            ],
          ),
        ),
      );
    }
    // A reversed list keeps the newest message pinned to the bottom as the
    // reply streams in, without manual scroll bookkeeping.
    final messages = state.messages.reversed.toList();
    return ListView.builder(
      reverse: true,
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      itemCount: messages.length,
      itemBuilder: (_, i) => ChatMessageBubble(
        key: ValueKey(messages[i].id),
        message: messages[i],
      ),
    );
  }
}

class _ModelSetupView extends StatelessWidget {
  const _ModelSetupView({required this.state});

  final ChatState state;

  @override
  Widget build(BuildContext context) {
    final cubit = context.read<ChatCubit>();
    final theme = Theme.of(context);
    final sizeMb = (ModelSpec.sizeBytes / 1e6).toStringAsFixed(0);

    final Widget body = switch (state.modelStatus) {
      ModelStatus.checking => const _Busy(label: 'Checking for installed model…'),
      ModelStatus.loading => const _Busy(label: 'Loading model into memory…'),
      ModelStatus.downloading => Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          LinearProgressIndicator(value: state.downloadFraction),
          const SizedBox(height: 8),
          Text(
            '${(state.receivedBytes / 1e6).toStringAsFixed(0)} / $sizeMb MB'
            '${state.downloadFraction != null ? '  (${(state.downloadFraction! * 100).toStringAsFixed(0)}%)' : ''}',
          ),
          const SizedBox(height: 12),
          TextButton(onPressed: cubit.cancelDownload, child: const Text('Cancel')),
        ],
      ),
      ModelStatus.downloadFailed || ModelStatus.loadFailed => Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(Icons.error_outline, color: theme.colorScheme.error),
          const SizedBox(height: 8),
          Text(
            state.modelStatus == ModelStatus.loadFailed
                ? 'Could not load the model'
                : 'Download failed or was cancelled',
            style: theme.textTheme.titleSmall,
          ),
          if (state.errorMessage != null) ...[
            const SizedBox(height: 4),
            Text(
              state.errorMessage!,
              textAlign: TextAlign.center,
              style: theme.textTheme.bodySmall,
            ),
          ],
          const SizedBox(height: 12),
          FilledButton.icon(
            onPressed: cubit.retry,
            icon: const Icon(Icons.refresh),
            label: const Text('Retry'),
          ),
        ],
      ),
      _ => FilledButton.icon(
        onPressed: cubit.downloadModel,
        icon: const Icon(Icons.download),
        label: Text('Download ($sizeMb MB)'),
      ),
    };

    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 420),
          child: Card(
            child: Padding(
              padding: const EdgeInsets.all(24),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(Icons.memory, size: 48, color: theme.colorScheme.primary),
                  const SizedBox(height: 12),
                  Text('Download AI Model', style: theme.textTheme.titleLarge),
                  const SizedBox(height: 4),
                  Text(ModelSpec.displayName, style: theme.textTheme.titleSmall),
                  const SizedBox(height: 4),
                  Text(
                    '$sizeMb MB · ${ModelSpec.license} · downloaded once, then runs offline',
                    textAlign: TextAlign.center,
                    style: theme.textTheme.bodySmall,
                  ),
                  const SizedBox(height: 20),
                  body,
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _Busy extends StatelessWidget {
  const _Busy({required this.label});

  final String label;

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        const CircularProgressIndicator(),
        const SizedBox(height: 12),
        Text(label),
      ],
    );
  }
}
