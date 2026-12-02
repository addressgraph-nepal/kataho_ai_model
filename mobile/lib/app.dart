import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:material_ui/material_ui.dart';

import 'features/chat/data/services/local_llm_service.dart';
import 'features/chat/data/services/model_download_service.dart';
import 'features/chat/presentation/cubit/chat_cubit.dart';
import 'features/chat/presentation/screens/chat_screen.dart';

class LocalAiApp extends StatelessWidget {
  const LocalAiApp({super.key});

  @override
  Widget build(BuildContext context) {
    return BlocProvider(
      create: (_) => ChatCubit(
        llm: LocalLlmService(),
        downloader: ModelDownloadService(),
      )..init(),
      child: MaterialApp(
        title: 'Local AI',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(
          colorScheme: ColorScheme.fromSeed(seedColor: Colors.teal),
        ),
        darkTheme: ThemeData(
          colorScheme: ColorScheme.fromSeed(
            seedColor: Colors.teal,
            brightness: Brightness.dark,
          ),
        ),
        home: const ChatScreen(),
      ),
    );
  }
}
