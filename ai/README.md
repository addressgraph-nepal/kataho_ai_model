# Kataho assistant training questions (100,000)

Files
- `kataho_questions.jsonl` / `.csv`: 100,000 rows, one per question. Fields: id, question, lang (en / rom = romanized Nepali / ne = Devanagari / mixed), category, intent, target (route name, Kataho code or search value), response (bot reply), action (JSON the app should run).
- `kataho_chat.jsonl`: the same 100,000 rows in chat fine-tuning format (system / user / assistant). The action is added as `<action>{...}</action>`.
- `kataho_ai_knowledge_dataset.json`: supplementary website knowledge for RAG and fact lookup. It is kept separate from the app-command training rows because it uses `instruction` / `input` / `output` records and has only 11 QA examples.
- `gen.py` + `faq.py`: the generator. Rerun with:
  `python3 gen.py . /home/flutter-dev/Desktop/kataho/assets/voice_assistant/voice_routes.json .`

Sources
- Navigation phrases and replies: `assets/voice_assistant/voice_routes.json` (29 screens, aliases, reply_ne).
- Kataho code replies: `voice_assistant/chat_cubit.dart`.
- FAQ answers: paraphrased from `lib/l10n/app_en.arb` help texts (search guide, plate, SOS, CSA, Public Eye, referral, ...).

LoRA fine-tuning
- The app uses SmolLM2-135M-Instruct; its downloaded Q4_K_M GGUF is for inference, not training.
- From the repository root, smoke-test CPU training with:
  `ai/.venv/bin/python ai/train_lora.py --max-samples 32 --max-steps 2 --output-dir ai/outputs/smoke`
- Run one epoch on all examples with:
  `ai/.venv/bin/python ai/train_lora.py`
- The script keeps 5% of the examples for validation and saves a LoRA adapter plus `training_metrics.json` under `ai/outputs/kataho-smollm2-lora`.
- Training is CPU-only on machines without CUDA and can take a long time. The adapter is not yet a GGUF model for the mobile app; it must be merged with the base model and converted separately.

Known limits
- The Kataho code words in the generated codes (Sundar, Basti, Pragati...) are format examples. Only Laksha/Lakshya/Niwas/Album/Angle and अखण्ड/अगुवा come from the app, so most generated codes will not resolve to a real place.
- CSA and Rental have no voice route, so their FAQ rows point to `tab:menu`.
- Answers are short and factual. Review the Nepali text before training.
