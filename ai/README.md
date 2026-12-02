# Kataho assistant training questions (2000)

Files
- `kataho_questions_2000.jsonl` / `.csv`: one row per question. Fields: id, question, lang (en / rom = romanized Nepali / ne = Devanagari / mixed), category, intent, target (route name, Kataho code or search value), response (bot reply), action (JSON the app should run).
- `kataho_chat_2000.jsonl`: the same rows in chat fine-tuning format (system / user / assistant). The action is added as `<action>{...}</action>`.
- `gen.py` + `faq.py`: the generator. Rerun with:
  `python3 gen.py . ../kataho/assets/voice_assistant/voice_routes.json .`

Sources
- Navigation phrases and replies: `assets/voice_assistant/voice_routes.json` (29 screens, aliases, reply_ne).
- Kataho code replies: `voice_assistant/chat_cubit.dart`.
- FAQ answers: paraphrased from `lib/l10n/app_en.arb` help texts (search guide, plate, SOS, CSA, Public Eye, referral, ...).

Known limits
- The Kataho code words in the generated codes (Sundar, Basti, Pragati...) are format examples. Only Laksha/Lakshya/Niwas/Album/Angle and अखण्ड/अगुवा come from the app, so most generated codes will not resolve to a real place.
- CSA and Rental have no voice route, so their FAQ rows point to `tab:menu`.
- Answers are short and factual. Review the Nepali text before training.
