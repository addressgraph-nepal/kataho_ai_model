# Kataho assistant training questions (100,000)

Files
- `kataho_questions.jsonl` / `.csv`: 100,000 rows, one per question. Fields: id, question, lang (en / rom = romanized Nepali / ne = Devanagari / mixed), category, intent, target (route name, Kataho code or search value), response (bot reply), action (JSON the app should run).
- `kataho_chat.jsonl`: the same 100,000 rows in chat fine-tuning format (system / user / assistant). The action is added as `<action>{...}</action>`.
- `kataho_ai_knowledge_dataset.json`: supplementary website knowledge for RAG and fact lookup. It is kept separate from the app-command training rows because it uses `instruction` / `input` / `output` records and has only 11 QA examples.
- `gen.py` + `faq.py` + `faq_rental.py`: the generator. Rerun with:
  `python3 gen.py . /home/flutter-dev/Desktop/kataho/assets/voice_assistant/voice_routes.json .`

Sources
- Navigation phrases and replies: `assets/voice_assistant/voice_routes.json` (29 screens, aliases, reply_ne).
- Kataho code replies: `voice_assistant/chat_cubit.dart`.
- FAQ answers: paraphrased from `lib/l10n/app_en.arb` help texts (search guide, plate, SOS, CSA, Public Eye, referral, ...).

Small on-device model (under 50 MB)
The app's current model, SmolLM2-135M-Instruct Q4_K_M, is about 105 MB. This repo shrinks SmolLM2 and re-trains it on the Kataho data.

| Step | Script | Where | Result |
|---|---|---|---|
| 1. Trim vocabulary 49,152 -> 8,966 pieces | `trim_vocab.py` | done, in `models/smollm2-trimmed` | 111.4M parameters |
| 2. Drop layers 30 -> 14 | `prune_layers.py` | done, in `models/smollm2-pruned` | 54.7M parameters |
| 3. Train (teacher, then student) | `train.py` | GPU PC | `outputs/.../best` |
| 4. Convert to GGUF | `export.py` | any PC with llama.cpp built | `outputs/gguf/*.gguf` |
| 5. Score | `evaluate.py` | any PC | accuracy per intent and language |

Measured GGUF sizes of the pruned model: Q8_0 58.5 MB, Q5_0 39.9 MB, Q4_K_M 40.0 MB, Q4_0 33.7 MB. Training does not change the size.

`kataho_data.py` holds the shared data split: rows are grouped by command (intent + target) and 5% of each group goes to validation and 5% to test, so test rows are never trained on. 98% of rows are navigation, so training keeps at most 800 rows per command (`--cap-per-target`).

GPU PC setup
```
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Training (GPU PC)
```
# a) Teacher: the trimmed 30-layer model, fine-tuned on Kataho
.venv/bin/python train.py --model models/smollm2-trimmed --output-dir outputs/teacher --learning-rate 1e-4 --epochs 2

# b) Student: the 14-layer model, learning from the data and from the teacher
.venv/bin/python train.py --model models/smollm2-pruned --output-dir outputs/student --teacher outputs/teacher/best --epochs 4
```
- Step a) is optional; without `--teacher`, step b) learns from the data only.
- Interrupted? Re-run the same command with `--resume`.
- Each run keeps the lowest-validation-loss model in `OUTPUT/best` and writes `training_metrics.json`.
- Quick check first: add `--max-train-samples 64 --max-steps 4`.
- Bring `outputs/student/best` back to this PC (USB, scp, or copy it into `models/` and push: files are saved in parts under 45 MB).

Export and score (this PC)
```
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF   # once
cmake --build llama.cpp/build -j --target llama-quantize llama-completion          # once
.venv/bin/python export.py --model outputs/student/best --name kataho
.venv/bin/python evaluate.py --gguf outputs/gguf/kataho-Q4_K_M.gguf --report outputs/eval-q4km.json
.venv/bin/python evaluate.py --model outputs/student/best        # same test, before rounding
```
Pick the smallest GGUF whose score stays close to the unrounded model. The app then needs the new file hosted and `model_download_service.dart` (repo, file name) updated; use temperature 0 for commands.

Trade-offs
- Words that are neither in the data nor among the ~8,000 most common pieces can come out misspelled (e.g. "Kathmandu" in English). Add such words to the data, or trim with a larger `--keep-top`.
- Test rows come from the same generator as training rows, so scores are optimistic. Also test with questions written by real users.

Known limits
- The Kataho code words in the generated codes (Sundar, Basti, Pragati...) are format examples. Only Laksha/Lakshya/Niwas/Album/Angle and अखण्ड/अगुवा come from the app, so most generated codes will not resolve to a real place.
- CSA and Rental have no voice route, so their FAQ rows point to `tab:menu`.
- Answers are short and factual. Review the Nepali text before training.
