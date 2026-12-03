# Kataho assistant model

A small chatbot that knows Kataho and runs inside the Kataho app (GGUF, under
50 MB). **English only for now**; Nepali comes later.

It can:
- answer questions about Kataho: the company, Kataho codes, plates, tags, SOS,
  Community Siren, Citizen's Eye, rentals, the developer API and pricing
- open the app's 29 screens, show a Kataho code on the map, run a search
- greet, thank, keep a short conversation, and say "I don't know" or "I can only
  help with Kataho" instead of making things up

It cannot answer general questions like ChatGPT: it is a small (64M-parameter)
model built for Kataho.

## Files

| File | What it is |
|---|---|
| `data/knowledge.yaml` | **What the bot knows.** One answer per fact, 5+ ways to ask. Edit this to teach it more. |
| `data/app_screens.yaml` | Screens it can open, with ways to ask. |
| `data/conversation.yaml` | Greetings, thanks, identity, "I don't know", out of scope. |
| `data/sources/website_knowledge.json` | Facts collected from kataho.app (source for knowledge.yaml). |
| `data/built/` | Training / validation / test rows made by step 2. In git. |
| `models/kataho-base/` | **The compressed starting model.** In git, so everyone trains from the same one. |
| `steps/` | `step1` ... `step5`, the steps below. `steps/kataho_common.py` is shared code. |
| `outputs/` | Training results. Not in git. |

## The steps, one at a time

Do one step, run its check, and go on only when the check passes.
Steps 1, 2 and 5 run on any PC. Step 3 needs the GPU PC.

### Setup (once per PC)
```
git pull
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126   # GPU PC
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu     # other PCs
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"   # GPU PC: must print True
```

### Step 1: the compressed model (already done)
`models/kataho-base` is in git. It is SmolLM2-135M-Instruct (Apache-2.0) cut
down to 16 of its 30 layers and 12,770 word pieces: 64M parameters, 47.7 MB as Q4_K_M GGUF. Do **not** redo this step; just `git pull`. Only re-run it to
change the size:
`.venv/bin/python steps/step1_make_base_model.py --keep-layers 18 --force`, then push.

### Step 2: build and check the data (seconds)
```
.venv/bin/python steps/step2_make_data.py
```
**Check:** it ends with `Written to .../data/built`. If it prints ERRORS, fix
the YAML files and run it again. After any change to `data/*.yaml`: run step 2,
commit `data/` and push, then train again from step 3c.

### Step 3a: repair the English (GPU, the longest step)
Cutting layers out damaged the model. Here it reads English text and copies the
full-size model ("teacher", built automatically the first time).
```
.venv/bin/python steps/step3_train.py --stage repair --smoke   # 1-minute test of the setup; then delete outputs/3a-repair
.venv/bin/python steps/step3_train.py --stage repair
```
**Check while it runs:** `validation loss: english_chat` goes down. It starts
around 5; lower is better. It should fall fast at first, then slowly.
**Check after:** `.venv/bin/python steps/step4_test.py --model outputs/3a-repair/best`
prints real English sentences (they may not be perfect answers yet).

### Step 3b: teach it to chat (GPU)
```
.venv/bin/python steps/step3_train.py --stage chat
```
**Check after:** `.venv/bin/python steps/step4_test.py --model outputs/3b-chat/best`
gives sensible answers to simple questions ("What is the capital of France?").

### Step 3c: teach it Kataho (GPU, short)
```
.venv/bin/python steps/step3_train.py --stage kataho
```
**Check after:** `.venv/bin/python steps/step4_test.py --model outputs/3c-kataho/best --kataho`
- ALL at least 80%, and screens, codes and searches at least 95%
- the short conversation at the end makes sense
- try your own questions: `steps/step4_test.py --model outputs/3c-kataho/best --ask`

### Step 4: testing
`steps/step4_test.py` is the check for every step above. Its Kataho questions are
never trained on (step 2 keeps them aside), so a good score means the model
understood the facts, not just memorised sentences.

### Step 5: export for the app
Copy `outputs/3c-kataho/best` to the PC with llama.cpp built (see `steps/step5_export.py --help`), then:
```
.venv/bin/python steps/step5_export.py --model outputs/3c-kataho/best
.venv/bin/python steps/step4_test.py --gguf outputs/gguf/kataho-Q4_K_M.gguf --kataho
```
**Check:** the GGUF score is close to step 3c's. Use the smallest file that is.

## Use it in the app (`Kataho_mobile`)
The app must call the model the way it was trained. Today it downloads the stock
SmolLM2 and uses other settings. Change `local_llm_service.dart` and
`model_download_service.dart` to:

| Setting | Value |
|---|---|
| Model file | your `kataho-Q4_K_M.gguf` (hosted by you; new SHA-256 and size) |
| System prompt | exactly `You are the Kataho assistant. Answer questions about Kataho and open screens in the Kataho app. Reply in English.` |
| Temperature | 0 |
| Repeat penalty | 1.0 (off) |
| History | keep it (the model is trained on multi-turn chats); clear it with the existing reset |
| `<action>{...}</action>` | remove from the shown text and run it: `navigate` (route), `navigate_kataho_code` (code on map), `search` (query_type, query) |

## If a stage fails
- **Loss does not go down, or shows `nan`:** lower the learning rate (for example `--learning-rate 2e-4` in 3a) and start the stage again (delete its `outputs/` folder).
- **GPU out of memory:** `--batch-size 8 --gradient-accumulation-steps 4` (same total batch).
- **3a/3b answers are nonsense:** do not continue. Run 3a longer (`--tokens 400e6`).
- **3c: one kind of question fails:** add more ways to ask (and check the answer) in the YAML file, run step 2, then 3c again.
- **3c: good English is lost:** raise `--general-mix` (for example 0.5).
- **Interrupted:** run the same command with `--resume`.

## Rules for the data
- Facts only from the Kataho app or kataho.app; never guess. A question we cannot answer goes in `kataho_unknown` (conversation.yaml).
- Quality over quantity: one correct answer per fact, written for the user, and every question really answered by it.
- Commercially usable sources only: SmolLM2 and smol-smoltalk (Apache-2.0), FineWeb-Edu (ODC-By).
- To confirm with the Kataho team (marked `CONFIRM` in knowledge.yaml): the company name (the app says "Ramlaxman Innovations", the website "Addressgraph Nepal Pvt. Ltd.") and the API prices.
