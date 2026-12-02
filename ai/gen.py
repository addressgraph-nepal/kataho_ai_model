import csv, json, random, re, sys
from collections import Counter
sys.path.insert(0, sys.argv[1])
from faq import FAQ
import glob, importlib.util
for _f in sorted(glob.glob(sys.argv[1] + "/extra/faq_*.py")):
    _spec = importlib.util.spec_from_file_location(_f.split("/")[-1][:-3], _f)
    _m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
    FAQ = FAQ + list(_m.FAQ_EXTRA)

ROUTES_JSON, OUT_DIR = sys.argv[2], sys.argv[3]
# One lakh (100,000) balanced examples is the default training export size.
# Keep this as a constant so smaller smoke-test exports can still be made by
# changing one value when needed.
TARGET = 100000
rng = random.Random(42)
data = json.load(open(ROUTES_JSON))
routes = data["routes"]
ROUTE_BY = {r["route"]: r for r in routes}

rows, seen = [], set()

def norm(q):
    return re.sub(r"[\s?.!,।]+", " ", q.lower()).strip()

def lang_of(q):
    if re.search(r"[ऀ-ॿ]", q):
        return "ne" if not re.search(r"[a-zA-Z]{3,}", re.sub(r"\d", "", q)) else "mixed"
    return "en_or_rom"

ROM_MARK = re.compile(r"\b(kaha|cha|ho|ko|khoj|k|dekhau|khol|ma|laijau|lagideu|parcha|kata)\b")
def detect(q, default):
    if re.search(r"[\u0900-\u097F]", q):
        return "ne" if not re.search(r"[a-zA-Z]{3,}", q) else "mixed"
    return "rom" if ROM_MARK.search(q.lower()) else default

def add(q, lang, cat, intent, target, response, action=None):
    k = norm(q)
    if not k or k in seen:
        return False
    seen.add(k)
    if cat in ("search", "kataho_code") and intent != "faq":
        lang = detect(q, lang)
    rows.append(dict(question=q, lang=lang, category=cat, intent=intent, target=target or "",
                     response=response, action=action or ""))
    return True

def nav_reply(route):
    r = ROUTE_BY[route]
    return r["reply_ne"]

def nav_action(route):
    return json.dumps({"type": "navigate", "route": route})

# ───────────── 1. Navigation (voice routes) ─────────────
EN_T = ["open {a}", "go to {a}", "show {a}", "take me to {a}", "show me {a}", "open the {a} screen", "i want to see {a}",
        "can you open {a}", "please open {a}", "navigate to {a}", "where is {a}", "{a}", "open {a} please", "launch {a}",
        "bring up {a}", "how do i get to {a}", "go to the {a} page", "i need {a}", "jump to {a}", "show my {a}"]
ROM_T = ["{a} khol", "{a} kholdeu", "malai {a} ma laijau", "{a} dekhau", "{a} ma jau", "{a} kholnus", "{a} kholdinus",
         "malai {a} dekhaideu", "{a} ma lagideu", "mero {a} khol", "{a} herna paryo", "{a} kaha cha", "{a} ma laijanus",
         "kripaya {a} kholdinus", "{a} khol na", "{a} ma lejau", "ma {a} herna chahanchu", "{a} page khol", "{a} screen dekhau"]
NE_T = ["{a} खोल", "{a} खोलिदेउ", "मलाई {a} मा लैजाऊ", "{a} देखाऊ", "{a} मा जाऊ", "{a} खोल्नुस्", "{a} खोलिदिनुस्",
        "मलाई {a} देखाइदेउ", "{a} मा लगिदेउ", "मेरो {a} खोल", "{a} हेर्नु छ", "{a} कहाँ छ", "{a} मा लैजानुस्",
        "कृपया {a} खोलिदिनुस्", "{a} देखाउनुस्", "म {a} हेर्न चाहन्छु"]

PER_ROUTE = 22
for r in routes:
    aliases = r["aliases"][:]
    cands = []
    for a in aliases:
        if re.search(r"[ऀ-ॿ]", a):
            cands += [(t.format(a=a), "ne") for t in NE_T]
        else:
            # Romanized Nepali aliases (naksa, bato...) get Nepali templates, English ones get both.
            cands += [(t.format(a=a), "en") for t in EN_T]
            cands += [(t.format(a=a), "rom") for t in ROM_T]
    rng.shuffle(cands)
    # Keep the language mix balanced per route.
    buckets = {"en": [], "rom": [], "ne": []}
    for q, l in cands:
        buckets[l].append((q, l))
    want = {"en": 9, "rom": 7, "ne": 6}
    n = 0
    for l, k in want.items():
        for q, ll in buckets[l]:
            if k <= 0:
                break
            if add(q, ll, "navigation", "navigate", r["route"], nav_reply(r["route"]), nav_action(r["route"])):
                k -= 1; n += 1
    # top up from whatever is left
    for q, l in cands:
        if n >= PER_ROUTE:
            break
        if add(q, l, "navigation", "navigate", r["route"], nav_reply(r["route"]), nav_action(r["route"])):
            n += 1

# ───────────── 2. Kataho code lookups ─────────────
# Word samples: only spellings the app itself uses in help texts/tests, plus
# extra English/Nepali words purely as format examples (see README).
EN_WORDS = ["Laksha", "Niwas", "Album", "Angle", "Lakshya", "Lakhya", "Makhya", "Sundar", "Basti", "Hari", "Ram", "Shanti",
            "Pragati", "Kamal", "Nagar", "Tole", "Marga", "Chowk", "Bazar", "Pokhari"]
NE_WORDS = ["अखण्ड", "अगुवा", "लक्ष्य", "निवास", "सुन्दर", "बस्ती", "शान्ति", "प्रगति", "कमल", "नगर", "टोल", "चोक"]
DEV = str.maketrans("0123456789", "०१२३४५६७८९")

def mk_code(script):
    p = f"{rng.randint(1, 14):02d}"
    s = f"{rng.randint(0, 7999):04d}"
    if script == "en":
        w1, w2 = rng.sample(EN_WORDS, 2)
        return f"{p} {w1} {w2} {s}", f"{p} {w1} {w2} {s}"
    w1, w2 = rng.sample(NE_WORDS, 2)
    return f"{p.translate(DEV)} {w1} {w2} {s.translate(DEV)}", f"{p} {w1} {w2} {s}"

CODE_EN_T = ["{c}", "show {c}", "find {c}", "where is {c}", "search {c}", "take me to {c}", "open {c} on the map",
             "navigate to kataho code {c}", "locate {c}", "kataho code {c}", "show me {c} on map", "go to {c}",
             "what place is {c}", "find the address {c}", "how do i reach {c}"]
CODE_ROM_T = ["{c} dekhau", "{c} kaha ho", "{c} ma laijau", "{c} khojideu", "kataho code {c} khol", "{c} naksa ma dekhau",
              "malai {c} ma lagideu", "{c} kata parcha"]
CODE_NE_T = ["{c} देखाऊ", "{c} कहाँ हो", "{c} मा लैजाऊ", "कताहो कोड {c} खोज", "{c} नक्सामा देखाऊ", "मलाई {c} मा लगिदेउ",
             "{c} खोजिदिनुस्", "{c} कता पर्छ"]

def code_reply(canon):
    return f"ठीक छ, {canon} को नक्सामा लैजाँदैछु।"

def add_code(q, lang, canon, note=""):
    return add(q, lang, "kataho_code", "kataho_code_lookup", canon, code_reply(canon),
               json.dumps({"type": "navigate_kataho_code", "route": "tab:map", "code": canon}, ensure_ascii=False))

for _ in range(110):
    c, canon = mk_code("en"); t = rng.choice(CODE_EN_T); add_code(t.format(c=c), "en", canon)
for _ in range(50):
    c, canon = mk_code("en"); t = rng.choice(CODE_ROM_T); add_code(t.format(c=c.lower()), "rom", canon)
for _ in range(60):
    c, canon = mk_code("ne"); t = rng.choice(CODE_NE_T); add_code(t.format(c=c), "ne", canon)
# Spoken/typed noise: dropped leading zeros, lowercase, punctuation, Devanagari digits with English words.
for _ in range(30):
    p, s = rng.randint(1, 14), rng.randint(1, 999)
    w1, w2 = rng.sample(EN_WORDS, 2)
    canon = f"{p:02d} {w1} {w2} {s:04d}"
    variants = [f"{p} {w1.lower()} {w2.lower()} {s}", f"{p}-{w1}-{w2}-{s}", f"{str(p).translate(DEV)} {w1} {w2} {str(s).translate(DEV)}",
                f"kataho code: {p}, {w1} {w2}, {s}"]
    q = rng.choice(variants)
    add(q, "en", "kataho_code", "kataho_code_lookup_fuzzy", canon, f"के तपाईं {canon} को नक्सामा जान चाहनुहुन्छ?",
        json.dumps({"type": "confirm_kataho_code", "code": canon}, ensure_ascii=False))
# Known "not found" style inputs.
for q in ["09 nopeword niwas 0909", "12 xyzzy album 0123", "show 05 blah blah 1234", "99 qqq www 0001", "find 03 foo bar 7777"]:
    add(q, "en", "kataho_code", "kataho_code_not_found", "", "माफ गर्नुहोस्, यो कताहो कोड फेला परेन।",
        json.dumps({"type": "none"}))

# ───────────── 3. Other search inputs ─────────────
def plus():
    a = "23456789CFGHJMPQRVWX"
    return "7MV" + "".join(rng.choice(a) for _ in range(5)) + "+" + "".join(rng.choice(a) for _ in range(3))

PLACES = ["Lazimpat", "Pashupati Temple", "Thamel", "Baneshwor", "Patan Durbar Square", "Boudhanath", "Swayambhu", "Kalanki",
          "Koteshwor", "Lakeside Pokhara", "Bhaktapur Durbar Square", "Chabahil", "Maharajgunj", "Jawalakhel", "Butwal", "Biratnagar",
          "Dharan", "Chitwan", "Janakpur", "Nepalgunj", "Ratnapark", "New Road", "Kirtipur", "Balaju", "Gongabu"]
PLATES = ["Ram Niwas", "Hari Niwas", "Sundar Basti", "Shanti Kunja", "Laxmi Sadan", "Gita Bhawan", "Krishna Niwas"]
search_reply = "ठीक छ, तपाईंलाई खोजमा लैजाँदैछु।"
sact = lambda kind, v: json.dumps({"type": "search", "route": "/search", "query_type": kind, "query": v}, ensure_ascii=False)
for _ in range(30):
    p = plus(); add(rng.choice(["{0}", "find plus code {0}", "where is {0}", "search {0}", "{0} kaha ho", "{0} खोज"]).format(p),
                    "en", "search", "search_plus_code", p, search_reply, sact("plus_code", p))
for _ in range(30):
    lat, lng = round(rng.uniform(26.4, 30.4), 8), round(rng.uniform(80.1, 88.2), 8)
    v = f"{lat:.8f},{lng:.8f}"
    add(rng.choice(["{0}", "show {0}", "find location {0}", "what is the kataho code of {0}", "{0} ko kataho code k ho", "{0} नक्सामा देखाऊ"]).format(v),
        "en", "search", "search_lat_lng", v, search_reply, sact("lat_lng", v))
for _ in range(30):
    k = f"{rng.randint(1,14):02d}-{rng.randint(1,400):03d}-{rng.randint(1,400):03d}-{rng.randint(0,7999):04d}"
    v = k if rng.random() < .6 else k.replace("-", "")
    add(rng.choice(["{0}", "find KID {0}", "search kataho id {0}", "KID {0} kaha ho", "KID {0} खोज"]).format(v),
        "en", "search", "search_kid", v, search_reply, sact("kid", v))
for pl in PLACES:
    for t in rng.sample(["search {0}", "find {0}", "where is {0}", "{0} kaha cha", "{0} कहाँ छ", "show {0} on map", "kataho code of {0}"], 3):
        add(t.format(pl), "en", "search", "search_location", pl, search_reply, sact("location", pl))
for pl in PLATES:
    for t in ["find plate {0}", "search plate {0}", "{0} plate kaha cha"]:
        add(t.format(pl), "en", "search", "search_plate", pl, search_reply, sact("plate", pl))

# ───────────── 4. FAQ / knowledge ─────────────
PREF_EN = ["", "Hey Kataho, ", "Can you tell me: ", "Quick question: ", "Please tell me, "]
PREF_ROM = ["", "kataho, ", "malai bhannus, ", "ek chin, "]
PREF_NE = ["", "कताहो, ", "मलाई भन्नुस्, ", "एउटा प्रश्न: "]
for f in FAQ:
    act = json.dumps({"type": "offer_navigate", "route": f["route"]}) if f["route"] else json.dumps({"type": "answer"})
    for lang, qs, ans, prefs in [("en", f["en"], f["answer_en"], PREF_EN), ("ne", f["ne"], f["answer_ne"], PREF_NE),
                                 ("rom", f["rom"], f["answer_ne"], PREF_ROM)]:
        for q in qs:
            add(q, lang, f["cat"], "faq", f["route"], ans, act)
            # one paraphrase-with-prefix per question
            p = rng.choice(prefs[1:])
            qq = p + (q[0].lower() + q[1:] if lang == "en" else q)
            add(qq, lang, f["cat"], "faq", f["route"], ans, act)

# ───────────── 5. Dialogue: yes/no, greetings, out of scope ─────────────
YES = ["ho", "हो", "yes", "yeah", "ok", "okay", "hunchha", "huncha", "हुन्छ", "ho ho", "thik cha", "ठीक छ", "sure", "jau", "हो जाऊ", "la", "हस्", "has"]
NO = ["hoina", "होइन", "no", "nope", "pardaina", "पर्दैन", "nai", "chaidaina", "चाहिँदैन", "not now", "naii", "हैन", "haina"]
for y in YES:
    add(y, lang_of(y) if lang_of(y) == "ne" else "rom", "dialogue", "confirm_yes", "", "(पहिले सोधिएको स्क्रिनमा लैजाने)", json.dumps({"type": "confirm", "value": True}))
for n_ in NO:
    add(n_, lang_of(n_) if lang_of(n_) == "ne" else "rom", "dialogue", "confirm_no", "", "ठीक छ। कृपया फेरि भन्नुहोस् वा टाइप गर्नुहोस्।", json.dumps({"type": "confirm", "value": False}))
GREET = ["hi", "hello", "namaste", "नमस्ते", "namaskar", "नमस्कार", "hey", "good morning", "subha prabhat", "शुभ प्रभात", "k cha", "के छ"]
greet_ans = "नमस्ते! म तपाईंलाई एपको स्क्रिनमा लैजान सक्छु। माइक थिचेर भन्नुहोस् वा टाइप गर्नुहोस्। जस्तै: \"मलाई सेटिङमा लैजाऊ\"।"
for g in GREET:
    add(g, "ne" if lang_of(g) == "ne" else "rom", "dialogue", "greeting", "", greet_ans, json.dumps({"type": "answer"}))
for t in ["thank you", "thanks", "dhanyabad", "धन्यवाद", "bye", "ok thanks", "thank you so much"]:
    add(t, "ne" if lang_of(t) == "ne" else "rom", "dialogue", "thanks", "", "धन्यवाद! अरू केही चाहिए भन्नुहोस्।", json.dumps({"type": "answer"}))
OOS = ["what's the weather today", "tell me a joke", "play some music", "book a taxi", "order food", "what is the dollar rate",
       "who won the football match", "send money to my friend", "call my mom", "set an alarm", "aaja mausam kasto cha",
       "gana bajau", "आजको मौसम कस्तो छ", "गीत बजाऊ", "write my homework", "what is the capital of france", "translate this to english",
       "open facebook", "open youtube", "how old are you", "bitcoin price", "khana order gar", "taxi bolau", "joke sunau",
       "what is love", "turn on bluetooth", "increase the volume", "भोलि पानी पर्छ?", "share market kasto cha", "cricket score"]
oos_ans = "माफ गर्नुहोस्, म कताहो एपका स्क्रिन खोल्न र कताहो कोड देखाउन मात्र सक्छु।"
for q in OOS:
    add(q, "ne" if lang_of(q) == "ne" else "en", "out_of_scope", "out_of_scope", "", oos_ans, json.dumps({"type": "none"}))

# Ambiguous one-worders that should trigger a confirmation, not navigation.
AMB = [("scan", "action:qr_scan"), ("store", "/tag-store-maps-screen"), ("request", "/user-request"), ("list", "/plate_list_screen"),
       ("history", "/tag-scan-screen"), ("number", "/sos-numbers"), ("code", "/search"), ("location", "tab:saved"),
       ("station", "/evcs-screen"), ("report", "/bug-report"), ("money", "/redeem-cashout"), ("plan", "/my-subscriptions")]
for q, rt in AMB:
    add(q, "en", "navigation", "navigate_confirm", rt, f"के तपाईं {ROUTE_BY[rt]['name_ne']} मा जान चाहनुहुन्छ?",
        json.dumps({"type": "confirm_navigate", "route": rt}))

# ───────────── 6. Top up to TARGET with varied navigation phrasings ─────────────
# The original generator had only a few dozen extra templates and therefore
# could never reach a large export. These are composable, natural requests;
# they vary wording without changing the route label or inventing answers.
EN_ACTIONS = [
    "open {a}", "show {a}", "display {a}", "bring up {a}", "launch {a}",
    "take me to {a}", "navigate to {a}", "go to {a}", "let me see {a}",
    "help me find {a}", "i want to see {a}", "i need to visit {a}",
    "i would like to open {a}", "can i see {a}", "where can i find {a}",
    "please take me to {a}", "please show me {a}", "could you open {a}",
    "could you show {a}", "would you open {a}", "get me to {a}",
    "switch to {a}", "go back to {a}", "find the {a} page", "open the {a} screen",
]
EN_ENDINGS = ["", " please", " for me", " now", " in the app", " in Kataho",
              " when you can", " right away", " on my phone", " from the menu"]
ROM_ACTIONS = [
    "{a} khol", "{a} kholdeu", "{a} dekhau", "{a} ma jau", "{a} ma lagideu",
    "malai {a} ma laijau", "malai {a} dekhaideu", "{a} herna paryo",
    "{a} kholnus", "{a} kholdinus", "{a} ko page khol", "{a} tira lagideu",
    "{a} kaha cha", "{a} chahiyo", "ma {a} herna chahanchu", "{a} ma janu cha",
    "kripaya {a} kholdinus", "ekchin {a} khol", "{a} wala screen khol", "{a} khojideu",
]
ROM_ENDINGS = ["", " na", " hai", " please", " malai", " ekchin", " aba", " dinus", " ta", " hola"]
NE_ACTIONS = [
    "{a} खोल", "{a} खोलिदेउ", "{a} देखाऊ", "{a} मा जाऊ", "{a} मा लैजाऊ",
    "मलाई {a} मा लैजानुस्", "मलाई {a} देखाइदेउ", "{a} हेर्नु छ", "{a} खोल्नुस्",
    "{a} खोलिदिनुस्", "{a} को पेज खोल", "कृपया {a} खोलिदिनुस्", "{a} कहाँ छ",
    "{a} चाहियो", "म {a} हेर्न चाहन्छु", "{a} मा जानु छ", "{a} खोजिदिनुस्",
]
NE_ENDINGS = ["", " कृपया", " न", " है", " अब", " दिनुस्", " त", " खोल्नुस्"]

pool = []
for r in routes:
    for a in r["aliases"]:
        if re.search(r"[ऀ-ॿ]", a):
            # Devanagari aliases are already covered by the dedicated Nepali
            # templates below; mixing scripts makes poor speech-training data.
            continue
        pool += [(action.format(a=a) + ending, "en", r["route"])
                 for action in EN_ACTIONS for ending in EN_ENDINGS]
        pool += [(action.format(a=a) + ending, "rom", r["route"])
                 for action in ROM_ACTIONS for ending in ROM_ENDINGS]
        pool += [(action.format(a=a) + ending, "ne", r["route"])
                 for action in NE_ACTIONS for ending in NE_ENDINGS]
rng.shuffle(pool)
for q, l, rt in pool:
    if len(rows) >= TARGET:
        break
    add(q, l, "navigation", "navigate", rt, nav_reply(rt), nav_action(rt))

if len(rows) < TARGET:
    raise RuntimeError(f"Generator produced only {len(rows):,} unique rows; need {TARGET:,}")

rng.shuffle(rows)
for i, r in enumerate(rows, 1):
    r["id"] = f"kq{i:04d}"
cols = ["id", "question", "lang", "category", "intent", "target", "response", "action"]
with open(f"{OUT_DIR}/kataho_questions.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps({c: r[c] for c in cols}, ensure_ascii=False) + "\n")
with open(f"{OUT_DIR}/kataho_questions.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows({c: r[c] for c in cols} for r in rows)
# Chat format for fine-tuning.
SYS = "You are the Kataho app assistant. Reply in Nepali. Open app screens, show Kataho codes on the map, or answer questions about Kataho. If the request is outside the app, say so."
with open(f"{OUT_DIR}/kataho_chat.jsonl", "w") as fh:
    for r in rows:
        assistant = r["response"] + (f"\n<action>{r['action']}</action>" if r["action"] else "")
        fh.write(json.dumps({"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": r["question"]},
                                           {"role": "assistant", "content": assistant}]}, ensure_ascii=False) + "\n")
# Knowledge base for RAG / system prompt.
from collections import defaultdict
kb = defaultdict(list)
for f in FAQ:
    kb[f["cat"]].append(f)
with open(f"{OUT_DIR}/kataho_knowledge_base.md", "w") as fh:
    fh.write("# Kataho app knowledge base\n\nGenerated from the app's code and strings. One entry per topic.\n")
    for cat in sorted(kb):
        fh.write(f"\n## {cat}\n")
        for f in kb[cat]:
            fh.write(f"\n### {f['en'][0]}\n")
            if f["route"]:
                fh.write(f"Screen: `{f['route']}`\n\n")
            fh.write(f"{f['answer_en']}\n\n{f['answer_ne']}\n")
print(len(rows), "rows,", len(FAQ), "faq topics")
print(Counter(r["category"] for r in rows).most_common())
print(Counter(r["lang"] for r in rows).most_common())
print(Counter(r["intent"] for r in rows).most_common())
