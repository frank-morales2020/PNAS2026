# ============================================================================
# TOPO-2026, Section 6.2: is the routing confusion among SST-2, Rotten Tomatoes and Subjectivity at the
# limit of the data?  (no continual training; reads the 13-task text cache of Sections 5.2 and 6.2)
#
#   gov_mask_tf5 routes only 11% of Rotten Tomatoes, 45% of SST-2 and 60% of Subjectivity test texts to their
#   own task. Those three datasets are built from the same Rotten Tomatoes review sentences. This script asks
#   whether ANY router could do better, with two measurements:
#
#   1. Shared texts. Exact and contained duplicates between the datasets (text normalized to letters and digits,
#      so tokenization and case do not matter): the share of each task's test texts that also occur in another
#      task's data. For such a text the task cannot be read from the input at all.
#   2. Upper bounds on routing. Classifiers that predict the task of a text, trained on the training texts of ALL
#      13 tasks at once - stored data that no continual, task-free method has - and scored on test:
#        frozen  logistic regression on the same frozen Qwen2.5-0.5B features that gov_mask_tf5 routes with
#                (final layer [mean; last token] + mean of the middle layer); weight decay chosen on validation
#        tfidf   linear SVM on word 1-2-grams + character 2-5-grams of the raw text (sees surface style:
#                case, tokenization, punctuation); C chosen on validation
#      Each is reported per task and as the 3-way accuracy within {SST-2, Rotten Tomatoes, Subjectivity}
#      (chance 33%), next to gov_mask_tf5's routing (Section 6.2, identical in all five seeds).
#      If even these bounds stay far from 100% on the three tasks, the confusion is a property of the data.
#      IMDB, Yelp and Amazon (different sources, also confused in Section 6.2) are the control group.
#
#   Same cache, same fixed 80/20 train/validation split and test texts as study7-item7.py (seed 123).
#   Runs on one GPU in minutes (feature extraction); the rest is CPU. TOPO_SMOKE=1: tiny random model and
#   synthetic texts, to test the code on CPU. Cache path: TOPO_CACHE=... (default: as the paper's scripts).
# ============================================================================
import os, re, json, time
import numpy as np
import torch
import torch.nn.functional as F

SMOKE = os.environ.get("TOPO_SMOKE") == "1"
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
SEED, VAL_FRACTION, MAX_LEN, EVAL_BATCH = 123, 0.2, 128, 64
N_POOL, N_TEST = 4000, 1000
WD_GRID, C_GRID = [1e-4, 1e-3, 1e-2], [0.1, 0.3, 1.0]
SHARED = ["Sentiment (SST-2)", "Movie review (Rotten Tomatoes)", "Subjectivity"]
CONTROL = ["Movie review (IMDB)", "Business review (Yelp)", "Product review (Amazon)"]
SHORT = {"Sentiment (SST-2)": "SST-2", "Movie review (Rotten Tomatoes)": "Rotten Tomatoes",
         "Subjectivity": "Subjectivity", "Movie review (IMDB)": "IMDB", "Business review (Yelp)": "Yelp",
         "Product review (Amazon)": "Amazon"}
# gov_mask_tf5's routing in Section 6.2 (% of each task's test texts routed to it; the same in all five seeds)
GOV_ROUTING = {"A": 99, "B": 45, "C": 100, "D": 100, "E": 98, "F": 78, "G": 100, "H": 98, "I": 60, "J": 92,
               "K": 99, "L": 11, "M": 96}

try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")
CACHE_CANDIDATES = [os.environ.get("TOPO_CACHE", ""), f"./text_cache/text_tasks_p{N_POOL}_t{N_TEST}.json",
                    f"/content/drive/MyDrive/TOPO2026/text_cache/text_tasks_p{N_POOL}_t{N_TEST}.json"]
SAVE_DIR = "./topo_text13_taskfree_limit"
if not SMOKE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        SAVE_DIR = "/content/drive/MyDrive/TOPO2026/topo_text13_taskfree_limit"
    except Exception:
        pass
else:
    SAVE_DIR = "./smoke_text13_taskfree_limit"
RES_PATH = os.path.join(SAVE_DIR, "results_limit_shared_source.json")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None


# ---------------------------------------------------------------------------- data
def smoke_tasks():
    """13 synthetic tasks; tasks B, L, I draw their texts from ONE shared sentence pool (like the real ones)."""
    rng = np.random.RandomState(SEED)
    words = [f"w{i}" for i in range(300)]
    names = ["News topic (AG News)", SHARED[0], "Wikipedia topic (DBpedia-14)", "Emotion (6)", "Spam (Enron)",
             CONTROL[0], "Question type (TREC)", "News topic (BBC)", SHARED[2], CONTROL[1],
             "Banking intent (77)", SHARED[1], CONTROL[2]]
    shared_pool = [" ".join(rng.choice(words[:60], 12)) for _ in range(600)]
    tasks = {}
    for t, name in enumerate(names):
        topic = words[60 + 18 * (t % 13): 60 + 18 * (t % 13) + 18]

        def gen(n):
            if name in SHARED:
                return [shared_pool[i] for i in rng.randint(len(shared_pool), size=n)], rng.randint(2, size=n).tolist()
            return [" ".join(rng.choice(topic, 12)) for _ in range(n)], rng.randint(2, size=n).tolist()
        tasks[chr(65 + t)] = {"name": name, "n_classes": 2, "pool": gen(200), "test": gen(60)}
    return tasks


def load_cache():
    if SMOKE:
        return smoke_tasks()
    for p in CACHE_CANDIDATES:
        if p and os.path.exists(p):
            print(f"   text cache: {p}")
            return json.load(open(p))
    raise FileNotFoundError("text cache not found; set TOPO_CACHE=/path/to/text_tasks_p4000_t1000.json")


def splits(raw):
    """Same fixed split as study7-item7.py: pool -> 80% train / 20% validation (permutation seed SEED + ord(task))."""
    out = {}
    for t, d in raw.items():
        texts, ys = d["pool"]
        perm = np.random.RandomState(SEED + ord(t[0])).permutation(len(ys))
        nv = int(VAL_FRACTION * len(ys))
        out[t] = {"name": d["name"], "train": [texts[i] for i in perm[nv:]], "val": [texts[i] for i in perm[:nv]],
                  "test": list(d["test"][0])}
    return out


# ---------------------------------------------------------------------------- 1. shared texts
def norm(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def shared_texts(D, letters):
    """For each task u and each other task v: share of u's test texts equal to, or contained in, a text of v
    (v's pool and test), and share of u's test texts that contain a text of v of at least 20 characters."""
    keys = {u: {s: [norm(x) for x in D[u][s]] for s in ("train", "val", "test")} for u in letters}
    out = {}
    for u in letters:
        test = keys[u]["test"]
        for v in letters:
            if v == u:
                continue
            allv = keys[v]["train"] + keys[v]["val"] + keys[v]["test"]
            setv, big = set(allv), "\x00".join(allv)
            longv = [x for x in set(allv) if len(x) >= 20]
            exact = np.mean([x in setv for x in test]) * 100
            inside = np.mean([len(x) >= 20 and x in big for x in test]) * 100
            bigu = "\x00".join(test)
            contains = sum(1 for y in longv if y in bigu)        # texts of v found inside u's test texts
            out[f"{u}->{v}"] = {"exact": exact, "contained_in_other": inside, "other_texts_inside": contains}
    return out


# ---------------------------------------------------------------------------- 2a. frozen-feature bound
def load_lm():
    if SMOKE:
        from transformers import Qwen2Config, Qwen2Model
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
        return Qwen2Model(cfg).to(device).eval(), None
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return AutoModel.from_pretrained(MODEL_NAME, token=HF_TOKEN).float().to(device).eval(), tok


def encode_texts(tok, texts):
    if tok is None:                                       # smoke: one id per word
        return [[(sum(map(ord, w)) % 500) + 10 for w in s.split()][:MAX_LEN] for s in texts]
    return tok(texts, truncation=True, max_length=MAX_LEN, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def frozen_features(lm, tok, texts):
    """The frozen base model's features, as gov_mask_tf5's routing: final [mean; last token] and middle-layer mean."""
    ids_all = encode_texts(tok, texts)
    pad = tok.pad_token_id if tok is not None else 0
    out = []
    for i in range(0, len(ids_all), EVAL_BATCH):
        b = ids_all[i:i + EVAL_BATCH]
        L = max(1, max(len(x) for x in b))
        ids = torch.full((len(b), L), pad, dtype=torch.long)
        mask = torch.zeros((len(b), L), dtype=torch.long)
        for j, x in enumerate(b):
            if len(x):
                ids[j, :len(x)] = torch.tensor(x); mask[j, :len(x)] = 1
        ids, mask = ids.to(device), mask.to(device)
        ctx = torch.autocast(device.type, dtype=AMP) if AMP else torch.autocast("cpu", enabled=False)
        with ctx:
            o = lm(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        m = mask.unsqueeze(-1).float()
        h = o.last_hidden_state.float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        last = h[torch.arange(h.size(0), device=device), (mask.sum(1) - 1).clamp(min=0)]
        hm = o.hidden_states[len(lm.layers) // 2].float()
        out.append(torch.cat([mean, last, (hm * m).sum(1) / m.sum(1).clamp(min=1.0)], -1).cpu())
    return torch.cat(out)


def train_logreg(Xtr, ytr, n_cls, wd, epochs=60):
    """Multinomial logistic regression on standardized features (GPU, AdamW, minibatches)."""
    torch.manual_seed(SEED)
    lin = torch.nn.Linear(Xtr.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=wd)
    X, y = Xtr.to(device), ytr.to(device)
    for _ in range(epochs):
        for idx in torch.randperm(len(y), device=device).split(512):
            opt.zero_grad()
            F.cross_entropy(lin(X[idx]), y[idx]).backward()
            opt.step()
    return lin


@torch.no_grad()
def scores_logreg(lin, X):
    return lin(X.to(device)).float().cpu().numpy()


# ---------------------------------------------------------------------------- 2b. surface-text bound
def tfidf_bound(D, order):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_union
    from sklearn.svm import LinearSVC
    tr = [x for t in order for x in D[t]["train"]]
    ytr = np.array([i for i, t in enumerate(order) for _ in D[t]["train"]])
    vec = make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False),
                     TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=False,
                                     max_features=300000))
    Xtr = vec.fit_transform(tr)
    Xv = {t: vec.transform(D[t]["val"]) for t in order}
    Xt = {t: vec.transform(D[t]["test"]) for t in order}
    best = None
    for C in C_GRID:
        clf = LinearSVC(C=C).fit(Xtr, ytr)
        acc = np.mean([(clf.predict(Xv[t]) == i).mean() for i, t in enumerate(order)]) * 100
        print(f"      tfidf C={C:g}: val routing {acc:.2f}%")
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    return {t: best[2].decision_function(Xt[t]) for t in order}, best[1]


# ---------------------------------------------------------------------------- report
def routing_report(S, order, names):
    """S: task -> [test texts, 13] scores. Per task: % of its test texts assigned to it; confusion counts;
    3-way accuracy within {SST-2, Rotten Tomatoes, Subjectivity} (argmax over those three tasks only)."""
    pred = {t: S[t].argmax(1) for t in order}
    per = {t: float((pred[t] == i).mean() * 100) for i, t in enumerate(order)}
    conf = {t: np.bincount(pred[t], minlength=len(order)).tolist() for t in order}
    gi = [order.index(t) for t in order if names[t] in SHARED]
    hit = sum(int((np.array(gi)[S[order[i]][:, gi].argmax(1)] == i).sum()) for i in gi)
    n = sum(len(S[order[i]]) for i in gi)
    return {"per_task": per, "mean": float(np.mean(list(per.values()))), "confusion": conf,
            "three_way_shared": hit / max(n, 1) * 100}


def main():
    t0 = time.time()
    os.makedirs(SAVE_DIR, exist_ok=True)
    D = splits(load_cache())
    order = list(D)
    names = {t: D[t]["name"] for t in order}
    letters_shared = [t for t in order if names[t] in SHARED]
    letters_ctrl = [t for t in order if names[t] in CONTROL]
    res = {"tasks": names, "gov_mask_tf5_routing_section_6_2": GOV_ROUTING}
    print("=" * 80 + "\n🔎 1. SHARED TEXTS (normalized to letters and digits)\n" + "=" * 80)
    for grp, lab in ((letters_shared, "shared-source group"), (letters_ctrl, "control group")):
        st = shared_texts(D, grp)
        res[f"shared_texts_{'shared' if grp is letters_shared else 'control'}"] = st
        print(f"   {lab}: % of u's TEST texts equal to / contained in a text of v | v's texts found inside u's test")
        for k, v in st.items():
            u, w = k.split("->")
            print(f"     {SHORT[names[u]]:16} → {SHORT[names[w]]:16} exact {v['exact']:5.1f}% | contained {v['contained_in_other']:5.1f}%"
                  f" | {v['other_texts_inside']:5d} texts inside")

    print("\n" + "=" * 80 + "\n🧭 2. UPPER BOUNDS ON ROUTING (trained on ALL 13 tasks' training texts at once)\n" + "=" * 80)
    lm, tok = load_lm()
    print(f"   frozen features ({'SMOKE tiny model' if SMOKE else MODEL_NAME}, {device})...")
    X = {t: {s: frozen_features(lm, tok, D[t][s]) for s in ("train", "val", "test")} for t in order}
    del lm
    torch.cuda.empty_cache() if device.type == "cuda" else None
    Xtr = torch.cat([X[t]["train"] for t in order])
    ytr = torch.tensor([i for i, t in enumerate(order) for _ in range(len(X[t]["train"]))])
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
    Z = {t: {s: (X[t][s] - mu) / sd for s in X[t]} for t in order}
    best = None
    for wd in WD_GRID:
        lin = train_logreg((Xtr - mu) / sd, ytr, len(order), wd)
        acc = np.mean([(scores_logreg(lin, Z[t]["val"]).argmax(1) == i).mean() for i, t in enumerate(order)]) * 100
        print(f"      frozen logreg wd={wd:g}: val routing {acc:.2f}%")
        if best is None or acc > best[0]:
            best = (acc, wd, lin)
    lin = best[2]
    rf = routing_report({t: scores_logreg(lin, Z[t]["test"]) for t in order}, order, names)
    rf["weight_decay"] = best[1]
    res["bound_frozen_logreg"] = rf
    print("   surface text (word + character n-grams)...")
    pt, C = tfidf_bound(D, order)
    rt = routing_report(pt, order, names)
    rt["C"] = C
    res["bound_tfidf_svm"] = rt

    print("\n   % of each task's TEST texts routed to its own task:")
    print(f"   {'task':34} {'gov_mask_tf5':>12} {'frozen bound':>13} {'tfidf bound':>12}")
    for t in order:
        tag = "  ← shared source" if names[t] in SHARED else ("  ← control" if names[t] in CONTROL else "")
        print(f"   {t} {names[t][:32]:32} {GOV_ROUTING.get(t, float('nan')) if not SMOKE else float('nan'):12.0f} "
              f"{rf['per_task'][t]:13.1f} {rt['per_task'][t]:12.1f}{tag}")
    print(f"   {'mean':34} {np.mean(list(GOV_ROUTING.values())) if not SMOKE else float('nan'):12.1f} "
          f"{rf['mean']:13.1f} {rt['mean']:12.1f}")
    print(f"\n   3-way accuracy within {{SST-2, Rotten Tomatoes, Subjectivity}} (chance 33.3%): "
          f"frozen bound {rf['three_way_shared']:.1f}% | tfidf bound {rt['three_way_shared']:.1f}%")
    for lab, r in (("frozen bound", rf), ("tfidf bound", rt)):
        C_ = np.array([r["confusion"][t] for t in order])
        pairs = sorted(((C_[i, j], order[i], order[j]) for i in range(len(order)) for j in range(len(order)) if i != j),
                       reverse=True)[:6]
        print(f"   {lab}, most frequent confusions: " + ", ".join(
            f"{SHORT.get(names[a], a)}→{SHORT.get(names[b], b)} {n}" for n, a, b in pairs))
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(RES_PATH, "w"), indent=1)
    print(f"\n   💾 {RES_PATH} | {res['seconds']}s")


if __name__ == "__main__":
    main()