# ============================================================================
# TOPO-2026: 13-TASK TASK-FREE BENCHMARK (class-incremental, NO task ID at test time)
#   The same 13 text datasets and the same cached samples as the 13-task task-ID paper
#   (topo_text_all.py: 4,000-text pool per task -> 80 % train / 20 % validation; 1,000 test texts),
#   learned one after another. Every class of every task gets its own global label (126 in total);
#   at test time each text is classified among ALL classes seen so far, with no task ID.
#
#   Methods (same model Qwen/Qwen2.5-0.5B, same data, same seeds 123-127):
#     bp        plain fine-tuning (embeddings + last 4 blocks + norm + one shared head over all classes)
#     ewc       Elastic Weight Consolidation (online, diagonal Fisher)          λ on validation
#     si        Synaptic Intelligence                                            λ on validation
#     replay    100 stored texts per finished task, mixed into each batch (keeps past data)
#     hope_cms  HOPE-like Continuum Memory System (after Behrouz et al. 2025, Nested Learning): MLP
#               memory levels updated every C^l steps (gradients accumulated); C on validation.
#               NOT the full HOPE architecture (no official code exists).
#     gov_mask_tf5  frozen Qwen; each task owns MLP units of the last 4 blocks chosen by CBP contribution
#               utility; budget = the size with the best validation accuracy, at most an equal share of
#               the free units; a head per task; owned units frozen (forgetting with task ID = 0).
#               No task ID at test: each task keeps only summary statistics of its own training texts
#               (class means / k-means prototypes + shrunk covariance, in its own, frozen and middle-
#               layer features; no texts); routing rule chosen on validation from 17 candidates.
#
#   VALIDATION (seed offset 999, never test): EWC/SI λ and CMS C on a reduced training set
#   (VAL_TRAIN_PER_TASK texts per task, to keep 13-task grids affordable); gov_mask budgets and rule
#   on the full training set (its budget depends on the data size by design).
#   NOTE: five tasks are binary sentiment (SST-2, IMDB, Yelp, Rotten Tomatoes, Amazon) and two are news
#   topic (AG News, BBC). Without a task ID, a "positive" movie review may belong to SST-2 or Rotten
#   Tomatoes (same source); every method faces this. Routing confusion per task is reported.
#   Metrics (test, all classes): ACC = mean final acc over tasks | PLAST = acc right after learning |
#   FGT = mean over tasks 1..12 of (max earlier - final) | ACC with task ID = reference.
#   TOPO-2026 certification per seed: last task's accuracy >= 85% AND FGT <= 10%.
#   Resumable (Drive). HF token: Colab Secrets (HF_TOKEN). GPU: A100 40 GB (long run: see the log times).
#   HF: the gov_mask_tf5 model of seed 123 is exported (model.safetensors + loader + model card), reloaded and
#   checked against the run, then uploaded to HF_REPO_ID; the model card gets the 5-seed table at the end.
#   Fast routing: when the routing rule uses frozen features only (the chosen rule does), a text needs 2 forward
#   passes (frozen pass to route, chosen task's units to classify) instead of 1 + number of tasks; same predictions.
#   A newer loader is checked on the exported model and re-uploaded at the end of the run.
#   ITEM 7 (default; TOPO_ITEM=6 = item 6): top-K routing + head confidence for gov_mask_tf5, (K, w) chosen on
#   validation with an FGT guard; reuses item 6's choices and baseline results; saves to <item 6 folder>_item7.
# ============================================================================
import os, sys, json, copy, math, random, time, logging, warnings
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("TOPO_SMOKE") == "1"   # tiny random model + synthetic data: code test only
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
METHODS = ["bp", "ewc", "si", "replay", "hope_cms", "gov_mask_tf5"]
SEED, N_RUNS = 123, 5
N_POOL_PER_TASK, N_TEST_PER_TASK, VAL_FRACTION = 4000, 1000, 0.2   # as the 13-task task-ID paper
VAL_TRAIN_PER_TASK = 1000                     # EWC/SI/CMS grids: training texts per task (validation only)
MAX_LEN, BATCH, EVAL_BATCH = 128, 16, 64
MAX_EPOCHS, PATIENCE = 5, 2
LR_LM, LR_HEAD, LR_MASK = 2e-5, 1e-3, 1e-4
N_TRAIN_LAYERS = 4
LAMBDA_GRID = [1e3, 1e4, 1e5]                 # EWC, SI (the 2-task choices were 1e4 and 1e5)
CMS_PERIODS = [4, 8]                          # HOPE-like C (2-task choice: 8)
FIXED_CHOICES = {}                            # e.g. {"ewc": 1e4, "si": 1e5, "hope_cms": 8} to skip those grids
EWC_FISHER_SAMPLES, SI_XI, REPLAY_PER_TASK = 256, 0.1, 100
UTIL_SAMPLE = 256
AUTO_K0, AUTO_K_STEP, AUTO_TOL_MIN, AUTO_Z, AUTO_K_RESERVE = 16, 4, 0.002, 1.0, 16   # budgets 16, 64, 256, ...
K_PROTO = 4
TF5_RULES = ["maha_cal", "rmaha_cal", "ml_maha_cal", "maha_cal+msp", "rmaha_cal+msp", "ml_maha_cal+msp",
             "fmaha", "fmaha_cal", "fmaha_cal+maha_cal", "mmaha", "mmaha_cal", "mmaha_cal+fmaha_cal",
             "mmaha_cal+maha_cal", "fproto", "fproto_cal", "fproto_cal+fmaha_cal", "vote"]
TF3_RULES = TF5_RULES                         # (name used inside the routing code)
CERT_ACC, CERT_FGT = 85.0, 10.0               # TOPO-2026: last task >= 85 %, FGT <= 10 %
TASKS, N_CLASSES = [], 0                      # filled after loading: (task, name, global class ids)
SOURCES = {}                                  # task -> dataset source string (for the HF model card)

try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")
SAVE_DIR, CACHE_DIR = "./topo_text13_taskfree", "./text_cache"
try:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE_DIR = "/content/drive/MyDrive/TOPO2026/topo_text13_taskfree"
    CACHE_DIR = "/content/drive/MyDrive/TOPO2026/text_cache"          # same cache as topo_text_all.py
except Exception:
    pass
if SMOKE:
    N_RUNS, N_POOL_PER_TASK, N_TEST_PER_TASK, MAX_EPOCHS, VAL_TRAIN_PER_TASK = 2, 120, 60, 1, 60
    LAMBDA_GRID, CMS_PERIODS = [1e2, 1e5], [2]
    AUTO_K0, AUTO_K_RESERVE, UTIL_SAMPLE = 4, 2, 32
    SAVE_DIR, CACHE_DIR = "./smoke_text13_taskfree", "./smoke_text13_cache"
# ITEM 7 (default): routing v3 decision on top of item 6. Item 6's validation choices (budgets, rule) and its baseline
# results are REUSED (read from item 6's results.json, never changed); only gov_mask_tf5 is retrained (same seeds,
# same budgets) and evaluated with the decision below. TOPO_ITEM=6 runs item 6 itself.
#   decision: the K most familiar tasks under the item-6 rule stay candidates (K = 1, 2, 3); the winner maximizes
#   familiarity + w * log p(predicted class | its head), or the head confidence alone (w = "head"). K = 1 = item 6.
#   (K, w) chosen on VALIDATION (seed offset 999): best val ACC among settings whose val FGT is not above
#   item 6's rule (K = 1) + FGT_GUARD points.
ITEM = os.environ.get("TOPO_ITEM", "7")
K_GRID, W_GRID, FGT_GUARD = [1, 2, 3], [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, "head"], 0.0
ITEM6_DIR = SAVE_DIR
if ITEM == "7":
    SAVE_DIR = SAVE_DIR + "_item7"
RES_PATH = os.path.join(SAVE_DIR, "results.json")
# Hugging Face export of the gov_mask_tf5 model of one seed (owned-unit changes, heads, routing statistics,
# loader, README); reloaded and checked against the run before upload; README refreshed with the 5-seed table.
EXPORT, EXPORT_RUN, HF_PRIVATE = True, 0, False          # EXPORT_RUN 0 = seed 123
HF_REPO_ID = None if SMOKE else "frankmorales2020/TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks"
EXPORT_DIR = os.path.join(SAVE_DIR, "gov_mask_tf5_export")
if ITEM == "7":
    EXPORT = False                                       # item 7 is a study; the item-6 export / HF repo stay as they are

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
print("=" * 80)
print(f"🔬 13-TASK TASK-FREE (no task ID, all classes) | ITEM {ITEM} | {', '.join(METHODS)}")
print(f"   device {device} | AMP {AMP} | model {MODEL_NAME if not SMOKE else 'SMOKE tiny'} | results {RES_PATH}")
print("=" * 80)


# ============================================================================ data: the 13 tasks
TASK_SPECS = [
    ("A", "News topic (AG News)",          [("fancyzhx/ag_news", None), ("SetFit/ag_news", None)]),
    ("B", "Sentiment (SST-2)",             [("SetFit/sst2", None), ("stanfordnlp/sst2", None)]),
    ("C", "Wikipedia topic (DBpedia-14)",  [("fancyzhx/dbpedia_14", None)]),
    ("D", "Emotion (6)",                   [("dair-ai/emotion", "split"), ("SetFit/emotion", None)]),
    ("E", "Spam (Enron)",                  [("SetFit/enron_spam", None)]),
    ("F", "Movie review (IMDB)",           [("stanfordnlp/imdb", None)]),
    ("G", "Question type (TREC)",          [("CogComp/trec", None), ("SetFit/TREC-QC", None)]),
    ("H", "News topic (BBC)",              [("SetFit/bbc-news", None)]),
    ("I", "Subjectivity",                  [("SetFit/subj", None)]),
    ("J", "Business review (Yelp)",        [("fancyzhx/yelp_polarity", None)]),
    ("K", "Banking intent (77)",           [("PolyAI/banking77", None), ("legacy-datasets/banking77", None)]),
    ("L", "Movie review (Rotten Tomatoes)", [("cornell-movie-review-data/rotten_tomatoes", None)]),
    ("M", "Product review (Amazon)",       [("fancyzhx/amazon_polarity", None)]),
]
# Used in place of any task whose datasets all fail to load
FALLBACK_SPECS = [
    ("N1", "Newsgroups (20)",     [("SetFit/20_newsgroups", None)]),
    ("N2", "Toxic conversations", [("SetFit/toxic_conversations", None)]),
    ("N3", "Tweet sentiment",     [("SetFit/tweet_sentiment_extraction", None)]),
]
LABEL_COLS = ["coarse_label", "label_coarse", "label", "topic"]


def _texts_from(split):
    cols = split.column_names
    for c in ("text", "sentence"):
        if c in cols:
            return [str(x) for x in split[c]]
    parts = [c for c in ("title", "content") if c in cols]
    if not parts:
        raise KeyError(f"no text column in {cols}")
    return [" ".join(str(r[c]) for c in parts) for r in split.select_columns(parts)]


def _load_one(repo, config, seed):
    from datasets import load_dataset
    ds = load_dataset(repo, config, token=HF_TOKEN) if config else load_dataset(repo, token=HF_TOKEN)
    lab = next(c for c in LABEL_COLS if c in ds["train"].column_names)
    test_name = "test" if "test" in ds else "validation"
    out = {}
    for name, split, n in (("pool", ds["train"], N_POOL_PER_TASK), ("test", ds[test_name], N_TEST_PER_TASK)):
        idx = np.random.RandomState(seed).permutation(len(split))[:int(n * 1.2) + 20].tolist()
        split = split.select(idx)                          # sample first: big splits are slow to filter
        split = split.filter(lambda r: r[lab] is not None and int(r[lab]) >= 0)
        split = split.select(range(min(n, len(split))))
        out[name] = (_texts_from(split), [int(v) for v in split[lab]])
    if len(set(out["test"][1])) < 2:
        raise ValueError(f"{repo}: '{test_name}' split has no usable labels")
    # map labels to 0..k-1 using the classes present in the training pool
    classes = sorted(set(out["pool"][1]))
    remap = {c: i for i, c in enumerate(classes)}
    for name in out:
        texts, ys = out[name]
        keep = [i for i, y in enumerate(ys) if y in remap]
        out[name] = ([texts[i] for i in keep], [remap[ys[i]] for i in keep])
    return out, len(classes), f"{repo}{'/' + config if config else ''} [{lab}, test={test_name}]"


def load_text_tasks():
    path = os.path.join(CACHE_DIR, f"text_tasks_p{N_POOL_PER_TASK}_t{N_TEST_PER_TASK}.json")
    if os.path.exists(path):
        print(f"   Loading cached task texts from {path}")
        with open(path) as f:
            return json.load(f)
    tasks, failed = {}, []
    fallbacks = list(FALLBACK_SPECS)
    queue = list(TASK_SPECS)
    while queue and len(tasks) < 13:
        tid, name, cands = queue.pop(0)
        for repo, cfg in cands:
            try:
                data, k, src = _load_one(repo, cfg, SEED)
                tasks[tid] = {"name": name, "source": src, "n_classes": k, **data}
                print(f"   ✅ {tid}: {name:32} {k:3d} classes | {src}")
                break
            except Exception as e:  # noqa: BLE001
                print(f"   ⚠️ {tid}: {repo} failed ({type(e).__name__}: {str(e)[:90]})")
        else:
            failed.append(tid)
            if fallbacks:
                queue.append(fallbacks.pop(0))
    if len(tasks) < 13:
        print(f"   ⚠️ Only {len(tasks)} tasks loaded (failed: {failed}); continuing with these.")
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(tasks, f)
    return tasks


def make_smoke_tasks():
    rng = np.random.RandomState(SEED)
    tasks = {}
    for t in range(13):
        k = 2 + t % 3
        cues = rng.choice(np.arange(20, 400), size=k, replace=False)
        topic = rng.choice(np.arange(400, 500), size=3, replace=False)      # task-specific background tokens

        def gen(n):
            ids, ys = [], []
            for _ in range(n):
                y = rng.randint(k)
                seq = rng.randint(14, 400, size=rng.randint(8, 20)).tolist() + [int(cues[y])] * 3 + list(map(int, topic))
                rng.shuffle(seq); ids.append(seq); ys.append(int(y))
            return ids, ys
        tasks[chr(65 + t)] = {"name": f"synthetic {t}", "source": "synthetic", "n_classes": k,
                              "pool_ids": gen(N_POOL_PER_TASK), "test_ids": gen(N_TEST_PER_TASK)}
    return tasks


def load_all(tok):
    """13 tasks -> token ids, GLOBAL labels (task offset + local label), fixed 80/20 split as the paper."""
    global TASKS, N_CLASSES
    raw = make_smoke_tasks() if SMOKE else load_text_tasks()
    TASKS, off, data = [], 0, {}
    for t, d in raw.items():
        k = int(d["n_classes"])
        TASKS.append((t, d["name"], list(range(off, off + k))))
        SOURCES[t] = d.get("source")
        if SMOKE:
            pool, test = d["pool_ids"], d["test_ids"]
        else:
            enc = lambda texts: tok(texts, truncation=True, max_length=MAX_LEN, add_special_tokens=False)["input_ids"]
            pool, test = (enc(d["pool"][0]), d["pool"][1]), (enc(d["test"][0]), d["test"][1])
        ids, ys = pool[0], [off + y for y in pool[1]]
        perm = np.random.RandomState(SEED + ord(t[0])).permutation(len(ys))
        nv = int(VAL_FRACTION * len(ys))
        va, tr = perm[:nv], perm[nv:]
        data[t] = {"name": d["name"], "train": ([ids[i] for i in tr], [ys[i] for i in tr]),
                   "val": ([ids[i] for i in va], [ys[i] for i in va]), "test": (test[0], [off + y for y in test[1]])}
        off += k
    N_CLASSES = off
    return data


def reduced(data, n):
    """Validation grids only: the first n training texts of each task (fixed order), same validation."""
    return {t: dict(d, train=(d["train"][0][:n], d["train"][1][:n])) for t, d in data.items()}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def collate(id_lists, pad_id):
    L = max(1, max(len(x) for x in id_lists))
    ids = torch.full((len(id_lists), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(id_lists), L), dtype=torch.long)
    for i, x in enumerate(id_lists):
        if len(x):
            ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
    return ids.to(device), mask.to(device)


def load_lm():
    if SMOKE:
        from transformers import Qwen2Config, Qwen2Model
        cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
        set_seed(0)
        return Qwen2Model(cfg), None
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return AutoModel.from_pretrained(MODEL_NAME, token=HF_TOKEN).float(), tok


class Classifier(nn.Module):
    """LM -> [mean pool ; last token] -> ONE shared head over all 4 classes (no task ID)."""
    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        self.head = nn.Linear(2 * lm.config.hidden_size, N_CLASSES)

    def forward(self, ids, mask):
        ctx = torch.autocast(device.type, dtype=AMP) if AMP else torch.autocast("cpu", enabled=False)
        with ctx:
            h = self.lm(input_ids=ids, attention_mask=mask).last_hidden_state
        h, m = h.float(), mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        last = h[torch.arange(h.size(0), device=h.device), (mask.sum(1) - 1).clamp(min=0)]
        return self.head(torch.cat([mean, last], -1))


def trainable(model):
    """name -> param: embeddings + last N_TRAIN_LAYERS blocks + final norm (LM), head separate."""
    lm, P = model.lm, {}
    P["embed_tokens.weight"] = lm.embed_tokens.weight
    L = len(lm.layers)
    for li in range(L - N_TRAIN_LAYERS, L):
        for n, p in lm.layers[li].named_parameters():
            P[f"layers.{li}.{n}"] = p
    for n, p in lm.norm.named_parameters():
        P[f"norm.{n}"] = p
    return P


@torch.no_grad()
def evaluate(model, ids_list, ys, task_classes=None):
    """All-class accuracy (no task ID); with task_classes: argmax restricted to them (task ID given)."""
    model.eval()
    preds = []
    for i in range(0, len(ys), EVAL_BATCH):
        lo = model(*collate(ids_list[i:i + EVAL_BATCH], PAD_ID))
        if task_classes is not None:
            keep = torch.full_like(lo, float("-inf")); keep[:, task_classes] = 0
            lo = lo + keep
        preds.append(lo.argmax(1).cpu())
    return (torch.cat(preds).numpy() == np.array(ys)).mean()


class Importance:
    """EWC (Fisher) or SI (path integral): λ · Σ Ω (θ − θ*)², Ω normalized to mean 1."""
    def __init__(self, kind, params):
        self.kind, self.P = kind, params
        self.omega = {n: torch.zeros_like(p) for n, p in params.items()}
        self.star = None
        if kind == "si":
            self.w = {n: torch.zeros_like(p) for n, p in params.items()}
            self.start = {n: p.detach().clone() for n, p in params.items()}
            self.prev = {n: p.detach().clone() for n, p in params.items()}

    def penalty(self, lam):
        if self.star is None:
            return 0.0
        return lam * sum((self.omega[n] * (p - self.star[n]) ** 2).sum() for n, p in self.P.items()) / self._n

    def before_step(self):          # SI: remember gradient
        if self.kind == "si":
            self.g = {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in self.P.items()}

    def after_step(self):           # SI: path integral −g·Δθ
        if self.kind == "si":
            for n, p in self.P.items():
                if self.g[n] is not None:
                    self.w[n] -= self.g[n] * (p.detach() - self.prev[n])
                self.prev[n] = p.detach().clone()

    def end_task(self, model, train_ids, train_y):
        if self.kind == "ewc":
            F_ = {n: torch.zeros_like(p) for n, p in self.P.items()}
            idx = np.random.permutation(len(train_y))[:EWC_FISHER_SAMPLES]
            model.eval()
            for i in range(0, len(idx), 8):
                b = idx[i:i + 8]
                model.zero_grad(set_to_none=True)
                F.cross_entropy(model(*collate([train_ids[j] for j in b], PAD_ID)),
                                torch.tensor([train_y[j] for j in b], device=device)).backward()
                for n, p in self.P.items():
                    if p.grad is not None:
                        F_[n] += p.grad.detach() ** 2 * len(b)
            new = F_
        else:
            new = {n: self.w[n] / ((p.detach() - self.start[n]) ** 2 + SI_XI) for n, p in self.P.items()}
            for n, p in self.P.items():
                self.w[n].zero_(); self.start[n] = p.detach().clone()
        for n in self.P:
            self.omega[n] += new[n].clamp(min=0)
        tot = sum(o.sum() for o in self.omega.values()); cnt = sum(o.numel() for o in self.omega.values())
        scale = (cnt / tot.clamp(min=1e-12)).item()
        for n in self.P:
            self.omega[n] *= scale
        self._n = cnt
        self.star = {n: p.detach().clone() for n, p in self.P.items()}
        model.zero_grad(set_to_none=True)


class Replay:
    def __init__(self):
        self.ids, self.ys = [], []

    def add(self, ids, ys, rng):
        k = rng.permutation(len(ys))[:REPLAY_PER_TASK]
        self.ids += [ids[i] for i in k]; self.ys += [ys[i] for i in k]

    def batch(self, n, rng):
        k = rng.randint(0, len(self.ys), size=n)
        return [self.ids[i] for i in k], [self.ys[i] for i in k]


class CMSOptimizer:
    """Continuum Memory System: parameter groups (levels) updated at different frequencies.
    Level 0 (every step): embeddings, attention, norms, head, MLP of the LAST block.
    Level l = 1..: MLP of the l-th block below the last, updated every C^l steps with the
    gradient averaged over those steps (accumulated in between)."""
    def __init__(self, model, P, C):
        L = len(model.lm.layers)
        levels = {}
        for n, p in P.items():
            lvl = 0
            if ".mlp." in n:
                li = int(n.split(".")[1])
                lvl = (L - 1) - li                   # last block 0, then 1, 2, 3
            levels.setdefault(lvl, []).append(p)
        levels[0] = levels.get(0, []) + list(model.head.parameters())
        self.groups = []
        for lvl in sorted(levels):
            ps = levels[lvl]
            head_ids = {id(q) for q in model.head.parameters()}
            pg = [{"params": [q for q in ps if id(q) not in head_ids], "lr": LR_LM},
                  {"params": [q for q in ps if id(q) in head_ids], "lr": LR_HEAD}]
            pg = [g for g in pg if g["params"]]
            self.groups.append({"level": lvl, "period": C ** lvl, "params": ps,
                                "opt": torch.optim.AdamW(pg, weight_decay=0.0), "count": 0})
        self.step_n = 0

    def step(self, force=False):
        self.step_n += 1
        for g in self.groups:
            g["count"] += 1
            if force or self.step_n % g["period"] == 0:
                if g["count"] > 0:
                    for p in g["params"]:
                        if p.grad is not None:
                            p.grad /= g["count"]
                    torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
                    g["opt"].step()
                for p in g["params"]:
                    p.grad = None
                g["count"] = 0

    def describe(self):
        return " | ".join(f"level {g['level']}: every {g['period']} steps ({sum(p.numel() for p in g['params']) / 1e6:.1f}M)"
                          for g in self.groups)


class MaskedMLP(nn.Module):
    """Qwen2 MLP, pretrained weights frozen, a trainable change per unit (as in the 13-task paper)."""
    def __init__(self, mlp):
        super().__init__()
        self.act_fn = mlp.act_fn
        self.register_buffer("Wg", mlp.gate_proj.weight.detach().clone())
        self.register_buffer("Wu", mlp.up_proj.weight.detach().clone())
        self.register_buffer("Wd", mlp.down_proj.weight.detach().clone())
        I, H = self.Wg.shape
        self.dg = nn.Parameter(torch.zeros(I, H, device=self.Wg.device))
        self.du = nn.Parameter(torch.zeros(I, H, device=self.Wg.device))
        self.dd = nn.Parameter(torch.zeros(H, I, device=self.Wg.device))
        self.unit_mask, self.rec = None, None

    def forward(self, x):
        m = self.unit_mask
        Wg, Wu, Wd = self.Wg + self.dg * m[:, None], self.Wu + self.du * m[:, None], self.Wd + self.dd * m[None, :]
        h = self.act_fn(F.linear(x, Wg)) * F.linear(x, Wu)
        if self.rec is not None:
            self.rec(h)
        return F.linear(h, Wd)


class MaskModel(nn.Module):
    """Frozen LM; last N_TRAIN_LAYERS MLPs masked per task; one 2-way head per task."""
    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        L = len(lm.layers)
        self.layer_ids = list(range(L - N_TRAIN_LAYERS, L))
        self.mm = {}
        for li in self.layer_ids:
            lm.layers[li].mlp = MaskedMLP(lm.layers[li].mlp).to(device)
            self.mm[li] = lm.layers[li].mlp
        H = lm.config.hidden_size
        self.heads = nn.ModuleDict({t: nn.Linear(2 * H, len(c)) for t, _, c in TASKS}).to(device)
        self.masks = {}                                   # task -> {layer: (I,) 0/1}

    def set_mask(self, masks):
        for li in self.layer_ids:
            self.mm[li].unit_mask = masks[li]

    def encode(self, ids, mask):
        ctx = torch.autocast(device.type, dtype=AMP) if AMP else torch.autocast("cpu", enabled=False)
        with ctx:
            h = self.lm(input_ids=ids, attention_mask=mask).last_hidden_state
        h, m = h.float(), mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        last = h[torch.arange(h.size(0), device=h.device), (mask.sum(1) - 1).clamp(min=0)]
        return torch.cat([mean, last], -1)

    def task_logits(self, ids, mask, t):
        self.set_mask(self.masks[t])
        return self.heads[t](self.encode(ids, mask))


class GovMaskTF:
    """gov_mask training (CBP-utility units, grow-and-verify budget, owned units frozen)."""
    def __init__(self, model):
        self.model = model
        I = model.mm[model.layer_ids[0]].Wg.shape[0]
        self.owner = {li: torch.full((I,), -1, dtype=torch.long, device=device) for li in model.layer_ids}
        self.t, self.k_hist = 0, []

    def owned(self, li):
        return self.owner[li] >= 0

    def base(self):
        return {li: self.owned(li).float() for li in self.model.layer_ids}

    @torch.no_grad()
    def utility(self, ids_list):
        """CBP contribution utility: mean |h - mean h| x sum |outgoing weights| (Dohare et al. 2024)."""
        sample, st, cur = ids_list[:UTIL_SAMPLE], {li: {"n": 0.0, "sum": None, "abs": None} for li in self.model.layer_ids}, {}

        def rec_for(li):
            def rec(h):
                a, s_ = h.float()[cur["mask"].bool()], st[li]
                if cur["pass"] == 0:
                    s_["n"] += a.shape[0]
                    s_["sum"] = a.sum(0) if s_["sum"] is None else s_["sum"] + a.sum(0)
                else:
                    d = (a - s_["sum"] / max(s_["n"], 1.0)).abs().sum(0)
                    s_["abs"] = d if s_["abs"] is None else s_["abs"] + d
            return rec
        self.model.set_mask(self.base())
        for li in self.model.layer_ids:
            self.model.mm[li].rec = rec_for(li)
        self.model.eval()
        try:
            for p_ in (0, 1):
                cur["pass"] = p_
                for i in range(0, len(sample), EVAL_BATCH):
                    ids, mask = collate(sample[i:i + EVAL_BATCH], PAD_ID)
                    cur["mask"] = mask
                    self.model.encode(ids, mask)
        finally:
            for mm in self.model.mm.values():
                mm.rec = None
        u = {}
        for li, mm in self.model.mm.items():
            Wd = mm.Wd + mm.dd * self.owned(li).float()[None, :]
            u[li] = st[li]["abs"] / max(st[li]["n"], 1.0) * Wd.abs().sum(0).float()
        return u

    @torch.no_grad()
    def _reset_free(self):
        for li, mm in self.model.mm.items():
            free = ~self.owned(li)
            mm.dg[free] = 0.0; mm.du[free] = 0.0; mm.dd[:, free] = 0.0

    def _train(self, t, d, rng):
        """Train Δ (free units in this task's mask) + head t; early stopping on validation (task t)."""
        model, head = self.model, self.model.heads[t]
        classes = dict((a, c) for a, _, c in TASKS)[t]
        loc = lambda ys: [classes.index(y) for y in ys]
        (tr_ids, tr_y), (va_ids, va_y) = d["train"], d["val"]
        tr_l = torch.tensor(loc(tr_y), device=device)
        D = [p for mm in model.mm.values() for p in (mm.dg, mm.du, mm.dd)]
        opt = torch.optim.AdamW([{"params": D, "lr": LR_MASK, "weight_decay": 0.0},
                                 {"params": list(head.parameters()), "lr": LR_HEAD, "weight_decay": 0.0}])
        best, wait, state = -1, 0, None
        for ep in range(MAX_EPOCHS):
            model.train()
            perm = rng.permutation(len(tr_y))
            for b in range(0, len(perm), BATCH):
                k = perm[b:b + BATCH]
                loss = F.cross_entropy(model.task_logits(*collate([tr_ids[j] for j in k], PAD_ID), t), tr_l[k])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                for li, mm in model.mm.items():         # owned units never change
                    own = self.owned(li)
                    if own.any():
                        mm.dg.grad[own] = 0; mm.du.grad[own] = 0; mm.dd.grad[:, own] = 0
                torch.nn.utils.clip_grad_norm_(D + list(head.parameters()), 1.0)
                opt.step()
            v = task_acc(model, va_ids, loc(va_y), t)
            if v > best:
                best, wait = v, 0
                state = ([p.detach().clone() for p in D], copy.deepcopy(head.state_dict()))
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        with torch.no_grad():
            for p, q in zip(D, state[0]):
                p.copy_(q)
        head.load_state_dict(state[1])
        return best

    def learn_task(self, t, d, rng, k_fixed=None, pick="smallest"):
        """pick="smallest": smallest budget within noise of the next (gov_mask); "best": the budget with the
        best validation accuracy, at most an equal share of the free units (gov_mask_tf4)."""
        model, n_left = self.model, len(TASKS) - self.t - 1
        n_free = min(int((~self.owned(li)).sum()) for li in model.layer_ids)
        k_max = max(1, n_free - AUTO_K_RESERVE * n_left)
        if pick == "best":
            k_max = max(1, min(k_max, n_free // (n_left + 1)))
        u = self.utility(d["train"][0])
        order = {}
        for li in model.layer_ids:
            v = u[li].clone(); v[self.owned(li)] = -float("inf")
            order[li] = torch.argsort(v, descending=True)          # free units by utility
        head0 = copy.deepcopy(model.heads[t].state_dict())
        grid = [min(int(k_fixed), k_max)] if k_fixed is not None else []
        if k_fixed is None:
            k = AUTO_K0
            while k < k_max:
                grid.append(k); k *= AUTO_K_STEP
            grid.append(k_max)
        n_val, cands, trials, chosen = len(d["val"][1]), [], [], None
        for k in grid:
            self._reset_free()
            model.heads[t].load_state_dict(head0)
            m = {}
            for li in model.layer_ids:
                mk = self.owned(li).clone(); mk[order[li][:k]] = True; m[li] = mk.float()
            model.masks[t] = m
            v = self._train(t, d, rng)
            trials.append((int(k), round(float(v) * 100, 2)))
            cands.append((k, v, ({li: (mm.dg[order[li][:k]].detach().clone(), mm.du[order[li][:k]].detach().clone(),
                                       mm.dd[:, order[li][:k]].detach().clone()) for li, mm in model.mm.items()},
                                 copy.deepcopy(model.heads[t].state_dict()))))
            if len(cands) >= 2 and pick == "smallest":
                best_v = cands[-1][1]
                tol = max(AUTO_TOL_MIN, AUTO_Z * np.sqrt(max(best_v * (1 - best_v), 1e-4) / n_val))
                if cands[-2][1] >= best_v - tol:
                    chosen = cands[-2]; break
        if pick == "best":
            chosen = max(cands, key=lambda c: c[1])                  # ties: the smaller budget
        chosen = chosen or cands[-1]
        k, v, (deltas, hs) = chosen
        with torch.no_grad():
            self._reset_free()
            for li, mm in model.mm.items():
                idx = order[li][:k]
                mm.dg[idx], mm.du[idx], mm.dd[:, idx] = deltas[li]
                self.owner[li][idx] = self.t
        model.masks[t] = self.base()                    # task t: its own and earlier tasks' units
        model.heads[t].load_state_dict(hs)
        self.k_hist.append(int(k)); self.t += 1
        return v, trials


@torch.no_grad()
def task_acc(model, ids_list, local_ys, t):
    """Accuracy of task t's own head with its own units (task ID given): for training/validation."""
    model.eval()
    p = torch.cat([model.task_logits(*collate(ids_list[i:i + EVAL_BATCH], PAD_ID), t).argmax(1).cpu()
                   for i in range(0, len(local_ys), EVAL_BATCH)])
    return (p.numpy() == np.array(local_ys)).mean()


def _gstat(mu, P):
    """Gaussian summary: class means + shrunk precision, plus its whitening (P = W W^T) on the GPU,
    so a Mahalanobis distance is one matmul + a Euclidean distance (fast with 126 classes)."""
    W = torch.linalg.cholesky(P.double()).float()
    M = torch.stack(mu) if isinstance(mu, (list, tuple)) else mu.unsqueeze(0)
    return {"mu": mu, "P": P, "W": W.to(device), "muW": (M @ W).to(device)}


def _min_maha(z, st):
    """Mahalanobis distance of each row of z to the nearest mean of a task (shared shrunk covariance)."""
    zw = z.to(device).float() @ st["W"]
    return torch.cdist(zw, st["muW"]).min(1).values.cpu()


def encode_multi(model, ids, mask):
    """[final features (as encode)] + mean-pooled outputs of the masked blocks before the last one."""
    ctx = torch.autocast(device.type, dtype=AMP) if AMP else torch.autocast("cpu", enabled=False)
    with ctx:
        out = model.lm(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    m = mask.unsqueeze(-1).float()
    h = out.last_hidden_state.float()
    mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
    last = h[torch.arange(h.size(0), device=h.device), (mask.sum(1) - 1).clamp(min=0)]
    feats = [torch.cat([mean, last], -1)]
    for li in model.layer_ids[:-1]:                     # hidden_states[li + 1] = output of block li
        hs = out.hidden_states[li + 1].float()
        feats.append((hs * m).sum(1) / m.sum(1).clamp(min=1.0))
    return feats


@torch.no_grad()
def features_multi(model, ids_list, t):
    """Per-layer features through task t's units, plus its head's max softmax prob; fp32 on CPU."""
    model.eval()
    model.set_mask(model.masks[t])
    F_, C_ = None, []
    for i in range(0, len(ids_list), EVAL_BATCH):
        f = encode_multi(model, *collate(ids_list[i:i + EVAL_BATCH], PAD_ID))
        C_.append(F.softmax(model.heads[t](f[0]), -1).max(1).values.float().cpu())
        f = [x.float().cpu() for x in f]
        F_ = [[x] for x in f] if F_ is None else [a + [x] for a, x in zip(F_, f)]
    return [torch.cat(a) for a in F_], torch.cat(C_)


def _zero_mask(model):
    return {li: torch.zeros(model.mm[li].Wg.shape[0], device=device) for li in model.layer_ids}


def encode_frozen(model, ids, mask):
    """FROZEN base-model features (every task change off): (final [mean; last], mean-pooled block L/2 output)."""
    model.set_mask(_zero_mask(model))
    ctx = torch.autocast(device.type, dtype=AMP) if AMP else torch.autocast("cpu", enabled=False)
    with ctx:
        out = model.lm(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    m = mask.unsqueeze(-1).float()
    h = out.last_hidden_state.float()
    mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
    last = h[torch.arange(h.size(0), device=h.device), (mask.sum(1) - 1).clamp(min=0)]
    hm = out.hidden_states[len(model.lm.layers) // 2].float()
    return torch.cat([mean, last], -1).cpu(), ((hm * m).sum(1) / m.sum(1).clamp(min=1.0)).cpu()


@torch.no_grad()
def base_features(model, ids_list):
    """FROZEN features of a list of texts: (final, mid), fp32 on CPU."""
    model.eval()
    parts = [encode_frozen(model, *collate(ids_list[i:i + EVAL_BATCH], PAD_ID)) for i in range(0, len(ids_list), EVAL_BATCH)]
    return torch.cat([a for a, _ in parts]), torch.cat([b for _, b in parts])


def _raw3(feats, conf, st, fb=None):
    """Raw scores, LOWER = more familiar: maha, rmaha, ml, msp."""
    d = [_min_maha(z, L) for z, L in zip(feats, st["L"])]
    d0sq = _min_maha(feats[0], st["L"][0]["G0"]) ** 2
    out = {"maha": d[0], "rmaha": d[0] ** 2 - d0sq}
    if fb is not None and "F" in st:
        out["fmaha"] = _min_maha(fb[0], st["F"])
    if fb is not None and "M" in st:
        out["mmaha"] = _min_maha(fb[1], st["M"])
    if fb is not None and "FP" in st:
        out["fproto"] = _min_maha(fb[0], st["FP"])
    if "cal_l" in st:
        out["ml"] = torch.stack([(dl - a) / b for dl, (a, b) in zip(d, st["cal_l"])], 1).mean(1)
    p = conf.clamp(1e-6, 1 - 1e-6)
    out["msp"] = -(torch.log(p) - torch.log1p(-p))
    return out, d


@torch.no_grad()
def task_stats3(model, d, t):
    """Summary statistics of task t's OWN data (no texts kept): per layer class means + shrunk precision,
    a whole-task Gaussian (for relative Mahalanobis), and validation mean/sd of every raw score."""
    from sklearn.covariance import LedoitWolf
    cls = dict((a, c) for a, _, c in TASKS)[t]
    Zs, _ = features_multi(model, d["train"][0], t)
    y = np.array(d["train"][1])
    st = {"L": []}
    for Z in Zs:
        mu = [Z[torch.from_numpy(y == c)].mean(0) for c in cls]
        Xc = torch.cat([Z[torch.from_numpy(y == c)] - m for c, m in zip(cls, mu)]).double().numpy()
        mu0 = Z.mean(0)
        g = _gstat(mu, torch.from_numpy(LedoitWolf().fit(Xc).precision_).float())
        if not st["L"]:                                       # whole-task Gaussian (relative Mahalanobis), final layer
            g["G0"] = _gstat(mu0, torch.from_numpy(LedoitWolf().fit((Z - mu0).double().numpy()).precision_).float())
        st["L"].append(g)
    for key, Fb in zip(("F", "M"), base_features(model, d["train"][0])):   # frozen final / mid features
        mu = [Fb[torch.from_numpy(y == c)].mean(0) for c in cls]
        Xc = torch.cat([Fb[torch.from_numpy(y == c)] - m for c, m in zip(cls, mu)]).double().numpy()
        st[key] = _gstat(mu, torch.from_numpy(LedoitWolf().fit(Xc).precision_).float())
        if key == "F":                                     # tf5: K_PROTO k-means centres per class, pooled covariance
            from sklearn.cluster import KMeans
            cen, res = [], []
            for c in cls:
                Xk = Fb[torch.from_numpy(y == c)].double().numpy()
                km = KMeans(n_clusters=min(K_PROTO, len(Xk)), n_init=4, random_state=0).fit(Xk)
                cen += [torch.from_numpy(cc).float() for cc in km.cluster_centers_]
                res.append(Xk - km.cluster_centers_[km.labels_])
            st["FP"] = _gstat(cen, torch.from_numpy(LedoitWolf().fit(np.concatenate(res)).precision_).float())
    Vs, vc = features_multi(model, d["val"][0], t)
    Vb = base_features(model, d["val"][0])
    _, dl = _raw3(Vs, vc, st)
    st["cal_l"] = [(float(x.mean()), float(x.std().clamp(min=1e-6))) for x in dl]
    raw, _ = _raw3(Vs, vc, st, Vb)
    st["cal"] = {k: (float(v.mean()), float(v.std().clamp(min=1e-6))) for k, v in raw.items()}
    return st


def _rule_score(rule, z, raw):
    """Familiarity (higher = more familiar): sum over the rule's parts of -standardized score
    ("fmaha" alone: -raw distance, all tasks measured in the same frozen feature space)."""
    key = {"maha_cal": "maha", "rmaha_cal": "rmaha", "ml_maha_cal": "ml", "msp": "msp", "fmaha_cal": "fmaha",
           "mmaha_cal": "mmaha", "fproto_cal": "fproto"}
    if rule in ("fmaha", "mmaha", "fproto"):
        return -raw[rule]
    if rule == "msp_raw":                                     # v1 rule: max softmax prob (log-odds, same order)
        return -raw["msp"]
    return sum(-z[key[part]] for part in rule.split("+"))


@torch.no_grad()
def predict_taskfree3(model, ids_list, seen, stats, rules, vote=None):
    """NO task ID, several routing rules at once. Returns {rule: (predictions, chosen task index)}.
    vote = list of component rules: adds "vote" (majority of their task choices; ties: the first)."""
    model.eval()
    cls = dict((a, c) for a, _, c in TASKS)
    rules = [r for r in rules if r != "vote"] + [r for r in (vote or []) if r not in rules]
    if _frozen_only(rules):
        return _predict_fast(model, ids_list, seen, stats, rules, vote)
    acc = {r: ([], []) for r in rules + (["vote"] if vote else [])}
    for i in range(0, len(ids_list), EVAL_BATCH):
        ids, mask = collate(ids_list[i:i + EVAL_BATCH], PAD_ID)
        sc, lab = {r: [] for r in rules}, []
        fb = encode_frozen(model, ids, mask)                  # frozen features: once per batch, same for all tasks
        for t in seen:
            model.set_mask(model.masks[t])
            f = encode_multi(model, ids, mask)
            c, k = F.softmax(model.heads[t](f[0]), -1).max(1)
            lab.append(torch.tensor(cls[t], device=device)[k].cpu())
            raw, _ = _raw3([x.float().cpu() for x in f], c.float().cpu(), stats[t], fb)
            z = {key: (v - stats[t]["cal"][key][0]) / stats[t]["cal"][key][1] for key, v in raw.items()}
            for r in rules:
                sc[r].append(_rule_score(r, z, raw))
        lab = torch.stack(lab, 1)
        for r in rules:
            j = torch.stack(sc[r], 1).argmax(1)
            acc[r][0].append(lab[torch.arange(len(j)), j]); acc[r][1].append(j)
        if vote:
            J = torch.stack([torch.stack(sc[r], 1).argmax(1) for r in vote], 1)
            cnt = F.one_hot(J, len(seen)).sum(1)
            top = cnt.max(1).values
            j = torch.where(cnt.gather(1, J[:, :1]).squeeze(1) == top, J[:, 0], cnt.argmax(1))
            acc["vote"][0].append(lab[torch.arange(len(j)), j]); acc["vote"][1].append(j)
    return {r: (torch.cat(p).numpy(), torch.cat(c).numpy()) for r, (p, c) in acc.items()}


FROZEN_KEYS = {"fmaha": "F", "mmaha": "M", "fproto": "FP"}     # routing scores that use FROZEN features only


def _frozen_only(rules):
    return all(PART_KEY[p] in FROZEN_KEYS for r in rules for p in r.split("+"))


def _route(sc, rules, vote, n_tasks):
    """Chosen task index per text for every rule (+ "vote": majority of its components; ties: the first)."""
    ch = {r: torch.stack(sc[r], 1).argmax(1) for r in rules}
    if vote:
        J = torch.stack([ch[r] for r in vote], 1)
        cnt = F.one_hot(J, n_tasks).sum(1)
        top = cnt.max(1).values
        ch["vote"] = torch.where(cnt.gather(1, J[:, :1]).squeeze(1) == top, J[:, 0], cnt.argmax(1))
    return ch


@torch.no_grad()
def _predict_fast(model, ids_list, seen, stats, rules, vote):
    """Same predictions as the full path when every routing score uses frozen features: ONE frozen pass routes
    the text, then ONE pass through the chosen task's units classifies it (2 passes, any number of tasks)."""
    cls = dict((a, c) for a, _, c in TASKS)
    keys = {PART_KEY[p] for r in rules for p in r.split("+")}
    out = {r: ([], []) for r in rules + (["vote"] if vote else [])}
    for i in range(0, len(ids_list), EVAL_BATCH):
        ids, mask = collate(ids_list[i:i + EVAL_BATCH], PAD_ID)
        fb = encode_frozen(model, ids, mask)
        sc = {r: [] for r in rules}
        for t in seen:
            raw = {k: _min_maha(fb[1] if k == "mmaha" else fb[0], stats[t][FROZEN_KEYS[k]]) for k in keys}
            z = {k: (v - stats[t]["cal"][k][0]) / stats[t]["cal"][k][1] for k, v in raw.items()}
            for r in rules:
                sc[r].append(_rule_score(r, z, raw))
        for r, j in _route(sc, rules, vote, len(seen)).items():
            lab = torch.empty(len(j), dtype=torch.long)
            for u in j.unique().tolist():
                sel = (j == u).nonzero().squeeze(1)
                t = seen[u]
                model.set_mask(model.masks[t])
                k = model.heads[t](model.encode(ids[sel.to(device)], mask[sel.to(device)])).argmax(1).cpu()
                lab[sel] = torch.tensor(cls[t])[k]
            out[r][0].append(lab); out[r][1].append(j)
    return {r: (torch.cat(p).numpy(), torch.cat(c).numpy()) for r, (p, c) in out.items()}


def run_gov_mask_tf3(run_id, budgets, rule=None, verbose=True, rules_list=None, name="gov_mask_tf5", pick="smallest",
                     vote_comps=None, keep=False):
    """Same training as gov_mask_tf/tf2 (tf4: pick="best" budgets). rule=None: VALIDATION mode, returns the
    final val ACC of every rule (and, if budgets is None, the chosen units and budget trials)."""
    rules_list = rules_list or TF3_RULES
    set_seed(SEED + run_id)
    rng = np.random.RandomState(SEED + run_id)
    lm = copy.deepcopy(BASE_LM).to(device)
    lm.requires_grad_(False)
    model = MaskModel(lm)
    gov = GovMaskTF(model)
    order = [t for t, _, _ in TASKS]
    cls = dict((a, c) for a, _, c in TASKS)
    R = np.zeros((len(order), len(order))); Rv = np.zeros_like(R); R_tid = np.zeros_like(R)
    stats, tinf, trials_all, conf = {}, {}, {}, {}
    for i, t in enumerate(order):
        _, trials_all[t] = gov.learn_task(t, DATA[t], rng, None if budgets is None else budgets[t], pick)
        if budgets is None and verbose:
            print(f"      {t}: budget trials (units/layer, val acc with task ID) {trials_all[t]} → {gov.k_hist[-1]}")
        stats[t] = task_stats3(model, DATA[t], t)        # summary numbers only; t's units never change later
        seen = order[:i + 1]
        if rule is None:
            continue
        for j, u in enumerate(seen):
            ids, ys = DATA[u]["test"]
            p, ch = predict_taskfree3(model, ids, seen, stats, [rule], vote=vote_comps if rule == "vote" else None)[rule]
            R[i, j] = (p == np.array(ys)).mean()
            if i == len(order) - 1:
                tinf[u] = float((ch == j).mean() * 100)
                conf[u] = np.bincount(ch, minlength=len(order)).tolist()   # where task u's texts were routed
            if i == len(order) - 1:
                vi, vy = DATA[u]["val"]
                Rv[i, j] = (predict_taskfree3(model, vi, seen, stats, [rule], vote=vote_comps if rule == "vote" else None)[rule][0]
                            == np.array(vy)).mean()
            R_tid[i, j] = task_acc(model, ids, [cls[u].index(y) for y in ys], u)
        if verbose and rule is not None:
            print(f"      after {t} (k={gov.k_hist[-1]}/layer): ACC so far {R[i, :i + 1].mean() * 100:5.2f}% | "
                  + " ".join(f"{u}={R[i, j] * 100:.0f}" for j, u in enumerate(seen)))
    split = "val" if rule is None else "test"
    plain = [r for r in rules_list if r != "vote"]
    ev = plain if rule is None else plain + [r for r in ("msp_raw", "maha_cal") if r not in plain]
    want_vote = "vote" in rules_list

    def score(ev_rules, vote):
        out = {}
        for j, u in enumerate(order):
            ids, ys = DATA[u][split]
            for r, (p, ch) in predict_taskfree3(model, ids, order, stats, ev_rules, vote=vote).items():
                o = out.setdefault(r, {"acc": {}, "ti": {}})
                o["acc"][u] = float((p == np.array(ys)).mean() * 100); o["ti"][u] = float((ch == j).mean() * 100)
        return {r: {"final_acc": float(np.mean(list(v["acc"].values()))), "acc_task": v["acc"], "task_inference_acc": v["ti"]}
                for r, v in out.items()}
    rules = score(ev, vote_comps if (want_vote and rule is not None) else None)   # test: + v1/v2 rules, same model
    if want_vote and rule is None:                          # validation: vote of the 3 best plain rules
        comps = sorted(plain, key=lambda r: -rules[r]["final_acc"])[:3]
        rules["vote"] = dict(score(comps, comps)["vote"], components=comps)
    if verbose:
        print(f"      rules on the same final model ({split}):")
        for r, v in rules.items():
            print(f"         {r:19} ACC {v['final_acc']:6.2f}% | task inference "
                  + ", ".join(f"{u} {x:.1f}" for u, x in v["task_inference_acc"].items()))
    kept = (model, stats, gov) if keep else None          # for the HF export
    del model, lm
    if device.type == "cuda" and not keep:
        torch.cuda.empty_cache()
    if rule is None:
        return rules if budgets is not None else (rules, dict(zip(order, gov.k_hist)), trials_all)
    n = len(order)
    fgt = [max(R[:n - 1, j]) - R[n - 1, j] for j in range(n - 1)]
    fgt_tid = [max(R_tid[:n - 1, j]) - R_tid[n - 1, j] for j in range(n - 1)]
    out_rec = {"run_id": run_id, "method": name, "rule": rule, "rules_test": rules, "lam": None, "C": None,
            "avg_test_acc": R[-1].mean() * 100, "plasticity": np.diag(R).mean() * 100,
            "avg_forgetting": np.mean(fgt) * 100, "avg_val_acc": Rv[-1].mean() * 100,
            "val_forgetting": None, "routing_confusion": conf, "final_acc_task": (R[-1] * 100).tolist(),
            "acc_with_task_id": R_tid[-1].mean() * 100, "forgetting_with_task_id": np.mean(fgt_tid) * 100,
            "task_inference_acc": tinf, "units_per_task": dict(zip(order, gov.k_hist)), "acc_matrix_test": R.tolist()}
    return (out_rec, kept) if keep else out_rec


# ============================================================================ item 7: routing decision (K, w)
def train_gov(run_id, budgets):
    """gov_mask_tf5 training exactly as run_gov_mask_tf3 (same seed, budgets, statistics); no evaluation."""
    set_seed(SEED + run_id)
    rng = np.random.RandomState(SEED + run_id)
    lm = copy.deepcopy(BASE_LM).to(device)
    lm.requires_grad_(False)
    model = MaskModel(lm)
    gov = GovMaskTF(model)
    stats = {}
    for t, _, _ in TASKS:
        gov.learn_task(t, DATA[t], rng, budgets[t])
        stats[t] = task_stats3(model, DATA[t], t)
    return model, stats, gov


@torch.no_grad()
def decision_tables(model, stats, split, rule, vote):
    """For every text of every task (split) and EVERY task t: familiarity under the rule (or under each vote
    component), and t's head with its own units: max log-prob and predicted global class. Task t's units, head and
    statistics never change once t is learned, so these tables give the predictions at every step of the sequence
    (restrict to the tasks seen so far): one evaluation instead of one per step."""
    model.eval()
    order = [t for t, _, _ in TASKS]
    cls = dict((a, c) for a, _, c in TASKS)
    comps = list(vote) if rule == "vote" else [rule]
    keys = {PART_KEY[q] for r in comps for q in r.split("+")}
    frozen = keys <= set(FROZEN_KEYS)
    tabs = []
    for u in order:
        ids_list, ys = DATA[u][split]
        S_, LP_, CL_ = [], [], []
        for i in range(0, len(ids_list), EVAL_BATCH):
            ids, mask = collate(ids_list[i:i + EVAL_BATCH], PAD_ID)
            fb = encode_frozen(model, ids, mask)
            sc, lp, cl = [], [], []
            for t in order:
                model.set_mask(model.masks[t])
                f = encode_multi(model, ids, mask)
                l, kk = F.log_softmax(model.heads[t](f[0]).float(), -1).max(1)
                lp.append(l.cpu()); cl.append(torch.tensor(cls[t])[kk.cpu()])
                if frozen:
                    raw = {q: _min_maha(fb[1] if q == "mmaha" else fb[0], stats[t][FROZEN_KEYS[q]]) for q in keys}
                else:
                    raw, _ = _raw3([x.float().cpu() for x in f], l.exp().cpu(), stats[t], fb)
                z = {q: (v - stats[t]["cal"][q][0]) / stats[t]["cal"][q][1] for q, v in raw.items()}
                sc.append(torch.stack([_rule_score(r, z, raw) for r in comps], 1))
            S_.append(torch.stack(sc, 1)); LP_.append(torch.stack(lp, 1)); CL_.append(torch.stack(cl, 1))
        tabs.append({"S": torch.cat(S_).float(), "LP": torch.cat(LP_), "CL": torch.cat(CL_),
                     "y": torch.as_tensor(ys, dtype=torch.long)})
    return tabs


def _step_scores(S, m):
    """Familiarity of the first m tasks; vote: majority of the components' choices (ties: the first component)."""
    if S.shape[2] == 1:
        return S[:, :m, 0]
    J = S[:, :m, :].argmax(1)
    return F.one_hot(J, m).sum(1).float() + 0.5 * F.one_hot(J[:, 0], m).float()


def _decide(S, LP, CL, K, w):
    if K == 1:
        j = S.argmax(1)
    else:
        keep = torch.zeros_like(S, dtype=torch.bool).scatter_(1, S.topk(min(K, S.shape[1]), 1).indices, True)
        tot = LP if w == "head" else S + w * LP
        j = tot.masked_fill(~keep, -float("inf")).argmax(1)
    return CL.gather(1, j[:, None]).squeeze(1), j


def decision_matrix(tabs, K, w):
    """Accuracy matrices (no task ID; with task ID), routing accuracy and confusion, for decision (K, w)."""
    n = len(tabs)
    R, R_tid = np.zeros((n, n)), np.zeros((n, n))
    tinf, conf = {}, {}
    order = [t for t, _, _ in TASKS]
    for i in range(n):
        for j in range(i + 1):
            tb = tabs[j]
            p, ch = _decide(_step_scores(tb["S"], i + 1), tb["LP"][:, :i + 1], tb["CL"][:, :i + 1], K, w)
            R[i, j] = float((p == tb["y"]).float().mean())
            R_tid[i, j] = float((tb["CL"][:, j] == tb["y"]).float().mean())
            if i == n - 1:
                tinf[order[j]] = float((ch == j).float().mean() * 100)
                conf[order[j]] = np.bincount(ch.numpy(), minlength=n).tolist()
    return R, R_tid, tinf, conf


def _summ(R):
    n = len(R)
    return {"acc": R[-1].mean() * 100, "fgt": np.mean([max(R[:n - 1, j]) - R[n - 1, j] for j in range(n - 1)]) * 100,
            "last": R[-1, -1] * 100, "plast": np.diag(R).mean() * 100}


def decision_grid(tabs):
    return {f"{K}|{w}": _summ(decision_matrix(tabs, K, w)[0]) for K in K_GRID for w in ([0.0] if K == 1 else W_GRID)}


def _parse_w(x):
    return x if x == "head" else float(x)


def run_gov_item7(run_id, budgets, rule, vote, decision=None):
    """decision=None: VALIDATION, returns the val grid of (K, w). Otherwise the test record (item-6 format)."""
    t0 = time.time()
    model, stats, gov = train_gov(run_id, budgets)
    order = [t for t, _, _ in TASKS]
    val = decision_tables(model, stats, "val", rule, vote)
    if decision is None:
        del model, stats, gov
        torch.cuda.empty_cache() if device.type == "cuda" else None
        return decision_grid(val)
    test = decision_tables(model, stats, "test", rule, vote)
    units = dict(zip(order, gov.k_hist))
    del model, stats, gov
    torch.cuda.empty_cache() if device.type == "cuda" else None
    K, w = decision
    R, R_tid, tinf, conf = decision_matrix(test, K, w)
    Rv = decision_matrix(val, K, w)[0]
    for i, t in enumerate(order):
        print(f"      after {t}: ACC so far {R[i, :i + 1].mean() * 100:5.2f}% | "
              + " ".join(f"{u}={R[i, j] * 100:.0f}" for j, u in enumerate(order[:i + 1])))
    grid = decision_grid(test)
    g1 = grid["1|0.0"]
    print(f"      item 6 rule (K = 1) on this model: ACC {g1['acc']:.2f}% | FGT {g1['fgt']:.2f}% | last {g1['last']:.1f}%")
    n = len(order)
    return {"run_id": run_id, "method": "gov_mask_tf5", "rule": rule, "decision": [K, w], "lam": None, "C": None,
            "avg_test_acc": R[-1].mean() * 100, "plasticity": np.diag(R).mean() * 100,
            "avg_forgetting": _summ(R)["fgt"], "avg_val_acc": Rv[-1].mean() * 100, "val_forgetting": _summ(Rv)["fgt"],
            "routing_confusion": conf, "final_acc_task": (R[-1] * 100).tolist(),
            "acc_with_task_id": R_tid[-1].mean() * 100,
            "forgetting_with_task_id": np.mean([max(R_tid[:n - 1, j]) - R_tid[n - 1, j] for j in range(n - 1)]) * 100,
            "task_inference_acc": tinf, "units_per_task": units, "acc_matrix_test": R.tolist(),
            "decisions_test": grid, "seconds": round(time.time() - t0)}


def main_item7():
    p6 = os.path.join(ITEM6_DIR, "results.json")
    s6 = json.load(open(p6)) if os.path.exists(p6) else {}
    if "gov_mask_tf5" not in s6.get("choice", {}):
        raise RuntimeError(f"item 7 reuses item 6's validation choices: {p6} has none (run item 6 first: TOPO_ITEM=6)")
    c6 = s6["choice"]["gov_mask_tf5"]
    rule, vote, budgets = c6["rule"], c6.get("vote"), c6["budgets"]
    state = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {"item": 7, "choice": {}, "table": {}, "results": []}
    state["from_item6"] = {"path": p6, "gov_mask_tf5": c6, "baselines": {m: s6["choice"].get(m) for m in METHODS}}

    def save():
        json.dump(state, open(RES_PATH, "w"), indent=1)
    print(f"\n   item 6 choices (validation, reused): rule {rule} | units/layer {budgets}")
    if "decision" not in state["choice"]:
        print(f"\n🧪 item 7: decision (K, w) on VALIDATION (seed offset 999, item-6 budgets and rule), FGT guard +{FGT_GUARD}")
        t0 = time.time()
        grid = run_gov_item7(999, budgets, rule, vote)
        base = grid["1|0.0"]
        ok = {k: v for k, v in grid.items() if v["fgt"] <= base["fgt"] + FGT_GUARD}
        best = max(ok, key=lambda k: (round(ok[k]["acc"], 6), -int(k.split("|")[0])))
        print(f"   {'K':>3} {'w':>6} {'val ACC':>8} {'val FGT':>8} {'val last':>9}")
        for k_, v in grid.items():
            K_, w_ = k_.split("|")
            print(f"   {K_:>3} {w_ if K_ != '1' else '-':>6} {v['acc']:8.2f} {v['fgt']:8.2f} {v['last']:9.1f}"
                  + ("   (item 6)" if k_ == "1|0.0" else "") + ("" if k_ in ok else "   FGT guard ✗") + ("   ← chosen" if k_ == best else ""))
        K_, w_ = best.split("|")
        state["choice"]["decision"] = [int(K_), _parse_w(w_)]
        state["table"]["decision_val"] = grid
        print(f"   → K = {K_}, w = {w_ if K_ != '1' else '-'} | {time.time() - t0:.0f}s")
        save()
    dec = state["choice"]["decision"]
    print(f"\n   item 7 decision (validation): K = {dec[0]}, w = {dec[1] if dec[0] != 1 else '-'}")
    for rid in range(N_RUNS):
        r = next((x for x in state["results"] if x["run_id"] == rid), None)
        print(f"\n▶ seed {SEED + rid} | gov_mask_tf5 item 7 (K = {dec[0]}, w = {dec[1] if dec[0] != 1 else '-'})"
              + (" (saved)" if r else ""))
        if r is None:
            r = run_gov_item7(rid, budgets, rule, vote, tuple(dec))
            state["results"].append(r)
            save()
        r6 = next((x for x in s6.get("results", []) if x["run_id"] == rid and x["method"] == "gov_mask_tf5"), None)
        ti = r["task_inference_acc"]
        print(f"   task inference (%): " + " ".join(f"{t}={ti[t]:.0f}" for t, _, _ in TASKS)
              + f" | mean {np.mean(list(ti.values())):.1f} | FGT with task ID {r['forgetting_with_task_id']:.2f}%")
        print(f"   ACC {r['avg_test_acc']:.2f}% | PLAST {r['plasticity']:.2f}% | FGT {r['avg_forgetting']:.2f}% "
              f"| ACC with task ID {r['acc_with_task_id']:.2f}% | {r.get('seconds', 0)}s")
        print(f"   TOPO-2026: last task {b_final(r):.2f}% (>= {CERT_ACC:.0f}) | FGT {r['avg_forgetting']:.2f}% "
              f"(<= {CERT_FGT:.0f}) " + ("✅ CERTIFIED" if certified(r) else "❌ NOT CERTIFIED"))
        if r6:
            print(f"   item 6 (saved): ACC {r6['avg_test_acc']:.2f}% | FGT {r6['avg_forgetting']:.2f}% | last {b_final(r6):.2f}%")
    # ---- summary: item 6 baselines (as saved there) + gov_mask_tf5 item 7; then item 7 vs item 6
    res = [x for x in s6.get("results", []) if x["method"] != "gov_mask_tf5"] + state["results"]
    print_summary(res, note="baselines: item 6 results (same seeds); gov_mask_tf5: item 7")
    g7 = {x["run_id"]: x for x in state["results"]}
    g6 = {x["run_id"]: x for x in s6.get("results", []) if x["method"] == "gov_mask_tf5"}
    ids = sorted(set(g6) & set(g7))
    if ids:
        from scipy.stats import ttest_rel
        print(f"\n   gov_mask_tf5 item 7 − item 6 (paired, seeds {[SEED + i for i in ids]}):")
        for lab, f in (("ACC", lambda r: r["avg_test_acc"]), ("FGT", lambda r: r["avg_forgetting"]), ("last", b_final)):
            a, b = [f(g7[i]) for i in ids], [f(g6[i]) for i in ids]
            p = ttest_rel(a, b).pvalue if len(ids) > 1 else float("nan")
            print(f"     {lab:4}: item 7 {np.mean(a):6.2f} | item 6 {np.mean(b):6.2f} | mean diff {np.mean(a) - np.mean(b):+6.2f} | p = {p:.1e}")
    print(f"\n   💾 {RES_PATH}")


def run_sequence(run_id, method, lam=None, C=None, verbose=True):
    set_seed(SEED + run_id)
    rng = np.random.RandomState(SEED + run_id)
    lm = copy.deepcopy(BASE_LM).to(device)
    lm.requires_grad_(False)
    model = Classifier(lm).to(device)
    P = trainable(model)
    for p in P.values():
        p.requires_grad_(True)
    RP = dict(P, **{f"head.{n}": q for n, q in model.head.named_parameters()})   # the shared head forgets too
    reg = Importance(method, RP) if method in ("ewc", "si") else None
    rep = Replay() if method == "replay" else None
    if method == "hope_cms":
        opt = CMSOptimizer(model, P, C)
        if verbose and run_id == 0:
            print("      CMS levels: " + opt.describe())
    else:
        opt = torch.optim.AdamW([{"params": list(P.values()), "lr": LR_LM},
                                 {"params": list(model.head.parameters()), "lr": LR_HEAD}], weight_decay=0.0)
    order = [t for t, _, _ in TASKS]
    cls = {t: c for t, _, c in TASKS}
    R = np.zeros((len(order), len(order))); Rv = np.zeros_like(R); R_tid = np.zeros_like(R)
    all_params = list(P.values()) + list(model.head.parameters())
    for i, t in enumerate(order):
        tr_ids, tr_y = DATA[t]["train"]
        va_ids, va_y = DATA[t]["val"]
        best, wait, best_state = -1, 0, None
        for ep in range(MAX_EPOCHS):
            model.train()
            perm = rng.permutation(len(tr_y))
            for b in range(0, len(perm), BATCH):
                k = perm[b:b + BATCH]
                bi, by = [tr_ids[j] for j in k], [tr_y[j] for j in k]
                if rep is not None and rep.ys:
                    ri, ry = rep.batch(len(k), rng)
                    bi, by = bi + ri, by + ry
                loss = F.cross_entropy(model(*collate(bi, PAD_ID)), torch.tensor(by, device=device))
                if reg is not None:
                    loss = loss + reg.penalty(lam)
                if method == "hope_cms":
                    loss.backward()                      # grads ACCUMULATE between level updates
                    opt.step()
                else:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    if reg is not None:
                        reg.before_step()
                    opt.step()
                    if reg is not None:
                        reg.after_step()
            if method == "hope_cms":
                opt.step(force=True)                     # flush partial accumulations each epoch
            v = evaluate(model, va_ids, va_y)
            if v > best:
                best, wait = v, 0
                best_state = ({n: p.detach().to("cpu", copy=True) for n, p in P.items()},
                              copy.deepcopy(model.head.state_dict()))
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        with torch.no_grad():
            for n, p in P.items():
                p.copy_(best_state[0][n].to(device))
        model.head.load_state_dict(best_state[1])
        if reg is not None:
            reg.end_task(model, tr_ids, tr_y)
        if rep is not None:
            rep.add(tr_ids, tr_y, rng)
        for j, u in enumerate(order[:i + 1]):
            R[i, j] = evaluate(model, *DATA[u]["test"])
            Rv[i, j] = evaluate(model, *DATA[u]["val"])
            R_tid[i, j] = evaluate(model, *DATA[u]["test"], task_classes=cls[u])
        if verbose:
            print(f"      after {t}: ACC so far {R[i, :i + 1].mean() * 100:5.2f}% | "
                  + " ".join(f"{u}={R[i, j] * 100:.0f}" for j, u in enumerate(order[:i + 1])))
    n = len(order)
    fgt = [max(R[:n - 1, j]) - R[n - 1, j] for j in range(n - 1)]
    fgt_v = [max(Rv[:n - 1, j]) - Rv[n - 1, j] for j in range(n - 1)]
    del model, lm, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"run_id": run_id, "method": method, "lam": lam, "C": C,
            "avg_test_acc": R[-1].mean() * 100, "plasticity": np.diag(R).mean() * 100,
            "avg_forgetting": np.mean(fgt) * 100, "avg_val_acc": Rv[-1].mean() * 100,
            "val_forgetting": np.mean(fgt_v) * 100, "acc_with_task_id": R_tid[-1].mean() * 100,
            "acc_matrix_test": R.tolist(), "final_acc_task": (R[-1] * 100).tolist()}


# ============================================================================ Hugging Face export (gov_mask_tf5)
PART_KEY = {"maha_cal": "maha", "rmaha_cal": "rmaha", "ml_maha_cal": "ml", "msp": "msp", "msp_raw": "msp",
            "fmaha_cal": "fmaha", "fmaha": "fmaha", "mmaha_cal": "mmaha", "mmaha": "mmaha",
            "fproto_cal": "fproto", "fproto": "fproto"}


def _raw_keys(rule, vote):
    comps = (vote or []) if rule == "vote" else [rule]
    return sorted({PART_KEY[p] for r in comps for p in r.split("+")})


LOADER_SRC = r'''"""gov_mask_tf5 (TOPO-2026): task-free continual text classifier, 13 tasks, frozen base LM, NO task ID at test.

    from load_gov_mask_tf5 import GovMaskTF5
    m = GovMaskTF5.from_dir("<HF repo id or local folder>")        # token=... for a private repo
    m.predict(["Stocks rallied after the earnings report.", "What a wonderful film!"])
    -> [{"task": "A", "task_name": ..., "label": 2, "label_name": ..., "global_class": 2}, ...]

Each task owns MLP units of the last blocks (weight changes stored for owned units only) and a head; the task of a
text is chosen by the routing rule stored in gov_mask_config.json (summary statistics of each task's training
features: class means / prototypes and a shrunk covariance; no training texts are stored).
"""
import os, json, contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

PART_KEY = {"maha_cal": "maha", "rmaha_cal": "rmaha", "ml_maha_cal": "ml", "msp": "msp", "msp_raw": "msp",
            "fmaha_cal": "fmaha", "fmaha": "fmaha", "mmaha_cal": "mmaha", "mmaha": "mmaha",
            "fproto_cal": "fproto", "fproto": "fproto"}
FROZEN = {"fmaha": "F", "mmaha": "M", "fproto": "FP"}


class _MaskedMLP(nn.Module):
    """Frozen MLP weights + per-unit changes; active units given by unit_mask."""
    def __init__(self, mlp, owner, dg, du, dd):
        super().__init__()
        self.act_fn = mlp.act_fn
        dev = mlp.gate_proj.weight.device
        Wg, Wu, Wd = (x.weight.detach().float().clone() for x in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
        idx = (owner >= 0).nonzero().squeeze(1)
        Dg, Du, Dd = torch.zeros_like(Wg), torch.zeros_like(Wu), torch.zeros_like(Wd)
        Dg[idx], Du[idx], Dd[:, idx] = dg.to(dev), du.to(dev), dd.to(dev)
        for n, v in (("Wg", Wg), ("Wu", Wu), ("Wd", Wd), ("dg", Dg), ("du", Du), ("dd", Dd)):
            self.register_buffer(n, v)
        self.unit_mask = None

    def forward(self, x):
        m = self.unit_mask
        Wg, Wu, Wd = self.Wg + self.dg * m[:, None], self.Wu + self.du * m[:, None], self.Wd + self.dd * m[None, :]
        return F.linear(self.act_fn(F.linear(x, Wg)) * F.linear(x, Wu), Wd)


class GovMaskTF5:
    def __init__(self, cfg, T, device=None, base_model=None, tokenizer=None, token=None):
        self.cfg, self.token, self.tok = cfg, token, tokenizer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if base_model is None:
            from transformers import AutoModel
            base_model = AutoModel.from_pretrained(cfg["base_model"], token=token).float()
        self.lm = base_model.to(self.device).eval()
        self.lm.requires_grad_(False)
        self.amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.layer_ids, self.mid = cfg["layer_ids"], cfg["mid_layer"]
        self.mm, owner = {}, {}
        for li in self.layer_ids:
            owner[li] = T[f"owner.{li}"].to(self.device)
            self.lm.layers[li].mlp = _MaskedMLP(self.lm.layers[li].mlp, owner[li], T[f"delta.{li}.dg"],
                                                T[f"delta.{li}.du"], T[f"delta.{li}.dd"]).to(self.device)
            self.mm[li] = self.lm.layers[li].mlp
        self.tasks = cfg["tasks"]
        self.order = [x["id"] for x in self.tasks]
        self.masks = [{li: ((owner[li] >= 0) & (owner[li] <= i)).float() for li in self.layer_ids}
                      for i in range(len(self.order))]                    # task i: its own and earlier tasks' units
        self.zero = {li: torch.zeros_like(owner[li], dtype=torch.float) for li in self.layer_ids}
        self.heads = {t: (T[f"head.{t}.weight"].to(self.device), T[f"head.{t}.bias"].to(self.device)) for t in self.order}
        self.st = {t: {} for t in self.order}
        for k, v in T.items():
            if k.startswith("stat."):
                _, t, name, part = k.split(".")
                self.st[t].setdefault(name, {})[part] = v.to(self.device)
        self.cal = {t: {k: tuple(v) for k, v in cfg["cal"][t].items()} for t in self.order}
        self.cal_l = {t: [tuple(v) for v in cfg["cal_l"][t]] for t in self.order}
        self.rule, self.vote = cfg["rule"], cfg.get("vote")
        self.comps = [r for r in (self.vote if self.rule == "vote" else [self.rule])]
        self.keys = {PART_KEY[p] for r in self.comps for p in r.split("+")}
        self.fast = self.keys <= set(FROZEN)        # frozen-feature routing: 2 forward passes per text, any number of tasks

    @classmethod
    def from_dir(cls, path, device=None, base_model=None, tokenizer=None, token=None):
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download
            path = snapshot_download(path, token=token)
        cfg = json.load(open(os.path.join(path, "gov_mask_config.json")))
        return cls(cfg, load_file(os.path.join(path, "model.safetensors")), device, base_model, tokenizer, token)

    def _set(self, mask):
        for li in self.layer_ids:
            self.mm[li].unit_mask = mask[li]

    def _run(self, ids, mask):
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else contextlib.nullcontext()
        with ctx:
            out = self.lm(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        m = mask.unsqueeze(-1).float()
        pool = lambda h: (h.float() * m).sum(1) / m.sum(1).clamp(min=1.0)
        h = out.last_hidden_state.float()
        last = h[torch.arange(h.size(0), device=h.device), (mask.sum(1) - 1).clamp(min=0)]
        return torch.cat([pool(h), last], -1), out.hidden_states, pool

    @staticmethod
    def _dist(z, s):
        return torch.cdist(z.float() @ s["W"], s["muW"]).min(1).values

    def _collate(self, id_lists):
        L = max(1, max(len(x) for x in id_lists))
        ids = torch.full((len(id_lists), L), self.cfg["pad_id"], dtype=torch.long)
        mask = torch.zeros((len(id_lists), L), dtype=torch.long)
        for i, x in enumerate(id_lists):
            if len(x):
                ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
        return ids.to(self.device), mask.to(self.device)

    def _score(self, rule, z, raw):
        if rule in ("fmaha", "mmaha", "fproto"):
            return -raw[rule]
        if rule == "msp_raw":
            return -raw["msp"]
        return sum(-z[PART_KEY[p]] for p in rule.split("+"))

    def _route(self, sc):
        if self.rule == "vote":
            J = torch.stack([torch.stack(sc[r], 1).argmax(1) for r in self.comps], 1)
            cnt = F.one_hot(J, len(self.order)).sum(1)
            top = cnt.max(1).values
            return torch.where(cnt.gather(1, J[:, :1]).squeeze(1) == top, J[:, 0], cnt.argmax(1))
        return torch.stack(sc[self.rule], 1).argmax(1)

    @torch.no_grad()
    def predict_ids(self, id_lists, batch=64):
        """Token id lists -> (global class ids, routed task index), both LongTensors on CPU."""
        out_g, out_j = [], []
        K = self.keys
        for b in range(0, len(id_lists), batch):
            ids, mask = self._collate(id_lists[b:b + batch])
            self._set(self.zero)                                        # frozen features (same for every task)
            fin, hs, pool = self._run(ids, mask)
            fb = (fin, pool(hs[self.mid]))
            if self.fast:                                               # route on frozen features, then 1 pass
                sc = {r: [] for r in self.comps}
                for t in self.order:
                    raw = {k_: self._dist(fb[1] if k_ == "mmaha" else fb[0], self.st[t][FROZEN[k_]]) for k_ in K}
                    z = {k_: (v - self.cal[t][k_][0]) / self.cal[t][k_][1] for k_, v in raw.items()}
                    for r in self.comps:
                        sc[r].append(self._score(r, z, raw))
                j = self._route(sc)
                g = torch.empty(len(j), dtype=torch.long, device=self.device)
                for u in j.unique().tolist():
                    sel = (j == u).nonzero().squeeze(1)
                    self._set(self.masks[u])
                    f0, _, _ = self._run(ids[sel], mask[sel])
                    W, bias = self.heads[self.order[u]]
                    g[sel] = torch.tensor(self.tasks[u]["classes"], device=self.device)[F.linear(f0, W, bias).argmax(1)]
                out_g.append(g.cpu()); out_j.append(j.cpu())
                continue
            sc, lab = {r: [] for r in self.comps}, []
            for i, t in enumerate(self.order):
                self._set(self.masks[i])
                f0, hs, pool = self._run(ids, mask)
                W, bias = self.heads[t]
                c, k = F.softmax(F.linear(f0, W, bias), -1).max(1)
                lab.append(torch.tensor(self.tasks[i]["classes"], device=self.device)[k])
                st, raw = self.st[t], {}
                if K & {"maha", "rmaha", "ml"}:
                    d0 = self._dist(f0, st["L0"])
                    raw["maha"] = d0
                    if "rmaha" in K:
                        raw["rmaha"] = d0 ** 2 - self._dist(f0, st["G0"]) ** 2
                    if "ml" in K:
                        feats = [f0] + [pool(hs[li + 1]) for li in self.layer_ids[:-1]]
                        dl = [self._dist(x, st[f"L{n}"]) for n, x in enumerate(feats)]
                        raw["ml"] = torch.stack([(d - a) / s for d, (a, s) in zip(dl, self.cal_l[t])], 1).mean(1)
                if "fmaha" in K:
                    raw["fmaha"] = self._dist(fb[0], st["F"])
                if "mmaha" in K:
                    raw["mmaha"] = self._dist(fb[1], st["M"])
                if "fproto" in K:
                    raw["fproto"] = self._dist(fb[0], st["FP"])
                if "msp" in K:
                    p = c.float().clamp(1e-6, 1 - 1e-6)
                    raw["msp"] = -(torch.log(p) - torch.log1p(-p))
                z = {k_: (v - self.cal[t][k_][0]) / self.cal[t][k_][1] for k_, v in raw.items()}
                for r in self.comps:
                    sc[r].append(self._score(r, z, raw))
            lab = torch.stack(lab, 1)
            j = self._route(sc)
            out_g.append(lab[torch.arange(len(j)), j].cpu()); out_j.append(j.cpu())
        return torch.cat(out_g), torch.cat(out_j)

    def predict(self, texts, batch=64):
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.cfg["base_model"], token=self.token)
        ids = self.tok(list(texts), truncation=True, max_length=self.cfg["max_len"], add_special_tokens=False)["input_ids"]
        g, j = self.predict_ids(ids, batch)
        res = []
        for gi, ji in zip(g.tolist(), j.tolist()):
            task = self.tasks[ji]
            loc = task["classes"].index(gi)
            names = task.get("label_names")
            res.append({"task": task["id"], "task_name": task["name"], "label": loc,
                        "label_name": names[loc] if names else str(loc), "global_class": gi})
        return res
'''


LABEL_NAME_OVERRIDES = {
    "fancyzhx/yelp_polarity": ["negative", "positive"],   # its ClassLabel names are the star ratings "1", "2"
    # coarse TREC classes in SetFit/TREC-QC id order (its label_text column holds the FINE labels)
    "SetFit/TREC-QC": ["description", "entity", "abbreviation", "human", "number", "location"],
}


def _label_names(source, k):
    """Class names, in class-id order: the dataset's ClassLabel names; for datasets with integer labels
    (the SetFit ones: SST-2, Enron, BBC, Subjectivity, ...) the names are read from their label_text column.
    None if neither gives exactly k names."""
    try:
        head, rest = source.split(" [", 1)
        col, parts = rest.split(",")[0], head.split("/")
        repo, cfg = "/".join(parts[:2]), (parts[2] if len(parts) > 2 else None)
        if repo in LABEL_NAME_OVERRIDES:
            names = LABEL_NAME_OVERRIDES[repo]
            return names if len(names) == k else None
        from datasets import load_dataset, load_dataset_builder
        try:
            names = list(getattr(load_dataset_builder(repo, cfg, token=HF_TOKEN).info.features[col], "names", []) or [])
            if len(names) == k:
                return names
        except Exception:  # noqa: BLE001
            pass
        ds = load_dataset(repo, cfg, split="train", token=HF_TOKEN) if cfg else load_dataset(repo, split="train", token=HF_TOKEN)
        tcol = next((c for c in (f"{col}_text", "label_text", "label_name") if c in ds.column_names), None)
        if tcol is None:
            return None
        seen = {}
        for y, name in zip(ds[col], ds[tcol]):
            if y is not None and int(y) >= 0:
                seen.setdefault(int(y), str(name))
        names = [seen[c] for c in sorted(seen)]
        return names if len(names) == k else None
    except Exception:  # noqa: BLE001
        return None


def export_gov_mask_tf5(model, stats, gov, rec, choice, out):
    """Owned-unit weight changes + heads + the routing statistics the chosen rule needs; config, loader, README."""
    from safetensors.torch import save_file
    os.makedirs(out, exist_ok=True)
    rule, vote = choice["rule"], choice.get("vote")
    keys = _raw_keys(rule, vote)
    need = set()
    for k in keys:
        need |= {"maha": {"L0"}, "rmaha": {"L0", "G0"}, "ml": {f"L{n}" for n in range(len(model.layer_ids))},
                 "fmaha": {"F"}, "mmaha": {"M"}, "fproto": {"FP"}, "msp": set()}[k]
    T = {}
    for li, mm in model.mm.items():
        own = gov.owner[li]
        idx = (own >= 0).nonzero().squeeze(1)
        T[f"owner.{li}"] = own.cpu().contiguous()
        T[f"delta.{li}.dg"] = mm.dg.detach()[idx].float().cpu().contiguous()
        T[f"delta.{li}.du"] = mm.du.detach()[idx].float().cpu().contiguous()
        T[f"delta.{li}.dd"] = mm.dd.detach()[:, idx].float().cpu().contiguous()
    order = [t for t, _, _ in TASKS]
    for t in order:
        T[f"head.{t}.weight"] = model.heads[t].weight.detach().float().cpu().contiguous()
        T[f"head.{t}.bias"] = model.heads[t].bias.detach().float().cpu().contiguous()
        st = stats[t]
        src = {f"L{n}": g for n, g in enumerate(st["L"])}
        src.update(G0=st["L"][0]["G0"], **{k: st[k] for k in ("F", "M", "FP") if k in st})
        for name in sorted(need):
            for part in ("W", "muW"):
                T[f"stat.{t}.{name}.{part}"] = src[name][part].detach().float().cpu().contiguous()
    save_file(T, os.path.join(out, "model.safetensors"))
    cfg = {"format": "gov_mask_tf5", "base_model": None if SMOKE else MODEL_NAME, "max_len": MAX_LEN, "pad_id": int(PAD_ID),
           "layer_ids": list(model.layer_ids), "mid_layer": len(model.lm.layers) // 2,
           "tasks": [{"id": t, "name": n, "classes": c, "source": SOURCES.get(t),
                      "label_names": None if SMOKE else _label_names(SOURCES.get(t) or "", len(c))} for t, n, c in TASKS],
           "rule": rule, "vote": vote, "raw_keys": keys, "units_per_task": rec["units_per_task"],
           "cal": {t: {k: list(v) for k, v in stats[t]["cal"].items()} for t in order},
           "cal_l": {t: [list(v) for v in stats[t]["cal_l"]] for t in order},
           "seed": SEED + rec["run_id"],
           "results_this_seed": {"ACC": rec["avg_test_acc"], "PLAST": rec["plasticity"], "FGT": rec["avg_forgetting"],
                                 "ACC_with_task_id": rec["acc_with_task_id"], "last_task": b_final(rec),
                                 "TOPO2026_certified": bool(certified(rec)),
                                 "final_acc_per_task": dict(zip(order, rec["final_acc_task"])),
                                 "task_inference_acc": rec["task_inference_acc"]}}
    json.dump(cfg, open(os.path.join(out, "gov_mask_config.json"), "w"), indent=1)
    open(os.path.join(out, "load_gov_mask_tf5.py"), "w").write(LOADER_SRC)
    print(f"   📦 exported to {out} | model.safetensors {os.path.getsize(os.path.join(out, 'model.safetensors')) / 1e6:.1f} MB "
          f"| rule {rule} | statistics {sorted(need)}")
    return cfg


def verify_export(out, rec):
    """Reload with the shipped loader (fresh copy of the base model) and compare per-task test accuracy."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("load_gov_mask_tf5", os.path.join(out, "load_gov_mask_tf5.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    gm = mod.GovMaskTF5.from_dir(out, device=device, base_model=copy.deepcopy(BASE_LM), tokenizer=TOK)
    diffs, t0 = [], time.time()
    for j, (t, _, _) in enumerate(TASKS):
        ids, ys = DATA[t]["test"]
        g, _ = gm.predict_ids(ids)
        diffs.append(abs(float((g.numpy() == np.array(ys)).mean() * 100) - rec["final_acc_task"][j]))
    gm_fast = gm.fast
    del gm
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ok = max(diffs) <= 0.5
    n = sum(len(DATA[t]["test"][1]) for t, _, _ in TASKS)
    print(f"   🔁 reload check (loader vs run, test acc per task): max |diff| {max(diffs):.2f} points "
          + ("✅" if ok else "❌ (not uploaded)") + f" | {n} texts in {time.time() - t0:.0f}s"
          + (" (fast routing: 2 passes per text)" if gm_fast else ""))
    return ok, max(diffs)


def summary_rows(state):
    rows = []
    for m in METHODS:
        rs = [r for r in state["results"] if r["method"] == m]
        if rs:
            ms = lambda k: f"{np.mean([r[k] for r in rs]):.2f} ± {np.std([r[k] for r in rs], ddof=1) if len(rs) > 1 else 0:.2f}"
            rows.append((m, ms("avg_test_acc"), ms("plasticity"), ms("avg_forgetting"), ms("acc_with_task_id"),
                         f"{sum(map(certified, rs))}/{len(rs)}", len(rs)))
    return rows


def write_readme(out, cfg, rows=None):
    r = cfg["results_this_seed"]
    names = {"bp": "fine-tuning (bp)", "ewc": "EWC", "si": "SI", "replay": "replay (100 texts/task)",
             "hope_cms": "HOPE-like (CMS, after Behrouz et al. 2025)", "gov_mask_tf5": "**gov_mask_tf5 (this model)**"}
    tab = ""
    if rows:
        n = max(x[-1] for x in rows)
        tab = (f"\n## Results: {len(TASKS)} tasks, test, no task ID (mean ± sd over {n} seeds, {SEED}-{SEED + n - 1})\n\n"
               "| Method | ACC | PLAST | FGT | ACC with task ID | TOPO-2026 |\n|---|---|---|---|---|---|\n"
               + "".join(f"| {names.get(m, m)} | {a} | {p} | {f} | {i} | {c} |\n" for m, a, p, f, i, c, _ in rows))
    per = "".join(f"| {x['id']} | {x['name']} | {r['final_acc_per_task'][x['id']]:.1f} | {r['task_inference_acc'][x['id']]:.1f} "
                  f"| {cfg['units_per_task'][x['id']]} |\n" for x in cfg["tasks"])
    txt = f"""---
license: apache-2.0
base_model: {cfg['base_model'] or 'smoke-test'}
tags: [continual-learning, catastrophic-forgetting, class-incremental, task-free, text-classification, topo-2026]
---
# gov_mask_tf5: task-free continual learning, {len(TASKS)} text tasks, {cfg['base_model'] or 'smoke'}

TOPO-2026 (Frank Morales Aguilera). {len(TASKS)} text classification tasks learned one after another on a **frozen**
{cfg['base_model'] or 'base model'}; at test time each text is classified among **all {sum(len(x['classes']) for x in cfg['tasks'])} classes
with no task ID**.

**Method.** Each task owns MLP units of the last {len(cfg['layer_ids'])} blocks, chosen by CBP contribution utility
(budget = the size with the best validation accuracy, at most an equal share of the free units), plus its own head.
Owned units are frozen afterwards, so with a task ID nothing is forgotten. Without a task ID, the task is chosen by a
routing rule picked on validation (rule here: `{cfg['rule']}`{', components ' + str(cfg['vote']) if cfg['rule'] == 'vote' else ''}),
which compares a text with summary statistics of each task's training features (class means / k-means prototypes and
a Ledoit-Wolf shrunk covariance, standardized by each task's validation scores). No training texts are stored.
{tab}
## This checkpoint (seed {cfg['seed']})

ACC {r['ACC']:.2f}% | PLAST {r['PLAST']:.2f}% | FGT {r['FGT']:.2f}% | ACC with task ID {r['ACC_with_task_id']:.2f}% |
last task {r['last_task']:.2f}% | TOPO-2026 (last task ≥ 85 %, FGT ≤ 10 %): {'✅ certified' if r['TOPO2026_certified'] else '❌ not certified'}

| Task | Dataset | Final acc (%) | Task inference (%) | Units/layer |
|---|---|---|---|---|
{per}
## Usage

```python
from huggingface_hub import hf_hub_download
import sys, os
path = hf_hub_download("{HF_REPO_ID}", "load_gov_mask_tf5.py")
sys.path.insert(0, os.path.dirname(path))
from load_gov_mask_tf5 import GovMaskTF5
m = GovMaskTF5.from_dir("{HF_REPO_ID}")          # downloads the base model too
print(m.predict(["Stocks rallied after the earnings report.", "What a wonderful film!"]))
```
Each prediction gives the routed task, the local label (and its name when the dataset provides one) and the global class.

## Files
- `model.safetensors`: owned-unit weight changes (owned units only) and unit owners per block, one head per task,
  routing statistics needed by the rule (whitening matrix and whitened class means / prototypes per task).
- `gov_mask_config.json`: tasks, classes, sources, rule, calibration, budgets, results of this seed.
- `load_gov_mask_tf5.py`: loader and predictor (bf16 autocast on GPU, as in training). When the routing rule uses
  frozen features only (as here), a text needs 2 forward passes whatever the number of tasks: one frozen pass to
  route it, one through the chosen task's units to classify it.

## Notes
- Task boundaries are known during training (each task is learned as a unit); no task ID at test time.
- Several tasks share a domain (five binary sentiment tasks, two news-topic tasks), so routing between them is the
  main source of error without a task ID; the table above shows task inference per task.
- The HOPE-like baseline is a Continuum Memory System after Behrouz et al. (2025), not the full HOPE architecture.
"""
    open(os.path.join(out, "README.md"), "w").write(txt)


def hf_upload(out, files=None):
    """files=None: the whole folder; else only these files (README refresh, new loader)."""
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    api.create_repo(HF_REPO_ID, private=HF_PRIVATE, exist_ok=True)
    if files:
        for f in files:
            api.upload_file(path_or_fileobj=os.path.join(out, f), path_in_repo=f, repo_id=HF_REPO_ID,
                            commit_message=f"update {f}")
    else:
        api.upload_folder(folder_path=out, repo_id=HF_REPO_ID, commit_message="gov_mask_tf5 13-task task-free model")
    print(f"   ☁️  https://huggingface.co/{HF_REPO_ID}" + (f" (updated {', '.join(files)})" if files else ""))


def do_export(state, rec, holder, save):
    """holder = [(model, stats, gov)]: emptied here so the training copy is freed before the reload check."""
    model, stats, gov = holder.pop()
    cfg = export_gov_mask_tf5(model, stats, gov, rec, state["choice"]["gov_mask_tf5"], EXPORT_DIR)
    del model, stats, gov
    if device.type == "cuda":
        torch.cuda.empty_cache()
    write_readme(EXPORT_DIR, cfg, summary_rows(state))
    ok, diff = verify_export(EXPORT_DIR, rec)
    state["export"] = {"run_id": rec["run_id"], "dir": EXPORT_DIR, "verified": ok, "max_diff": diff, "uploaded": False}
    if ok and HF_REPO_ID and HF_TOKEN:
        hf_upload(EXPORT_DIR)
        state["export"].update(uploaded=True, repo=HF_REPO_ID)
    elif ok:
        print("   (no HF upload: " + ("smoke test" if not HF_REPO_ID else "no HF_TOKEN in Colab Secrets") + ")")
    save()


# ============================================================================ main
def b_final(r):
    return np.array(r["acc_matrix_test"])[-1, -1] * 100


def certified(r):
    return b_final(r) >= CERT_ACC and r["avg_forgetting"] <= CERT_FGT


def print_summary(results, note=None):
    from scipy.stats import ttest_rel
    by = {m: sorted([r for r in results if r["method"] == m], key=lambda r: r["run_id"]) for m in METHODS}
    print("\n" + "=" * 80 + "\n📊 13 TASKS, TEST, no task ID (mean ± sd over seeds)" + (f" | {note}" if note else "")
          + "\n" + "=" * 80)
    print(f"   {'method':13} {'ACC':>14} {'PLAST':>14} {'FGT':>14} {'ACC w/ task ID':>16} {'TOPO-2026':>10} seeds")
    for m in METHODS:
        rs = by[m]
        if not rs:
            continue
        f = lambda k: f"{np.mean([r[k] for r in rs]):6.2f} ± {np.std([r[k] for r in rs], ddof=1) if len(rs) > 1 else 0:4.2f}"
        print(f"   {m:13} {f('avg_test_acc'):>14} {f('plasticity'):>14} {f('avg_forgetting'):>14} "
              f"{f('acc_with_task_id'):>16} {sum(map(certified, rs)):>6}/{len(rs)}    {len(rs)}")
    print("\n" + "=" * 80 + "\n📋 EVERY METHOD, EVERY SEED\n" + "=" * 80)
    print(f"   {'seed':>4} {'method':13} {'ACC':>7} {'PLAST':>7} {'FGT':>7} {'ACC w/ ID':>10} {'last':>7}  TOPO-2026")
    for rid in range(N_RUNS):
        for m in METHODS:
            r = next((x for x in by[m] if x["run_id"] == rid), None)
            if r:
                print(f"   {SEED + rid:4d} {m:13} {r['avg_test_acc']:7.2f} {r['plasticity']:7.2f} {r['avg_forgetting']:7.2f} "
                      f"{r['acc_with_task_id']:10.2f} {b_final(r):7.2f}  {'✅' if certified(r) else '❌'}")
        print()
    print("=" * 80 + "\n📌 FINAL ACCURACY PER TASK (mean over seeds, no task ID)\n" + "=" * 80)
    print(f"   {'task':32} " + " ".join(f"{m[:9]:>9}" for m in METHODS if by[m]))
    for j, (t, name, _) in enumerate(TASKS):
        print(f"   {t} {name[:30]:30} " + " ".join(
            f"{np.mean([r['acc_matrix_test'][-1][j] * 100 for r in by[m]]):9.1f}" for m in METHODS if by[m]))
    g = by.get("gov_mask_tf5", [])
    if g:
        print(f"\n   gov_mask_tf5 task inference (% of each task's texts routed to it), mean over seeds:")
        print("   " + " ".join(f"{t}={np.mean([r['task_inference_acc'][t] for r in g]):.0f}" for t, _, _ in TASKS)
              + f" | forgetting with task ID {np.mean([r['forgetting_with_task_id'] for r in g]):.2f}%"
              + f" | units/layer {g[0]['units_per_task']} | rule {g[0].get('rule')} (validation)")
        C = np.mean([[r["routing_confusion"][t] for t, _, _ in TASKS] for r in g], 0)
        order = [t for t, _, _ in TASKS]
        pairs = sorted(((C[i, j], order[i], order[j]) for i in range(len(order)) for j in range(len(order)) if i != j),
                       reverse=True)[:8]
        print("   most frequent routing confusions (true task → chosen task: number of test texts): "
              + ", ".join(f"{a}→{b} {n:.0f}" for n, a, b in pairs))
        print("\n   paired (same seeds): gov_mask_tf5 − other")
        a = {r["run_id"]: r for r in g}
        for o in [m for m in METHODS if m != "gov_mask_tf5"]:
            b = {r["run_id"]: r for r in by[o]}
            ids = sorted(set(a) & set(b))
            if len(ids) < 2:
                continue
            for k, lab in (("avg_test_acc", "ACC"), ("avg_forgetting", "FGT")):
                d = [a[i][k] - b[i][k] for i in ids]
                p = ttest_rel([a[i][k] for i in ids], [b[i][k] for i in ids]).pvalue
                print(f"     vs {o:8} {lab}: mean {np.mean(d):+6.2f} | {sum(x > 0 for x in d)}/{len(d)} seeds > 0 | p = {p:.1e}")


def main():
    global BASE_LM, TOK, PAD_ID, DATA
    os.makedirs(SAVE_DIR, exist_ok=True)
    BASE_LM, TOK = load_lm()
    BASE_LM.eval()
    PAD_ID = TOK.pad_token_id if TOK is not None else 0
    FULL = load_all(TOK)
    DATA = FULL
    for t, name, c in TASKS:
        d = DATA[t]
        print(f"   {t}: {name[:30]:30} {len(c):3d} classes (global {c[0]}-{c[-1]}) | train {len(d['train'][1])} "
              f"/ val {len(d['val'][1])} / test {len(d['test'][1])}")
    print(f"   {len(TASKS)} tasks, {N_CLASSES} classes in total (no task ID at test)")
    if ITEM == "7":
        return main_item7()
    state = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {"choice": {}, "table": {}, "results": []}

    def save():
        json.dump(state, open(RES_PATH, "w"), indent=1)

    # ---- choices on VALIDATION (seed offset 999)
    for m, v in FIXED_CHOICES.items():
        state["choice"].setdefault(m, v)
    grids = {"ewc": ("lam", LAMBDA_GRID), "si": ("lam", LAMBDA_GRID), "hope_cms": ("C", CMS_PERIODS)}
    for m, (key, grid) in grids.items():
        if m not in METHODS or m in state["choice"]:
            continue
        DATA = reduced(FULL, VAL_TRAIN_PER_TASK)
        tab = state["table"].setdefault(m, {})
        print(f"\n🎛️  {m}: {key} on VALIDATION ({VAL_TRAIN_PER_TASK} training texts per task; final mean val acc)")
        for v in grid:
            if str(v) in tab:
                continue
            t0 = time.time()
            r = run_sequence(999, m, **{key: v}, verbose=False)
            tab[str(v)] = [r["avg_val_acc"], r["val_forgetting"]]
            print(f"   {key}={v:g}: val ACC {r['avg_val_acc']:6.2f}% | val FGT {r['val_forgetting']:6.2f}% | {time.time() - t0:.0f}s")
            save()
        state["choice"][m] = float(max(tab, key=lambda k: tab[k][0]))
        print(f"   → {key} = {state['choice'][m]:g}")
        save()
    DATA = FULL
    if "gov_mask_tf5" in METHODS and "gov_mask_tf5" not in state["choice"]:
        print("\n🧪 gov_mask_tf5 on VALIDATION (full training set): budgets with the best val accuracy, then the rule")
        t0 = time.time()
        rv, units, trials = run_gov_mask_tf3(999, None, rule=None, rules_list=TF5_RULES, name="gov_mask_tf5", pick="best")
        rule = max(TF5_RULES, key=lambda r: rv[r]["final_acc"])
        state["choice"]["gov_mask_tf5"] = {"rule": rule, "budgets": units, "vote": rv["vote"]["components"]}
        state["table"]["gov_mask_tf5"] = dict(rv, budget_trials=trials)
        print(f"   → units per layer {units} (total {sum(units.values())}) | rule {rule} | {time.time() - t0:.0f}s")
        save()
    print("\n   choices (validation): " + " | ".join(f"{m} {state['choice'][m]}" for m in METHODS if m in state["choice"]))

    # ---- 5 seeds, every method
    done = {(r["run_id"], r["method"]): r for r in state["results"]}
    for rid in range(N_RUNS):
        for m in METHODS:
            r = done.get((rid, m))
            if r is not None:
                print(f"\n▶ seed {SEED + rid} | {m} (saved)")
            else:
                kw = {}
                if m in ("ewc", "si"):
                    kw["lam"] = state["choice"][m]
                if m == "hope_cms":
                    kw["C"] = int(state["choice"][m])
                print(f"\n▶ seed {SEED + rid} | {m} {kw if kw else ''}")
                t0 = time.time()
                if m == "gov_mask_tf5":
                    c = state["choice"][m]
                    print(f"   (rule {c['rule']}, units/layer {c['budgets']})")
                    want = EXPORT and rid == EXPORT_RUN and not state.get("export")
                    r = run_gov_mask_tf3(rid, c["budgets"], rule=c["rule"], rules_list=TF5_RULES, name=m,
                                         vote_comps=c.get("vote"), verbose=True, keep=want)
                    if want:
                        r, holder = r[0], [r[1]]
                else:
                    r = run_sequence(rid, m, **kw)
                r["seconds"] = round(time.time() - t0)
                state["results"].append(r)
                save()
                if m == "gov_mask_tf5" and want:
                    do_export(state, r, holder, save)
            if "task_inference_acc" in r:
                ti = r["task_inference_acc"]
                print(f"   task inference (%): " + " ".join(f"{t}={ti[t]:.0f}" for t, _, _ in TASKS)
                      + f" | mean {np.mean(list(ti.values())):.1f} | FGT with task ID {r['forgetting_with_task_id']:.2f}%")
            print(f"   ACC {r['avg_test_acc']:.2f}% | PLAST {r['plasticity']:.2f}% | FGT {r['avg_forgetting']:.2f}% "
                  f"| ACC with task ID {r['acc_with_task_id']:.2f}% | {r.get('seconds', 0)}s")
            print(f"   TOPO-2026: last task {b_final(r):.2f}% (>= {CERT_ACC:.0f}) | FGT {r['avg_forgetting']:.2f}% "
                  f"(<= {CERT_FGT:.0f}) " + ("✅ CERTIFIED" if certified(r) else "❌ NOT CERTIFIED"))

    # ---- HF export: the exported seed was saved earlier without export -> retrain it once (same seed and budgets)
    if EXPORT and "gov_mask_tf5" in METHODS and not state.get("export") and (EXPORT_RUN, "gov_mask_tf5") in {
            (r["run_id"], r["method"]) for r in state["results"]}:
        c = state["choice"]["gov_mask_tf5"]
        print(f"\n▶ seed {SEED + EXPORT_RUN} | gov_mask_tf5: retraining once for the HF export (saved result unchanged)")
        r, kept = run_gov_mask_tf3(EXPORT_RUN, c["budgets"], rule=c["rule"], rules_list=TF5_RULES, name="gov_mask_tf5",
                                   vote_comps=c.get("vote"), verbose=False, keep=True)
        holder = [kept]; del kept
        do_export(state, r, holder, save)
    ex = state.get("export")
    if ex and ex.get("verified") and not os.path.exists(os.path.join(EXPORT_DIR, "gov_mask_config.json")):
        print(f"\n   (export folder not found at {EXPORT_DIR}: model card / loader on HF left unchanged)")
    elif ex and ex.get("verified"):                     # model card: results over all finished seeds
        cfg = json.load(open(os.path.join(EXPORT_DIR, "gov_mask_config.json")))
        write_readme(EXPORT_DIR, cfg, summary_rows(state))
        lp = os.path.join(EXPORT_DIR, "load_gov_mask_tf5.py")
        new_loader = open(lp).read() != LOADER_SRC
        if new_loader:                                  # newer loader (e.g. fast routing): check it, then ship it
            print("\n🔄 new loader: checking it on the exported model before upload")
            open(lp, "w").write(LOADER_SRC)
            rec = next(r for r in state["results"] if r["run_id"] == ex["run_id"] and r["method"] == "gov_mask_tf5")
            ok, diff = verify_export(EXPORT_DIR, rec)
            ex.update(verified=ok, max_diff=diff)
            save()
        if ex.get("uploaded") and HF_TOKEN and ex.get("verified"):
            hf_upload(EXPORT_DIR, files=["README.md", "load_gov_mask_tf5.py"] if new_loader else ["README.md"])

    print_summary(state["results"])
    print(f"\n   💾 {RES_PATH}")


if __name__ == "__main__":
    main()
