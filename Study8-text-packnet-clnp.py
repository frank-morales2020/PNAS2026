# ============================================================================
# TOPO-2026, Section 5.2: 13 text tasks WITH task identity (task-incremental, one head per task)
#
# 13 sequential text-classification tasks on a frozen-or-fine-tuned Qwen2.5-0.5B, one head per task, task ID given
# at test time. Every method sees the same model, tasks, splits and seeds (123-127).
#
#   frozen       LM frozen, only the task heads train. Zero forgetting by construction; reference, not certifiable.
#   bp           plain fine-tuning (token embeddings + last N_TRAIN_LAYERS blocks + final norm)
#   cbp          Continual Backprop using the AUTHORS' OWN CODE: CBPLinear from github.com/shibhansh/loss-of-plasticity
#                (Dohare et al., Nature 2024, MIT license), cloned at a pinned commit, on the MLP units of the trained blocks
#   gov_utility  soft anchor λ · Σ Ω·(θ − θ*)² with Ω from token usage (embedding rows) and CBP contribution
#                utility (MLP units); λ chosen on validation
#   cbp_gov      CBP (authors' code) + the utility anchor; the top-utility units are shielded from replacement
#   replay       stores REPLAY_PER_TASK texts per finished task (keeps past data: a different class of method)
#   packnet      Mallya & Lazebnik 2018, weight level (FGT = 0 by construction)
#   clnp         Golkar et al. 2019, unit level (FGT = 0 by construction)
#   gov_mask     each task owns MLP units chosen by CBP utility, frozen after the task (FGT = 0 by construction);
#                budgets chosen on validation
#
# Default: packnet, clnp, replay (TOPO_METHODS=... to choose). TOPO_ALL=1: every method above, all saved per seed
# to one results file. TOPO_GPUS=8: one process per GPU, merged at the end (see below). Metrics: ACC, PLAST,
# FGT (Chaudhry 2018), BWT (Lopez-Paz & Ranzato 2017), effective rank; TOPO-2026 certification.
# HF token: Colab Secrets (HF_TOKEN) or the environment; never written in code.
#   pip install -q transformers datasets accelerate scikit-learn   (the script clones the CBP repo itself)
# ============================================================================
import os
import json
import copy
import random
import time
import sys
import subprocess
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import ttest_1samp

import warnings
# Banking77 has 77 classes but only 500 test samples, so some classes are absent
# from a sample; a prediction of such a class still counts as an error for the
# true class, so balanced accuracy is correct. The warning is noise.
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

SMOKE = os.environ.get("TOPO_SMOKE") == "1"  # tiny random model + synthetic data, for testing the code

print("=" * 80)
print("🔬 TOPO-2026 TEXT, Section 5.2: 13 tasks with task identity")
print("=" * 80)

# ============================================================================
# 1. CONFIGURATION
# ============================================================================
SEED = 123
N_RUNS = 5                       # replicates: same LR, different seed
try:
    from google.colab import userdata

    # Retrieve your token from Colab Secrets
    HF_TOKEN = userdata.get('HF_TOKEN')
except Exception:  # not running in Colab
    HF_TOKEN = os.environ.get("HF_TOKEN")

user_or_name = 'frankmorales2020'
# Base model, not one of the governed releases, so every method starts from
# the same untouched weights.
MODEL_NAME = "Qwen/Qwen2.5-0.5B"

N_TRAIN_LAYERS = 4               # last N transformer blocks are trained (plus embeddings + final norm)
MAX_LEN = 128
N_POOL_PER_TASK = 4000           # sampled from each train split -> 80 % train / 20 % val (small datasets use all they have)
N_TEST_PER_TASK = 1000
VAL_FRACTION = 0.2
BATCH = 16
EVAL_BATCH = 64
MAX_EPOCHS = 20                  # early stopping on validation picks the best epoch
PATIENCE = 4
LR_LM = 2e-5
LR_MASK = 1e-4                   # gov_mask: LR of the per-unit changes Δ (start at 0, few units: an
                                 # adapter-style parametrization, like LoRA's usual 1e-4; full fine-tuning uses 2e-5)
LR_HEAD = 1e-3
WEIGHT_DECAY = 0.01              # not applied to embeddings, norms or biases
POOLING = "mean_last"            # "mean" | "last" | "mean_last" (concat). Qwen is causal: only the last token sees the whole text

# ZERO-FORGETTING TEXT RUN. On STL-10, λ = 1e5 (grid had stopped at 1e3) removed
# measurable forgetting for gov_utility (BWT −0.00 ± 0.05, 5 seeds) at full plasticity.
# Earlier text runs stopped at λ = 1e3 (governor) / 1e4 (EWC, SI). This run gives all
# three regularizers the SAME wider grid. bp is the anchor. No data is stored.
METHODS = ["packnet", "clnp", "replay"]   # replay stores REPLAY_PER_TASK texts per task (different class)
# TOPO_ALL=1: SECTION 5.2 IN ONE RUN. Every method of both tables of Section 5.2 is trained here, on the same
# machine, seeds 123-127, tasks and splits, and saved per seed to ONE results file (topo_text_5.2_all/results.json):
#   first table   frozen (heads only), bp, cbp (authors' code), gov_utility (λ on validation), cbp_gov (λ = GOV_LAMBDA,
#                 as cbp_gov has always run: its λ is not selected), gov_mask (budgets chosen again on validation)
#   second table  packnet, clnp, replay (and gov_mask)
# Nothing is read from earlier runs (REFERENCES off) and nothing is exported or uploaded. Resumable: run the same
# command again after a stop. Combine with TOPO_METHODS=... to run a subset into the same file.
ALL_52 = os.environ.get("TOPO_ALL") == "1"
if ALL_52:
    METHODS = ["frozen", "bp", "cbp", "gov_utility", "cbp_gov", "packnet", "clnp", "replay", "gov_mask"]
# PARALLEL (one process per GPU, or several on one GPU): give each process its own folder and methods,
#   CUDA_VISIBLE_DEVICES=0 TOPO_ALL=1 TOPO_METHODS=packnet TOPO_SAVE_DIR=./topo_52_packnet python Study8-text-packnet-clnp.py
# then combine them; the merge trains nothing that is already finished and prints the summary over all methods:
#   TOPO_ALL=1 TOPO_MERGE=./topo_52_packnet,./topo_52_clnp,... python Study8-text-packnet-clnp.py
# Same seeds and code as one long run, so the same results; only the wall-clock time changes.
MERGE_DIRS = [d.strip() for d in os.environ.get("TOPO_MERGE", "").split(",") if d.strip()]
# ONE COMMAND ON N GPUs: TOPO_GPUS=8 TOPO_ALL=1 python Study8-text-packnet-clnp.py
#   splits METHODS into N groups by expected cost, starts one process per GPU (CUDA_VISIBLE_DEVICES=i, its own folder
#   <SAVE_DIR>/part_i, its log in part_i/log.txt), waits, then merges all parts into <SAVE_DIR>/results.json and prints
#   the summary. Rerun the same command after a stop: every part resumes, finished runs are kept.
N_GPUS = int(os.environ.get("TOPO_GPUS", "0") or 0)
IS_CHILD = os.environ.get("TOPO_CHILD") == "1"
COST = {"frozen": 0.2, "bp": 1.0, "cbp": 1.2, "cbp_gov": 1.2, "replay": 1.1, "packnet": 1.3, "clnp": 1.4,
        "gov_mask": 1.6, "gov_utility": 2.0}   # rough relative run time (gov_utility: + λ grid; gov_mask: + budgets)
if os.environ.get("TOPO_METHODS"):         # e.g. TOPO_METHODS=gov_mask: same machine, same file, paired by seed
    METHODS = [m.strip() for m in os.environ["TOPO_METHODS"].split(",") if m.strip()]
MASK_METHODS = ("gov_mask", "packnet", "clnp")
# ---------------------------------------------------------------------------
# EXACT-PROTECTION BASELINES ON TEXT. Same frozen Qwen, same per-unit weight changes Δ in the
# last N_TRAIN_LAYERS MLPs, same LR (LR_MASK), tasks, splits and seeds as gov_mask. Only the
# rule that decides what each task keeps differs. FGT = 0 by construction for all three.
#   packnet (Mallya & Lazebnik 2018), WEIGHT level: train task t on all free Δ entries; in each
#     Δ matrix keep the largest-|Δ| free entries (free // tasks left; last task keeps all), set
#     the rest to 0 (= pretrained, freed), retrain on the kept entries, freeze them.
#   clnp (Golkar et al. 2019), UNIT level, activity: train task t on all free units; rank free
#     units by mean |activation| on t's texts; keep the fewest (same k per layer) whose val
#     accuracy stays within CLNP_TOL of using all free units; reset the rest to 0; retrain;
#     freeze. (Golkar et al. call the tolerance "graceful forgetting".)
#   gov_mask (read from its own run): CBP utility picks units; grow-and-verify sets k.
# Afterwards, gov_mask is exported (best-VALIDATION seed) and optionally uploaded.
# ---------------------------------------------------------------------------
CLNP_TOL = 0.005          # allowed val-accuracy drop (fraction) when trimming to active units
RETRAIN_MAX_EPOCHS = 5    # PackNet / CLNP retrain after pruning (short, as in PackNet)
GOV_MASK_DIR = "/content/drive/MyDrive/TOPO2026/topo_text_mask"   # gov_mask results + budgets
# ---------------------------------------------------------------------------
# gov_mask (text): zero forgetting by construction, budgets estimated from data
#   The pretrained Qwen weights are FROZEN. In the last N_TRAIN_LAYERS blocks every MLP
#   unit i gets a trainable change Δ_i (its gate row, up row and down column), starting
#   at 0:  W = W_pretrained + Δ · mask.  Embeddings, attention and norms stay pretrained.
#   Task t trains Δ only for its own units; units of earlier tasks are frozen and stay
#   switched on; units of later tasks are switched off when task t is evaluated, so task
#   t always sees exactly the network it was trained with -> FGT = 0 exactly.
#   WHICH units: the free units with the highest CBP contribution utility on task t's
#     training texts (measured before training: mean|a_i − ā_i| · Σ_k |W_down[k, i]|).
#   HOW MANY (k per layer, same k in each trained layer): grow and verify on VALIDATION
#     (seed offset 999): train with k = AUTO_K0, ×AUTO_K_STEP, … ; take the first k whose
#     val accuracy is within noise of the next size (tol = max(AUTO_TOL_MIN, AUTO_Z·SE)).
#   The 5 seeds then use those per-task budgets (one training per task, like λ chosen
#   on validation). Test data is never used. Budgets are saved to Drive and reused.
#   Baselines (bp, ewc, si, gov_utility) are NOT rerun: they are read from the
#   zero-FGT run (same A100 type, same seeds 123-127, same tasks and splits).
# ---------------------------------------------------------------------------
AUTO_K0 = 16             # first budget tried (units per trained layer)
AUTO_K_STEP = 4          # 16, 64, 256, 1024, ...
AUTO_TOL_MIN = 0.002     # tolerance floor (fraction of accuracy)
AUTO_Z = 1.0             # tolerance = AUTO_Z standard errors of the val accuracy
AUTO_K_RESERVE = 16      # units per layer kept free for every task still to come
REFERENCE_RESULTS = "/content/drive/MyDrive/TOPO2026/topo_text_zero_fgt/results.json"
REFERENCE_METHODS = ["bp", "ewc", "si", "gov_utility"]
REFERENCES = [   # (results.json, methods): read, not rerun; paired by seed
    (REFERENCE_RESULTS, REFERENCE_METHODS),
    (f"{GOV_MASK_DIR}/results.json", ["gov_mask"]),
]
# ---------------------------------------------------------------------------
# EXPORT (run AFTER the 5 seeds): retrain ONE seed with the saved budgets, check it matches
# the logged run, save a compact package (only the owned units' weight changes + heads; the
# base Qwen weights are NOT copied), verify it reloads exactly, then push to Hugging Face.
#   EXPORT_RUN_ID: None = normal run. 0..4 = export seed 123..127. Leave None to auto-pick the
#   seed with the highest VALIDATION ACC (never test) by setting EXPORT_RUN_ID = "best_val".
#   HF_REPO_ID: "<your-hf-username>/<repo-name>"; None = save to Drive only, no upload.
#   The repo is created PRIVATE; make it public on the Hub after you review it.
#   The HF token is read from Colab Secrets (HF_TOKEN), never written in code.
# ---------------------------------------------------------------------------
EXPORT_RUN_ID = None          # standalone export mode (not used here; see EXPORT_GOV_MASK)
EXPORT_GOV_MASK = True        # after the PackNet/CLNP seeds: export gov_mask (best-VALIDATION seed)
user_or_name = "frankmorales2020"
HF_REPO_ID = f"{user_or_name}/TOPO2026-gov_mask-Qwen2.5-0.5B-13tasks"   # None = save to Drive only
HF_PRIVATE = True
UTILITY_METHODS = ("gov_utility", "cbp_gov")
LAMBDA_METHODS = ("gov_utility", "ewc", "si")   # λ is selected on validation for each
# PHASE 2 (runs after the 5 seeds of phase 1, same GPU, resumable): a second operating point
# per regularizer, "<m>_lowfgt" = highest val ACC among λ with val FGT <= LOW_FGT_TARGET
# (if none qualifies: the λ with lowest val FGT). Chosen on validation, from the same λ table.
# Skipped for a method whose low-FGT λ equals its best-ACC λ (it would be an exact copy).
LOW_FGT_TARGET = 0.2      # % validation FGT
RUN_LOW_FGT_PHASE = False

# Standard continual-learning baselines
#   ewc    : Elastic Weight Consolidation (Kirkpatrick et al. 2017), online form:
#            diagonal empirical Fisher of the trained LM weights, summed over tasks.
#   si     : Synaptic Intelligence (Zenke et al. 2017): path-integral importance.
#   replay : experience replay of a small memory of earlier tasks' texts. Unlike
#            every other method it STORES past data: an upper reference, not a peer.
# EWC/SI importances are normalized to mean 1 over the trained weights and the
# penalty uses the same relative form as the utility governor, so λ is comparable.
EWC_FISHER_SAMPLES = 256         # training texts per task for the Fisher estimate
SI_XI = 0.1                      # SI damping (Zenke et al. default)
REPLAY_PER_TASK = 100            # texts stored per finished task

# Continual Backprop: the authors' implementation, pinned for reproducibility
LOP_REPO_URL = "https://github.com/shibhansh/loss-of-plasticity.git"
LOP_COMMIT = "3138c5556859e0e2918d40f113b40699b6575cfa"
LOP_DIR = "./loss-of-plasticity"
CBP_REPLACEMENT_RATE = 1e-4      # CBPLinear default
CBP_MATURITY = 100               # CBPLinear default
CBP_INIT = "default"             # U(±1/sqrt(fan_in)): ~ the pretrained Qwen weight scale

PRIME_ANCHORS = [2, 3, 5, 7, 11, 13]

GOV_LAMBDA = 100.0
SELECT_LAMBDA = True
FIXED_LAMBDA = {}   # all λ chosen in THIS run (text does not reproduce across runs/GPUs)
LAMBDA_GRID = [1e2, 1e3, 1e4, 1e5, 1e6]    # one grid for all three; below 1e2 forgetting was never low
GOV_LAMBDA_GRID = REG_LAMBDA_GRID = LAMBDA_GRID
UTIL_SAMPLE = 256                # examples per task used to measure MLP-unit utility
GOV_PROTECT_FRAC = 0.25          # cbp_gov: fraction of MLP units per block shielded from CBP

CERT_MAX_FGT = 10.0
CERT_MIN_ACC = 85.0

CACHE_DIR = "./text_cache"
SAVE_DIR = "./topo_text_governor"
try:   # in Colab, keep data cache and results on Google Drive so a disconnect loses nothing
    from google.colab import drive
    drive.mount("/content/drive")
    _DRIVE = "/content/drive/MyDrive/TOPO2026"
    CACHE_DIR, SAVE_DIR = f"{_DRIVE}/text_cache", f"{_DRIVE}/topo_text_packnet_clnp"
except Exception:
    pass

if SMOKE:
    N_RUNS, N_POOL_PER_TASK, N_TEST_PER_TASK, MAX_EPOCHS = 2, 200, 100, 2
    LAMBDA_GRID = GOV_LAMBDA_GRID = REG_LAMBDA_GRID = [1e2, 1e5]
    UTIL_SAMPLE = 64
    AUTO_K0, AUTO_K_RESERVE = 4, 4
    CACHE_DIR, SAVE_DIR = "./smoke_text_cache", "./smoke_topo_text_packnet_clnp"
    GOV_MASK_DIR = "./smoke_topo_text_mask"
    REFERENCE_RESULTS = "./smoke_topo_text_ref/results.json"
    REFERENCES = [(REFERENCE_RESULTS, REFERENCE_METHODS), (f"{GOV_MASK_DIR}/results.json", ["gov_mask"])]
    RETRAIN_MAX_EPOCHS = 2
if ALL_52:
    REFERENCES = []                 # every method is trained in this run: nothing is read from earlier runs
    EXPORT_GOV_MASK = False         # the released model stays as it is
    SAVE_DIR = SAVE_DIR.replace("topo_text_packnet_clnp", "topo_text_5.2_all").replace("topo_text_governor", "topo_text_5.2_all")
if os.environ.get("TOPO_SAVE_DIR"):
    SAVE_DIR = os.environ["TOPO_SAVE_DIR"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda" and torch.cuda.is_bf16_supported():
    AMP_DTYPE, USE_SCALER = torch.bfloat16, False
elif device.type == "cuda":
    AMP_DTYPE, USE_SCALER = torch.float16, True
else:
    AMP_DTYPE, USE_SCALER = None, False
print(f"   Device: {device} | AMP: {AMP_DTYPE} | Model: {MODEL_NAME} | Methods: {', '.join(METHODS)}")

# ============================================================================
# 2. TASKS: 13 text-classification datasets (raw text only, no label words)
# ============================================================================
# (task id, name, candidate HF datasets [(repo, config)], tried in order)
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


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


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
    """Synthetic token-id tasks: the label is decided by which of a few
    task-specific 'cue' tokens appear. Used only to test the code."""
    rng = np.random.RandomState(SEED)
    tasks = {}
    for t in range(13):
        k = 2 + t % 3
        cues = rng.choice(np.arange(20, 400), size=k, replace=False)
        def gen(n):
            ids, ys = [], []
            for _ in range(n):
                y = rng.randint(k)
                seq = rng.randint(14, 500, size=rng.randint(8, 30)).tolist()
                seq += [int(cues[y])] * 3 + [11, 13, 2]   # punctuation-like prime ids appear too
                rng.shuffle(seq)
                ids.append(seq)
                ys.append(y)
            return ids, ys
        tasks[chr(65 + t)] = {"name": f"synthetic {t}", "source": "synthetic", "n_classes": k,
                              "pool_ids": gen(N_POOL_PER_TASK), "test_ids": gen(N_TEST_PER_TASK)}
    return tasks


# ============================================================================
# 3. MODEL + TOKENIZER
# ============================================================================
def _hf_token():
    if not HF_TOKEN:
        print("   ℹ️ No HF_TOKEN found; trying anonymous download (fine for public models).")
    return HF_TOKEN or None


def load_lm():
    if SMOKE:
        from transformers import Qwen2Config, Qwen2Model
        cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
        set_seed(0)
        return Qwen2Model(cfg), None
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, token=_hf_token())
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    lm = AutoModel.from_pretrained(MODEL_NAME, token=_hf_token())
    return lm.float(), tok  # fp32 master weights; autocast handles speed


def tokenize_tasks(tasks, tok):
    for t, d in tasks.items():
        for name in ("pool", "test"):
            texts, ys = d[name]
            enc = tok(texts, truncation=True, max_length=MAX_LEN, add_special_tokens=False)
            d[f"{name}_ids"] = (enc["input_ids"], ys)
    return tasks


def split_tasks(tasks):
    """pool -> train / val (seeded, stratified by shuffling within the pool)."""
    data = {}
    for t, d in tasks.items():
        ids, ys = d["pool_ids"]
        perm = np.random.RandomState(SEED + ord(t[0])).permutation(len(ys))
        n_val = int(VAL_FRACTION * len(ys))
        va, tr = perm[:n_val], perm[n_val:]
        data[t] = {"train": ([ids[i] for i in tr], [ys[i] for i in tr]),
                   "val": ([ids[i] for i in va], [ys[i] for i in va]),
                   "test": d["test_ids"], "n_classes": d["n_classes"], "name": d["name"]}
    return data


def collate(id_lists, pad_id):
    L = max(1, max(len(x) for x in id_lists))
    ids = torch.full((len(id_lists), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(id_lists), L), dtype=torch.long)
    for i, x in enumerate(id_lists):
        if len(x):
            ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1
    return ids.to(device), mask.to(device)


class TextContinualModel(nn.Module):
    def __init__(self, lm, task_classes):
        super().__init__()
        self.lm = lm
        h = lm.config.hidden_size
        d = 2 * h if POOLING == "mean_last" else h
        self.heads = nn.ModuleDict({t: nn.Linear(d, k) for t, k in task_classes.items()})

    def encode(self, ids, mask):
        ctx = torch.autocast(device.type, dtype=AMP_DTYPE) if AMP_DTYPE else torch.autocast("cpu", enabled=False)
        with ctx:
            out = self.lm(input_ids=ids, attention_mask=mask).last_hidden_state
        out = out.float()
        m = mask.unsqueeze(-1).float()
        mean = (out * m).sum(1) / m.sum(1).clamp(min=1.0)          # mean over real tokens
        if POOLING == "mean":
            return mean
        last_idx = (mask.sum(1) - 1).clamp(min=0)                   # right-padded: last real token
        last = out[torch.arange(out.size(0), device=out.device), last_idx]
        return last if POOLING == "last" else torch.cat([mean, last], dim=-1)

    def forward(self, ids, mask, task):
        masked = getattr(self, "masked_mlps", None)
        if masked:                                   # gov_mask: units of tasks <= this task only
            tm = self.unit_masks.get(task, {})
            wfn = getattr(self, "weight_masks_fn", None)
            for li, mlp in masked.items():
                mlp.unit_mask = tm.get(li)
                mlp.weight_mask = wfn(task, li) if wfn else None
        return self.heads[task](self.encode(ids, mask))


def trainable_lm_params(lm):
    """Embeddings + last N_TRAIN_LAYERS blocks + final norm."""
    params = {"embed_tokens.weight": lm.embed_tokens.weight}
    L = len(lm.layers)
    for li in range(L - N_TRAIN_LAYERS, L):
        for n, p in lm.layers[li].named_parameters():
            params[f"layers.{li}.{n}"] = p
    for n, p in lm.norm.named_parameters():
        params[f"norm.{n}"] = p
    return params


# ============================================================================
# 4a. gov_mask: per-unit weight changes on frozen pretrained MLPs
# ============================================================================
class MaskedMLP(nn.Module):
    """Qwen2 MLP with frozen pretrained weights and a trainable change per unit:
    W_gate = W0_gate + Δ_gate·m (rows), W_up likewise, W_down = W0_down + Δ_down·m (columns)."""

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
        self.unit_mask = None     # (I,) 0/1; None = every unit's change applied
        self.weight_mask = None   # PackNet: (Mg, Mu, Md) full-size 0/1, overrides unit_mask
        self.rec = None           # utility recorder

    def forward(self, x):
        m = self.unit_mask
        if self.weight_mask is not None:
            Mg, Mu, Md = self.weight_mask
            Wg, Wu, Wd = self.Wg + self.dg * Mg, self.Wu + self.du * Mu, self.Wd + self.dd * Md
        elif m is None:
            Wg, Wu, Wd = self.Wg + self.dg, self.Wu + self.du, self.Wd + self.dd
        else:
            Wg = self.Wg + self.dg * m[:, None]
            Wu = self.Wu + self.du * m[:, None]
            Wd = self.Wd + self.dd * m[None, :]
        h = self.act_fn(F.linear(x, Wg)) * F.linear(x, Wu)
        if self.rec is not None:
            self.rec(h)
        return F.linear(h, Wd)


class TextMaskGovernor:
    mode = "mask"

    def __init__(self, model):
        self.model = model
        lm = model.lm
        L = len(lm.layers)
        self.layer_ids = list(range(L - N_TRAIN_LAYERS, L))
        model.masked_mlps = {}
        for li in self.layer_ids:
            mm = MaskedMLP(lm.layers[li].mlp).to(device)
            lm.layers[li].mlp = mm
            model.masked_mlps[li] = mm
        model.unit_masks = {}
        I = model.masked_mlps[self.layer_ids[0]].Wg.shape[0]
        self.I = I
        self.owner = {li: torch.full((I,), -1, dtype=torch.long, device=device) for li in self.layer_ids}
        self.t = 0
        self.k_hist, self.snapshot = [], None

    # interface used by train_task / run_sequence
    def penalty(self):
        return None

    def params(self):
        out = {}
        for li, mm in self.model.masked_mlps.items():
            out[f"{li}.dg"], out[f"{li}.du"], out[f"{li}.dd"] = mm.dg, mm.du, mm.dd
        return out

    def owned(self, li):
        return self.owner[li] >= 0

    def zero_anchor_gradients(self):
        for li, mm in self.model.masked_mlps.items():
            own = self.owned(li)
            if not own.any():
                continue
            for g, rows in ((mm.dg.grad, True), (mm.du.grad, True), (mm.dd.grad, False)):
                if g is not None:
                    if rows:
                        g[own] = 0.0
                    else:
                        g[:, own] = 0.0

    def enforce_anchors(self):
        pass                       # Δ has no weight decay and owned grads are 0: Adam leaves them exactly

    @torch.no_grad()
    def verify_integrity(self):
        if self.snapshot is None:
            return True
        for li, mm in self.model.masked_mlps.items():
            own = self.snapshot["own"][li].to(device)
            if not (torch.equal(mm.dg[own].cpu(), self.snapshot[li][0])
                    and torch.equal(mm.dd[:, own].cpu(), self.snapshot[li][2])):
                return False
        return True

    @torch.no_grad()
    def utility(self, train_ids):
        """CBP contribution utility of each MLP unit on this task's texts (current network)."""
        sample = train_ids[:UTIL_SAMPLE]
        stats = {li: {"n": 0.0, "sum": None, "abs": None} for li in self.layer_ids}
        cur = {}

        def rec_for(li):
            def rec(h):
                act = h.float()[cur["mask"].bool()]
                st = stats[li]
                if cur["pass"] == 0:
                    st["n"] += act.shape[0]
                    st["sum"] = act.sum(0) if st["sum"] is None else st["sum"] + act.sum(0)
                else:
                    d = (act - st["sum"] / max(st["n"], 1.0)).abs().sum(0)
                    st["abs"] = d if st["abs"] is None else st["abs"] + d
            return rec

        mm_all = self.model.masked_mlps
        for li, mm in mm_all.items():
            mm.rec = rec_for(li)
            mm.unit_mask = self.base_mask(li)
        self.model.eval()
        try:
            for p_ in (0, 1):
                cur["pass"] = p_
                for i in range(0, len(sample), EVAL_BATCH):
                    ids, mask = collate(sample[i:i + EVAL_BATCH], PAD_ID)
                    cur["mask"] = mask
                    self.model.encode(ids, mask)
        finally:
            for mm in mm_all.values():
                mm.rec = None
        u = {}
        for li, mm in mm_all.items():
            st = stats[li]
            mad = st["abs"] / max(st["n"], 1.0)
            Wd = mm.Wd + mm.dd * self.base_mask(li)[None, :]
            u[li] = mad * Wd.abs().sum(0).float()
        return u

    def base_mask(self, li):
        return self.owned(li).float()

    @torch.no_grad()
    def _reset_free(self):
        for li, mm in self.model.masked_mlps.items():
            free = ~self.owned(li)
            mm.dg[free] = 0.0
            mm.du[free] = 0.0
            mm.dd[:, free] = 0.0

    def learn_task(self, t, d, seed, method, k_fixed=None):
        """Train task t on its own units. k_fixed=None: grow and verify the budget on validation."""
        model, head = self.model, self.model.heads[t]
        T = len(TASK_ORDER)
        left = T - self.t - 1
        n_free = min(int((~self.owned(li)).sum()) for li in self.layer_ids)
        k_max = max(1, n_free - AUTO_K_RESERVE * left)
        u = self.utility(d["train"][0])
        order = {}
        for li in self.layer_ids:
            v = u[li].clone()
            v[self.owned(li)] = -float("inf")
            order[li] = torch.argsort(v, descending=True)      # free units first, by utility
        head_init = copy.deepcopy(head.state_dict())
        n_val = len(d["val"][1])
        grid = []
        if k_fixed is not None:
            grid = [min(int(k_fixed), k_max)]
        else:
            k = AUTO_K0
            while k < k_max:
                grid.append(k)
                k *= AUTO_K_STEP
            grid.append(k_max)
        cands, trials, ep_total, chosen = [], [], 0, None

        def ok(j):
            best = cands[j + 1][1]
            tol = max(AUTO_TOL_MIN, AUTO_Z * np.sqrt(max(best * (1 - best), 1e-4) / n_val))
            return cands[j][1] >= best - tol

        for gi, k in enumerate(grid):
            self._reset_free()
            head.load_state_dict(head_init)
            model.unit_masks[t] = {}
            for li in self.layer_ids:
                m = self.owned(li).clone()
                m[order[li][:k]] = True
                model.unit_masks[t][li] = m.float()
            v, ep = train_task(model, t, d, seed, method, self)
            ep_total += ep
            trials.append((int(k), round(float(v) * 100, 2)))
            state = ({li: (mm.dg[order[li][:k]].detach().cpu(), mm.du[order[li][:k]].detach().cpu(),
                           mm.dd[:, order[li][:k]].detach().cpu()) for li, mm in model.masked_mlps.items()},
                     copy.deepcopy(head.state_dict()))
            cands.append((k, v, state))
            if len(cands) >= 2 and ok(len(cands) - 2):
                chosen = cands[-2]
                break
            if len(cands) >= 3:
                cands[-3] = (cands[-3][0], cands[-3][1], None)   # free memory: can no longer be chosen
        if chosen is None:
            chosen = cands[-1]
        k, v, (deltas, hstate) = chosen
        with torch.no_grad():
            self._reset_free()
            for li, mm in model.masked_mlps.items():
                idx = order[li][:k]
                mm.dg[idx] = deltas[li][0].to(device)
                mm.du[idx] = deltas[li][1].to(device)
                mm.dd[:, idx] = deltas[li][2].to(device)
                self.owner[li][idx] = self.t
                model.unit_masks[t][li] = self.base_mask(li)
        head.load_state_dict(hstate)
        self.k_hist.append(int(k))
        self.t += 1
        assert self.verify_integrity(), f"units frozen before task {t} changed while learning it"
        with torch.no_grad():
            self.snapshot = {"own": {li: self.owned(li).cpu() for li in self.layer_ids}}
            for li, mm in model.masked_mlps.items():
                own = self.owned(li)
                self.snapshot[li] = (mm.dg[own].cpu(), None, mm.dd[:, own].cpu())
        return v, ep_total, trials


@torch.no_grad()
def unit_activity(gov, train_ids):
    """CLNP: mean |activation| of each MLP unit on the task's texts, all units switched on."""
    sample = train_ids[:UTIL_SAMPLE]
    acc = {li: [0.0, None] for li in gov.layer_ids}
    cur = {}

    def rec_for(li):
        def rec(h):
            a = h.float()[cur["mask"].bool()].abs()
            acc[li][0] += a.shape[0]
            acc[li][1] = a.sum(0) if acc[li][1] is None else acc[li][1] + a.sum(0)
        return rec

    mm_all = gov.model.masked_mlps
    for li, mm in mm_all.items():
        mm.rec, mm.unit_mask, mm.weight_mask = rec_for(li), None, None
    gov.model.eval()
    try:
        for i in range(0, len(sample), EVAL_BATCH):
            ids, mask = collate(sample[i:i + EVAL_BATCH], PAD_ID)
            cur["mask"] = mask
            gov.model.encode(ids, mask)
    finally:
        for mm in mm_all.values():
            mm.rec = None
    return {li: acc[li][1] / max(acc[li][0], 1.0) for li in gov.layer_ids}


class TextCLNPGovernor(TextMaskGovernor):
    """CLNP on Qwen MLP units: train on all free units, keep the most active ones (fewest that
    stay within CLNP_TOL on val), reset the rest, retrain briefly, freeze."""

    def learn_task(self, t, d, seed, method, k_fixed=None):
        model = self.model
        T = len(TASK_ORDER)
        left = T - self.t - 1
        self._reset_free()
        model.unit_masks.pop(t, None)                      # all units on (no later tasks exist yet)
        v, ep = train_task(model, t, d, seed, method, self)
        act = unit_activity(self, d["train"][0])
        order = {}
        for li in self.layer_ids:
            a = act[li].clone()
            a[self.owned(li)] = -float("inf")
            order[li] = torch.argsort(a, descending=True)
        n_free = min(int((~self.owned(li)).sum()) for li in self.layer_ids)
        k_max = max(1, n_free - left)
        full = evaluate(model, *d["val"], t)
        trials, k, c = [], k_max, 1
        while True:
            c = min(c, k_max)
            model.unit_masks[t] = {}
            for li in self.layer_ids:
                m = self.owned(li).clone()
                m[order[li][:c]] = True
                model.unit_masks[t][li] = m.float()
            a_c = evaluate(model, *d["val"], t)
            trials.append((int(c), round(float(a_c) * 100, 2)))
            if a_c >= full - CLNP_TOL:
                k = c
                break
            if c >= k_max:
                break
            c *= 2
        with torch.no_grad():                              # reset the units not kept (= pretrained)
            for li, mm in model.masked_mlps.items():
                drop = ~self.owned(li)
                drop[order[li][:k]] = False
                mm.dg[drop] = 0.0
                mm.du[drop] = 0.0
                mm.dd[:, drop] = 0.0
                model.unit_masks[t][li] = (~drop).float()          # retrain on old + kept units
        v, ep2 = train_task(model, t, d, seed + 500, method, self, max_epochs=RETRAIN_MAX_EPOCHS)
        with torch.no_grad():
            for li in self.layer_ids:
                self.owner[li][order[li][:k]] = self.t
                model.unit_masks[t][li] = self.base_mask(li)
        self.k_hist.append(int(k))
        self.t += 1
        assert self.verify_integrity(), f"units frozen before task {t} changed while learning it"
        with torch.no_grad():
            self.snapshot = {"own": {li: self.owned(li).cpu() for li in self.layer_ids}}
            for li, mm in model.masked_mlps.items():
                own = self.owned(li)
                self.snapshot[li] = (mm.dg[own].cpu(), None, mm.dd[:, own].cpu())
        return v, ep + ep2, trials


class TextPackNetGovernor(TextMaskGovernor):
    """PackNet on the per-unit changes Δ, per WEIGHT: train on free entries, keep the largest
    free entries (free // tasks left), zero the rest, retrain briefly, freeze."""
    mode = "packnet"

    def __init__(self, model):
        super().__init__(model)
        self.wown = {li: tuple(torch.full(P.shape, -1, dtype=torch.int8, device=device)
                               for P in (mm.dg, mm.du, mm.dd)) for li, mm in model.masked_mlps.items()}
        self.task_idx, self.cur_t, self.phase, self.keep = {}, None, None, None
        model.weight_masks_fn = self.masks_for

    def masks_for(self, task, li):
        if task == self.cur_t and self.phase == "train":
            return None                                    # owned (frozen) + all free entries
        if task == self.cur_t and self.phase == "retrain":
            return tuple(((o >= 0) | k).float() for o, k in zip(self.wown[li], self.keep[li]))
        i = self.task_idx.get(task)
        if i is None:
            return None
        return tuple(((o >= 0) & (o <= i)).float() for o in self.wown[li])

    def zero_anchor_gradients(self):
        for li, mm in self.model.masked_mlps.items():
            for P, o in zip((mm.dg, mm.du, mm.dd), self.wown[li]):
                if P.grad is not None:
                    P.grad[o >= 0] = 0.0

    @torch.no_grad()
    def verify_integrity(self):
        if self.snapshot is None:
            return True
        for li, mm in self.model.masked_mlps.items():
            for P, o, S in zip((mm.dg, mm.du, mm.dd), self.snapshot["own"][li], self.snapshot[li]):
                o = o.to(device)
                if not torch.equal(P[o].cpu(), S):
                    return False
        return True

    def learn_task(self, t, d, seed, method, k_fixed=None):
        model = self.model
        T = len(TASK_ORDER)
        self.cur_t, self.phase = t, "train"
        model.unit_masks.pop(t, None)
        v, ep = train_task(model, t, d, seed, method, self)
        kept_total = 0
        self.keep = {}
        with torch.no_grad():
            for li, mm in model.masked_mlps.items():
                ks = []
                for P, o in zip((mm.dg, mm.du, mm.dd), self.wown[li]):
                    free = o < 0
                    n_free = int(free.sum())
                    k = n_free if self.t == T - 1 else max(1, n_free // (T - self.t))
                    mag = P.abs().masked_fill(~free, -1.0).flatten()
                    kp = torch.zeros(mag.numel(), dtype=torch.bool, device=device)
                    kp[torch.topk(mag, k).indices] = True
                    kp = kp.view_as(free)
                    P[free & ~kp] = 0.0                    # pruned entries -> 0 (= pretrained), freed
                    ks.append(kp)
                    kept_total += k
                self.keep[li] = tuple(ks)
        self.phase = "retrain"
        v, ep2 = train_task(model, t, d, seed + 500, method, self, max_epochs=RETRAIN_MAX_EPOCHS)
        with torch.no_grad():
            for li in self.layer_ids:
                for o, kp in zip(self.wown[li], self.keep[li]):
                    o[kp] = self.t
        self.task_idx[t] = self.t
        self.cur_t = self.phase = None
        self.keep = None
        self.k_hist.append(int(kept_total))
        self.t += 1
        assert self.verify_integrity(), f"weights frozen before task {t} changed while learning it"
        with torch.no_grad():
            self.snapshot = {"own": {}}
            for li, mm in model.masked_mlps.items():
                own = tuple((o >= 0).cpu() for o in self.wown[li])
                self.snapshot["own"][li] = own
                self.snapshot[li] = tuple(P[o.to(device)].cpu() for P, o in zip((mm.dg, mm.du, mm.dd), own))
        return v, ep + ep2, []


# ============================================================================
# 4. TOPOLOGICAL GOVERNOR (text)
# ============================================================================
class TextGovernor:
    """prime   hard-pin embedding rows 2, 3, 5, 7, 11, 13 (book, Ch. 7)
       random  hard-pin 6 rows whose token frequencies match the prime tokens'
       utility anchors measured from the network after each task:
               embedding row v : Ω_v ∝ how often the task used token v
               MLP unit i      : Ω_i ∝ mean|a_i − ā_i| · Σ_k |W_down[k, i]|
                                 (CBP contribution utility)
               attention/norms : anchored with mean Ω of their block
               Ω = max over tasks (each normalized to mean 1). Penalty is
               λ · Σ Ω·(θ − θ*)² / mean(θ*²): relative change, so λ is
               comparable across tensors."""

    def __init__(self, model, mode, lam=None, seed=0, token_rank=None, tok=None):
        assert mode in ("prime", "random", "utility")
        self.model, self.mode = model, mode
        self.lam = GOV_LAMBDA if lam is None else lam
        lm = model.lm
        self.E = lm.embed_tokens.weight
        V = self.E.shape[0]
        if mode in ("prime", "random"):
            if mode == "prime":
                rows = list(PRIME_ANCHORS)
            else:
                rows = frequency_matched_rows(PRIME_ANCHORS, token_rank, V, seed)
            self.rows = rows
            self.pinned = self.E.data[rows].clone()
            names = tok.convert_ids_to_tokens(rows) if tok is not None else [str(r) for r in rows]
            ranks = [int(token_rank[r]) if token_rank is not None else -1 for r in rows]
            print(f"      🔒 Governor[{mode}]: embedding rows {rows} = tokens {names} "
                  f"(frequency ranks {ranks}) | {len(rows) * self.E.shape[1]:,}/{self.E.numel():,} values pinned")
        else:
            L = len(lm.layers)
            self.layer_ids = list(range(L - N_TRAIN_LAYERS, L))
            I = lm.layers[0].mlp.down_proj.in_features
            self.omega_emb = torch.zeros(V, device=self.E.device)
            self.omega_mlp = {li: torch.zeros(I, device=self.E.device) for li in self.layer_ids}
            self.protected = {li: torch.zeros(I, dtype=torch.bool, device=self.E.device) for li in self.layer_ids}
            self.anchor = None

    # ---- hard pinning
    def zero_anchor_gradients(self):
        if self.mode != "utility" and self.E.grad is not None:
            self.E.grad[self.rows] = 0.0

    @torch.no_grad()
    def enforce_anchors(self):
        if self.mode != "utility":
            self.E.data[self.rows] = self.pinned

    @torch.no_grad()
    def verify_integrity(self):
        return self.mode == "utility" or torch.equal(self.E.data[self.rows], self.pinned)

    @torch.no_grad()
    def release_units(self, replaced):
        """CBP replaced these MLP units: their old function is gone, so drop
        their importance and re-anchor them at their fresh weights. Without
        this the penalty pulls new random weights back toward the deleted
        unit, fighting CBP."""
        if self.mode != "utility" or self.anchor is None or not replaced:
            return
        lm = self.model.lm
        for li, idx in replaced.items():
            if idx is None or idx.numel() == 0:
                continue
            self.omega_mlp[li][idx] = 0.0
            mlp = lm.layers[li].mlp
            self.anchor[f"{li}.gate"][0][idx, :] = mlp.gate_proj.weight[idx, :]
            self.anchor[f"{li}.up"][0][idx, :] = mlp.up_proj.weight[idx, :]
            self.anchor[f"{li}.down"][0][:, idx] = mlp.down_proj.weight[:, idx]

    # ---- utility anchoring
    def penalty(self):
        if self.mode != "utility" or self.anchor is None:
            return None
        lm, a = self.model.lm, self.anchor
        pens = []
        # embedding rows used by earlier tasks
        rel = ((self.E - a["E"][0]).pow(2).mean(1)) / a["E"][1]
        used = self.omega_emb > 0
        pens.append((self.omega_emb[used] * rel[used]).mean())
        shared_w = []
        for li in self.layer_ids:
            blk, om = lm.layers[li], self.omega_mlp[li]
            mlp = blk.mlp
            unit = 0.0
            for name, W, dim in (("gate", mlp.gate_proj.weight, 1), ("up", mlp.up_proj.weight, 1),
                                 ("down", mlp.down_proj.weight, 0)):
                W0, s = a[f"{li}.{name}"]
                unit = unit + (W - W0).pow(2).mean(dim) / s
            pens.append((om * unit / 3.0).mean())
            sh = []
            for n, p in blk.named_parameters():
                if n.startswith("mlp."):
                    continue
                P0, s = a[f"{li}.{n}"]
                sh.append((p - P0).pow(2).mean() / s)
            pens.append(om.mean() * torch.stack(sh).mean())
            shared_w.append(om.mean())
        P0, s = a["norm"]
        pens.append(torch.stack(shared_w).mean() * (lm.norm.weight - P0).pow(2).mean() / s)
        return self.lam * torch.stack(pens).mean()

    @torch.no_grad()
    def consolidate(self, train_ids):
        if self.mode != "utility":
            return
        lm = self.model.lm
        V = self.E.shape[0]
        # (a) embedding rows: token usage by this task
        cnt = torch.zeros(V, device=self.E.device)
        flat = torch.tensor([t for seq in train_ids for t in seq], dtype=torch.long, device=self.E.device)
        cnt.index_add_(0, flat, torch.ones_like(flat, dtype=torch.float))
        u = cnt / cnt[cnt > 0].mean().clamp(min=1e-12)
        self.omega_emb = torch.maximum(self.omega_emb, u)
        # (b) MLP units: contribution utility on a sample of the task's inputs
        sample = train_ids[:UTIL_SAMPLE]
        stats = {li: {"n": 0.0, "sum": None, "abs": None} for li in self.layer_ids}
        cur = {}

        def hook_for(li):
            def hook(mod, inp):
                act, m = inp[0].float(), cur["mask"]
                act = act[m.bool()]                           # real tokens only, [N, I]
                st = stats[li]
                if cur["pass"] == 0:
                    st["n"] += act.shape[0]
                    st["sum"] = act.sum(0) if st["sum"] is None else st["sum"] + act.sum(0)
                else:
                    mean = st["sum"] / max(st["n"], 1.0)
                    d = (act - mean).abs().sum(0)
                    st["abs"] = d if st["abs"] is None else st["abs"] + d
            return hook

        handles = [lm.layers[li].mlp.down_proj.register_forward_pre_hook(hook_for(li)) for li in self.layer_ids]
        self.model.eval()
        try:
            for p_ in (0, 1):
                cur["pass"] = p_
                for i in range(0, len(sample), EVAL_BATCH):
                    ids, mask = collate(sample[i:i + EVAL_BATCH], PAD_ID)
                    cur["mask"] = mask
                    self.model.encode(ids, mask)
        finally:
            for h in handles:
                h.remove()
        for li in self.layer_ids:
            st = stats[li]
            mad = st["abs"] / max(st["n"], 1.0)
            u = mad * lm.layers[li].mlp.down_proj.weight.abs().sum(0).float()
            u = u / u.mean().clamp(min=1e-12)
            self.omega_mlp[li] = torch.maximum(self.omega_mlp[li], u)
            k = int(GOV_PROTECT_FRAC * len(u))
            self.protected[li] = torch.zeros_like(self.protected[li])
            if k > 0:
                self.protected[li][torch.topk(self.omega_mlp[li], k).indices] = True
        # (c) anchor = current weights, with each tensor's scale
        def snap(p):
            p0 = p.detach().clone()
            return p0, p0.pow(2).mean().clamp(min=1e-12)
        a = {"E": snap(self.E), "norm": snap(lm.norm.weight)}
        for li in self.layer_ids:
            blk = lm.layers[li]
            a[f"{li}.gate"] = snap(blk.mlp.gate_proj.weight)
            a[f"{li}.up"] = snap(blk.mlp.up_proj.weight)
            a[f"{li}.down"] = snap(blk.mlp.down_proj.weight)
            for n, p in blk.named_parameters():
                if not n.startswith("mlp."):
                    a[f"{li}.{n}"] = snap(p)
        self.anchor = a


def frequency_matched_rows(primes, token_rank, V, seed):
    """For each prime token with frequency rank r, a random other token with
    rank in [r/2, 2r + 2]; tokens never seen are matched to unseen tokens."""
    rng = np.random.RandomState(seed)
    by_rank = np.argsort(token_rank)          # by_rank[r] = token id with rank r
    n_seen = int((token_rank < V).sum()) if token_rank is not None else 0
    chosen = []
    for p in primes:
        r = int(token_rank[p])
        if r >= n_seen:                       # prime token never appears
            pool = [t for t in range(V) if token_rank[t] >= n_seen]
        else:
            lo, hi = r // 2, min(2 * r + 2, n_seen - 1)
            pool = []
            while True:  # widen the window until it holds a non-prime candidate
                pool = [int(by_rank[k]) for k in range(lo, hi + 1)]
                pool = [t for t in pool if t not in primes and t not in chosen]
                if pool or (lo == 0 and hi == n_seen - 1):
                    break
                lo, hi = max(0, lo - 2), min(n_seen - 1, hi + 2)
        pool = [t for t in pool if t not in primes and t not in chosen]
        chosen.append(int(rng.choice(pool)))
    return chosen


# ============================================================================
# 4b. CONTINUAL BACKPROP: the authors' CBPLinear (Dohare et al., Nature 2024)
# ============================================================================
def load_lop():
    """Clone github.com/shibhansh/loss-of-plasticity at a pinned commit and
    import the authors' CBPLinear. No fallback: if this fails, the CBP
    methods are not run with someone else's re-implementation."""
    if not os.path.isdir(os.path.join(LOP_DIR, "lop")):
        subprocess.run(["git", "clone", "-q", LOP_REPO_URL, LOP_DIR], check=True)
    head = subprocess.run(["git", "-C", LOP_DIR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != LOP_COMMIT:                          # parallel processes: only the first one needs to check out
        subprocess.run(["git", "-C", LOP_DIR, "checkout", "-q", LOP_COMMIT], check=True)
    sys.path.insert(0, os.path.abspath(LOP_DIR))
    from lop.algos.cbp_linear import CBPLinear, log_features
    print(f"   ✅ Continual Backprop: authors' CBPLinear from {LOP_REPO_URL} @ {LOP_COMMIT[:10]}")
    return CBPLinear, log_features


def make_gated_cbp_class(CBPLinear):
    class GatedCBPLinear(CBPLinear):
        """The authors' CBPLinear, unchanged in how it measures utility and
        picks units (get_features_to_reinit is theirs, verbatim). Two
        adaptations for a Qwen/LLaMA-style gated MLP, where a hidden unit i is
        silu(gate_proj[i]·x) * up_proj[i]·x and feeds down_proj[:, i]:
          - a replaced unit gets fresh rows in BOTH gate_proj and up_proj
          - these layers have no bias, so there is no bias to reset."""

        def __init__(self, gate, up, down, **kw):
            super().__init__(in_layer=up, out_layer=down, **kw)
            self.in_layers = [gate, up]
            self.n_replaced = 0

        def reinit_features(self, features_to_replace):
            with torch.no_grad():
                n = features_to_replace.shape[0]
                if n == 0:
                    return
                for lay in self.in_layers:
                    lay.weight.data[features_to_replace, :] = torch.empty(
                        n, lay.in_features, device=lay.weight.device, dtype=lay.weight.dtype
                    ).uniform_(-self.bound, self.bound)
                    if lay.bias is not None:
                        lay.bias.data[features_to_replace] = 0.0
                self.out_layer.weight.data[:, features_to_replace] = 0
                self.ages[features_to_replace] = 0
                self.n_replaced += n

        def reinit_shielded(self, protected=None):
            """The integration hook: governor-protected units are made
            ineligible (age held below maturity) for this selection only;
            selection itself is the authors' code."""
            if self.features is None:
                return
            if protected is not None and bool(protected.any()):
                saved = self.ages.data[protected].clone()
                self.ages.data[protected] = 0
            idx = self.get_features_to_reinit()        # authors' code (ages += 1 inside)
            if protected is not None and bool(protected.any()):
                self.ages.data[protected] = saved + 1
            self.reinit_features(idx)
            return idx
    return GatedCBPLinear


class DohareCBP:
    """One authors' CBPLinear per trained transformer block, wired to the
    block's MLP: features are logged from the input of down_proj (the hidden
    units), and replacement runs once per training step after backward, as
    in their backward-hook design."""

    def __init__(self, lm):
        CBPLinear, self.log_features = LOP
        Gated = make_gated_cbp_class(CBPLinear)
        L = len(lm.layers)
        self.layer_ids = list(range(L - N_TRAIN_LAYERS, L))
        self.units, self.handles = {}, []
        for li in self.layer_ids:
            mlp = lm.layers[li].mlp
            u = Gated(mlp.gate_proj, mlp.up_proj, mlp.down_proj,
                      replacement_rate=CBP_REPLACEMENT_RATE, maturity_threshold=CBP_MATURITY,
                      init=CBP_INIT, decay_rate=0)
            u.to(mlp.down_proj.weight.device)
            self.units[li] = u
            self.handles.append(mlp.down_proj.register_forward_pre_hook(self._hook(u)))

    def _hook(self, u):
        def hook(mod, inp):
            if mod.training:
                self.log_features(u, (inp[0].detach().float(),), None)
        return hook

    def step(self, protected=None):
        return {li: u.reinit_shielded(protected[li] if protected is not None else None)
                for li, u in self.units.items()}

    @property
    def n_replaced(self):
        return sum(u.n_replaced for u in self.units.values())

    def state(self):
        return {li: (u.util.detach().clone(), u.ages.detach().clone(),
                     u.accumulated_num_features_to_replace.detach().clone(), u.n_replaced)
                for li, u in self.units.items()}

    def load(self, st):
        for li, (util, ages, acc, n) in st.items():
            u = self.units[li]
            u.util.data.copy_(util)
            u.ages.data.copy_(ages)
            u.accumulated_num_features_to_replace.data.copy_(acc)
            u.n_replaced = n
            u.features = None

    def close(self):
        for h in self.handles:
            h.remove()


# ============================================================================
# 5. TRAIN / EVAL
# ============================================================================
@torch.no_grad()
def evaluate(model, ids_list, ys, task):
    model.eval()
    preds = []
    for i in range(0, len(ys), EVAL_BATCH):
        ids, mask = collate(ids_list[i:i + EVAL_BATCH], PAD_ID)
        preds.append(model(ids, mask, task).argmax(1).cpu())
    return balanced_accuracy_score(ys, torch.cat(preds).numpy())


@torch.no_grad()
def effective_rank(model, probe_ids):
    model.eval()
    feats = []
    for i in range(0, len(probe_ids), EVAL_BATCH):
        ids, mask = collate(probe_ids[i:i + EVAL_BATCH], PAD_ID)
        feats.append(model.encode(ids, mask))
    h = torch.cat(feats)
    s = torch.linalg.svdvals(h - h.mean(0))
    p = s / s.sum().clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))


class ParamRegularizer:
    """EWC / SI over the trained LM weights (embeddings, last blocks, norm):
    λ · Σ_k F_k (θ_k − θ*_k)² / Σ_k θ*_k², with F normalized to mean 1.
    The relative form matches the utility governor's penalty, so the same λ grid applies."""

    def __init__(self, model, mode, lam):
        assert mode in ("ewc", "si")
        self.model, self.mode, self.lam = model, mode, lam
        self.params = trainable_lm_params(model.lm)
        self.F = {k: torch.zeros_like(p) for k, p in self.params.items()}
        self.anchor, self.norm = None, None
        if mode == "si":
            self.w = {k: torch.zeros_like(p) for k, p in self.params.items()}
            self.start = {k: p.detach().clone() for k, p in self.params.items()}

    def penalty(self):
        if self.anchor is None:
            return None
        num = sum((self.F[k] * (p.float() - self.anchor[k]).pow(2)).sum() for k, p in self.params.items())
        return self.lam * num / self.norm

    def before_step(self):
        if self.mode == "si":
            self.prev = {k: p.detach().clone() for k, p in self.params.items()}
            self.grad = {k: (p.grad.detach().clone() if p.grad is not None else None)
                         for k, p in self.params.items()}

    @torch.no_grad()
    def after_step(self):
        if self.mode == "si":
            for k, p in self.params.items():
                if self.grad[k] is not None:
                    self.w[k] -= self.grad[k] * (p - self.prev[k])
            self.prev = self.grad = None

    def consolidate(self, t, d, seed):
        if self.mode == "ewc":
            F_new = self._fisher(t, d, seed)
        else:
            with torch.no_grad():
                F_new = {k: (self.w[k] / ((p - self.start[k]).pow(2) + SI_XI)).clamp(min=0)
                         for k, p in self.params.items()}
                for k, p in self.params.items():
                    self.w[k].zero_()
                    self.start[k] = p.detach().clone()
        with torch.no_grad():
            n = sum(v.numel() for v in F_new.values())
            tot = sum(v.sum() for v in F_new.values()).clamp(min=1e-12)
            for k in self.F:
                self.F[k] += F_new[k] * (n / tot)
            m = (sum(v.sum() for v in self.F.values()) / n).clamp(min=1e-12)
            for k in self.F:
                self.F[k] /= m
            self.anchor = {k: p.detach().float().clone() for k, p in self.params.items()}
            self.norm = sum(v.pow(2).sum() for v in self.anchor.values()).clamp(min=1e-12)

    def _fisher(self, t, d, seed):
        tr_ids, tr_y = d["train"]
        idx = np.random.RandomState(seed).permutation(len(tr_y))[:EWC_FISHER_SAMPLES]
        F_acc = {k: torch.zeros_like(p) for k, p in self.params.items()}
        self.model.eval()
        n_b = 0
        for i in range(0, len(idx), 8):
            b = idx[i:i + 8]
            ids, mask = collate([tr_ids[j] for j in b], PAD_ID)
            loss = F.cross_entropy(self.model(ids, mask, t).float(), torch.tensor([tr_y[j] for j in b], device=device))
            self.model.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for k, p in self.params.items():
                    if p.grad is not None:
                        F_acc[k] += p.grad.float().pow(2)
            n_b += 1
        self.model.zero_grad(set_to_none=True)
        return {k: v / max(n_b, 1) for k, v in F_acc.items()}


class TextReplay:
    """REPLAY_PER_TASK stored training texts of every finished task."""

    def __init__(self):
        self.items = []          # (task, ids, label)

    def add(self, t, d, seed):
        tr_ids, tr_y = d["train"]
        for j in np.random.RandomState(seed).permutation(len(tr_y))[:REPLAY_PER_TASK]:
            self.items.append((t, tr_ids[j], tr_y[j]))

    def __len__(self):
        return len(self.items)

    def loss(self, model, n, rng):
        pick = [self.items[j] for j in rng.randint(0, len(self.items), size=n)]
        ids, mask = collate([x[1] for x in pick], PAD_ID)
        z = model.encode(ids, mask)
        tids = np.array([x[0] for x in pick])
        y = torch.tensor([x[2] for x in pick], device=device)
        total = 0.0
        for t in np.unique(tids):                 # each text through its own task head
            m = torch.as_tensor(tids == t, device=device)
            total = total + F.cross_entropy(model.heads[str(t)](z[m]), y[m]) * m.float().mean()
        return total


def train_task(model, t, d, seed, method, governor, cbp=None, reg=None, replay=None, max_epochs=None):
    (tr_ids, tr_y), (va_ids, va_y) = d["train"], d["val"]
    head = model.heads[t]
    if method in MASK_METHODS:
        lm_params = governor.params()                    # only the per-unit changes; no decay (0 = pretrained)
        decay, no_decay = [], list(lm_params.values())
    else:
        lm_params = trainable_lm_params(model.lm) if method != "frozen" else {}
        decay = [p for n, p in lm_params.items() if p.ndim >= 2 and "embed" not in n]
        no_decay = [p for n, p in lm_params.items() if not (p.ndim >= 2 and "embed" not in n)]
    head_params = list(model.heads.parameters()) if replay is not None else list(head.parameters())
    groups = [{"params": head_params, "lr": LR_HEAD, "weight_decay": 0.0}]
    if lm_params:
        if decay:
            groups.append({"params": decay, "lr": LR_LM, "weight_decay": WEIGHT_DECAY})
        groups.append({"params": no_decay, "lr": LR_MASK if method in MASK_METHODS else LR_LM, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    scaler = torch.amp.GradScaler("cuda") if (USE_SCALER and lm_params) else None
    all_params = [p for g in groups for p in g["params"]]

    k = d["n_classes"]
    counts = torch.bincount(torch.tensor(tr_y), minlength=k).float()
    class_w = (counts.sum() / (int((counts > 0).sum()) * counts.clamp(min=1))).to(device)
    y_all = torch.tensor(tr_y, device=device)

    rng = np.random.RandomState(seed)
    hard = governor is not None and governor.mode in ("prime", "random", "mask", "packnet")
    best_val, best_state, wait, epochs = -1.0, None, 0, 0
    for epoch in range(max_epochs or MAX_EPOCHS):
        model.train()
        perm = rng.permutation(len(tr_y))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            ids, mask = collate([tr_ids[j] for j in b], PAD_ID)
            if method == "frozen":
                with torch.no_grad():
                    z = model.encode(ids, mask)
                logits = head(z)
            else:
                logits = model(ids, mask, t)
            loss = F.cross_entropy(logits, y_all[b], weight=class_w)
            if governor is not None:
                pen = governor.penalty()
                if pen is not None:
                    loss = loss + pen
            if reg is not None:
                pen = reg.penalty()
                if pen is not None:
                    loss = loss + pen
            if replay is not None and len(replay):
                loss = loss + replay.loss(model, BATCH, rng)
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
            else:
                loss.backward()
            if hard:
                governor.zero_anchor_gradients()
            if cbp is not None:   # selective reinitialization after backward, as in CBPLinear
                use_gov = governor is not None and governor.mode == "utility"
                replaced = cbp.step(governor.protected if use_gov else None)
                if use_gov:
                    governor.release_units(replaced)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            if reg is not None:
                reg.before_step()
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            if reg is not None:
                reg.after_step()
            if hard:
                governor.enforce_anchors()
        epochs = epoch + 1
        val = evaluate(model, va_ids, va_y, t)
        if val > best_val:
            best_val, wait = val, 0
            best_state = ({n: p.detach().to("cpu", copy=True) for n, p in lm_params.items()},
                          copy.deepcopy(model.heads.state_dict()), cbp.state() if cbp is not None else None)
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    with torch.no_grad():
        for n, p in lm_params.items():
            p.copy_(best_state[0][n].to(device))
    model.heads.load_state_dict(best_state[1])
    if cbp is not None:
        cbp.load(best_state[2])
    return best_val, epochs


def build_model(run_id):
    lm = copy.deepcopy(BASE_LM).to(device)
    lm.requires_grad_(False)
    set_seed(SEED + run_id)
    model = TextContinualModel(lm, {t: DATA[t]["n_classes"] for t in TASK_ORDER}).to(device)
    return model


LAM_FGT = {}   # validation FGT per (method, λ)


def save_results(path, lams, lam_table, results, tasks):
    with open(path, "w") as f:
        json.dump({"lambda": lams, "lambda_table": {m: {str(k): v for k, v in t.items()} for m, t in lam_table.items()},
                   "fixed_lambda": FIXED_LAMBDA,
                   "lambda_val_fgt": {m: {str(k): v for k, v in t.items()} for m, t in LAM_FGT.items()},
                   "cbp_source": f"{LOP_REPO_URL}@{LOP_COMMIT}", "results": results,
                   "tasks": {t: {"name": DATA[t]["name"], "n_classes": DATA[t]["n_classes"],
                                 "source": tasks[t].get("source")} for t in TASK_ORDER}}, f, indent=1)


def run_sequence(run_id, method, lam=None, n_tasks=None, verbose=True, budgets=None, keep_model=False):
    model = build_model(run_id)
    governor = cbp = reg = replay = None
    if method == "gov_mask":
        governor = TextMaskGovernor(model)       # pretrained weights frozen; only per-unit Δ train
    elif method == "clnp":
        governor = TextCLNPGovernor(model)
    elif method == "packnet":
        governor = TextPackNetGovernor(model)
    elif method != "frozen":
        for p in trainable_lm_params(model.lm).values():
            p.requires_grad_(True)
    if method in ("ewc", "si"):
        reg = ParamRegularizer(model, method, GOV_LAMBDA if lam is None else lam)
    elif method == "replay":
        replay = TextReplay()
    if method in ("gov_prime", "gov_random", "gov_utility"):
        governor = TextGovernor(model, method.split("_")[1], lam=lam, seed=SEED + run_id,
                                token_rank=TOKEN_RANK, tok=TOKENIZER)
    elif method == "cbp_gov":
        governor = TextGovernor(model, "utility", lam=lam, seed=SEED + run_id)
    if method in ("cbp", "cbp_gov"):
        cbp = DohareCBP(model.lm)
    order = TASK_ORDER[:n_tasks] if n_tasks else TASK_ORDER
    T = len(order)
    R = np.full((T, T), np.nan)
    Rv = np.full((T, T), np.nan)   # validation matrix: filled for λ-selection runs only (saves GPU)
    t0 = time.time()
    trials_all = {}
    for i, t in enumerate(order):
        if method in MASK_METHODS:
            k_fixed = None if (budgets is None or method != "gov_mask") else budgets[t]
            best_val, ep, trials = governor.learn_task(t, DATA[t], SEED + run_id * 1000 + i, method, k_fixed)
            trials_all[t] = trials
        else:
            best_val, ep = train_task(model, t, DATA[t], SEED + run_id * 1000 + i, method, governor, cbp,
                                      reg=reg, replay=replay)
        if reg is not None:
            reg.consolidate(t, DATA[t], SEED + run_id * 1000 + i)
        if replay is not None:
            replay.add(t, DATA[t], SEED + run_id * 1000 + i)
        if governor is not None and method not in MASK_METHODS:
            governor.consolidate(DATA[t]["train"][0])
            assert governor.verify_integrity(), f"pinned rows changed during task {t}"
        for j in range(i + 1):
            tj = order[j]
            R[i, j] = evaluate(model, *DATA[tj]["test"], tj)
            if run_id == 999:
                Rv[i, j] = evaluate(model, *DATA[tj]["val"], tj)
        if verbose:
            print(f"      Task {t} {DATA[t]['name'][:28]:28}: val={best_val * 100:6.2f}% ({ep} ep) | "
                  f"test={R[i, i] * 100:6.2f}% | avg so far={np.nanmean(R[i, :i + 1]) * 100:6.2f}% "
                  f"| {time.time() - t0:5.0f}s" + (f" | replaced={cbp.n_replaced}" if cbp else "")
                  + (f" | k={governor.k_hist[-1]}/layer" if method in ("gov_mask", "clnp") else "")
                  + (f" | kept {governor.k_hist[-1]:,} Δ entries" if method == "packnet" else ""))
    final, learned = R[-1], np.diag(R)
    fgt = np.array([np.nanmax(R[j:T - 1, j]) - final[j] for j in range(T - 1)])
    bwt = final[:-1] - learned[:-1]
    val_final = np.array([evaluate(model, *DATA[t]["val"], t) for t in order])
    res = {
        "run_id": run_id, "method": method,
        "gov_lambda": float(lam) if method in LAMBDA_METHODS else None,
        "units_replaced": int(cbp.n_replaced) if cbp else 0,
        "avg_test_acc": float(final.mean() * 100),
        "plasticity": float(learned.mean() * 100),
        "avg_forgetting": float(fgt.mean() * 100),
        "max_forgetting": float(fgt.max() * 100),
        "bwt": float(bwt.mean() * 100),
        "avg_val_acc": float(val_final.mean() * 100),
        "val_forgetting": (float(np.mean([np.nanmax(Rv[j:T - 1, j]) - Rv[-1, j] for j in range(T - 1)]) * 100)
                           if run_id == 999 else None),
        "effective_rank": effective_rank(model, PROBE_IDS),
        "learned_test_acc": learned.tolist(),
        "final_test_acc": final.tolist(),
        "acc_matrix_test": R.tolist(),
        "units_per_task": list(governor.k_hist) if method in MASK_METHODS else None,
        "budget_trials": trials_all if method in ("gov_mask", "clnp") else None,
    }
    if keep_model:
        return res, model, governor
    if cbp is not None:
        cbp.close()
    del model, governor, cbp, reg, replay
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


# ============================================================================
# 5b. EXPORT gov_mask (package + exact reload check + Hugging Face upload)
# ============================================================================
LOADER_SRC = r'''"""Load a TOPO gov_mask package on top of the base model and classify texts.

    from load_gov_mask import GovMask
    gm = GovMask.from_dir(".")                 # or the downloaded repo folder
    gm.predict(["Stocks rallied today"], task="A")   # -> class indices
    gm.tasks                                    # task letters, names, number of classes

Task-incremental: you must say which task a text belongs to.
"""
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer


class MaskedMLP(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.act_fn = mlp.act_fn
        self.register_buffer("Wg", mlp.gate_proj.weight.detach().clone())
        self.register_buffer("Wu", mlp.up_proj.weight.detach().clone())
        self.register_buffer("Wd", mlp.down_proj.weight.detach().clone())
        self.register_buffer("dg", torch.zeros_like(self.Wg))
        self.register_buffer("du", torch.zeros_like(self.Wu))
        self.register_buffer("dd", torch.zeros_like(self.Wd))
        self.unit_mask = None

    def forward(self, x):
        m = self.unit_mask
        Wg = self.Wg + self.dg * m[:, None]
        Wu = self.Wu + self.du * m[:, None]
        Wd = self.Wd + self.dd * m[None, :]
        return F.linear(self.act_fn(F.linear(x, Wg)) * F.linear(x, Wu), Wd)


class GovMask:
    def __init__(self, cfg, tensors, device=None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(cfg["base_model"])
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        lm = AutoModel.from_pretrained(cfg["base_model"]).float()
        self.owner = {}
        for li in cfg["layers"]:
            mm = MaskedMLP(lm.layers[li].mlp)
            idx = tensors[f"layers.{li}.unit_index"].long()
            mm.dg[idx] = tensors[f"layers.{li}.delta_gate"]
            mm.du[idx] = tensors[f"layers.{li}.delta_up"]
            mm.dd[:, idx] = tensors[f"layers.{li}.delta_down"]
            own = torch.full((mm.Wg.shape[0],), -1, dtype=torch.long)
            own[idx] = tensors[f"layers.{li}.owner"].long()
            self.owner[li] = own
            lm.layers[li].mlp = mm
        self.lm = lm.to(self.device).eval()
        self.heads = {}
        for t in cfg["task_order"]:
            h = nn.Linear(tensors[f"heads.{t}.weight"].shape[1], tensors[f"heads.{t}.weight"].shape[0])
            h.weight.data, h.bias.data = tensors[f"heads.{t}.weight"], tensors[f"heads.{t}.bias"]
            self.heads[t] = h.to(self.device).eval()
        self.tasks = cfg["tasks"]

    @classmethod
    def from_dir(cls, path, device=None):
        cfg = json.load(open(os.path.join(path, "gov_mask_config.json")))
        return cls(cfg, load_file(os.path.join(path, "gov_mask.safetensors")), device)

    @torch.no_grad()
    def predict(self, texts, task, batch=64):
        i = self.cfg["task_order"].index(task)
        for li, mm in ((li, self.lm.layers[li].mlp) for li in self.cfg["layers"]):
            o = self.owner[li]
            mm.unit_mask = ((o >= 0) & (o <= i)).float().to(self.device)   # units of tasks <= this one
        out = []
        for k in range(0, len(texts), batch):
            enc = self.tok(texts[k:k + batch], truncation=True, max_length=self.cfg["max_len"],
                           add_special_tokens=False, padding=True, return_tensors="pt").to(self.device)
            ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda"
                   else torch.autocast("cpu", enabled=False))
            with ctx:
                h = self.lm(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            h, m = h.float(), enc["attention_mask"].unsqueeze(-1).float()
            mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
            last = h[torch.arange(h.size(0)), (enc["attention_mask"].sum(1) - 1).clamp(min=0)]
            out.append(self.heads[task](torch.cat([mean, last], -1)).argmax(1).cpu())
        return torch.cat(out).tolist()
'''


def _summary_rows(results):
    by = {}
    for r in results:
        by.setdefault(r["method"], []).append(r)
    rows = []
    for m in ["gov_mask", "packnet", "clnp", "replay"] + [x for x in REFERENCE_METHODS if x in by]:
        if m not in by:
            continue
        a = np.array([r["avg_test_acc"] for r in by[m]])
        f = np.array([r["avg_forgetting"] for r in by[m]])
        p = np.array([r["plasticity"] for r in by[m]])
        rows.append(f"| {m} | {a.mean():.2f} ± {a.std(ddof=1):.2f} | {p.mean():.2f} | {f.mean():.2f} ± {f.std(ddof=1):.2f} | {len(a)} |")
    return rows


def export_gov_mask(run_id, budgets, res_path, extra_results=()):
    from safetensors.torch import save_file, load_file
    print("\n" + "=" * 80)
    print(f"📦 EXPORT gov_mask | seed {SEED + run_id} (retrained with the saved budgets)")
    print("=" * 80)
    res, model, gov = run_sequence(run_id, "gov_mask", budgets=budgets, keep_model=True)
    logged = [r for r in json.load(open(res_path))["results"]
              if r["method"] == "gov_mask" and r["run_id"] == run_id] if os.path.exists(res_path) else []
    if logged:
        d = np.max(np.abs(np.array(res["final_test_acc"]) - np.array(logged[0]["final_test_acc"]))) * 100
        print(f"   reproduces the logged seed: max per-task test difference {d:.3f} pts"
              + ("  ✅" if d < 0.05 else "  ⚠️ differs (different GPU type?) — the package holds THIS retrain"))
    assert res["avg_forgetting"] == 0.0, "gov_mask must have zero forgetting"

    out = os.path.join(SAVE_DIR, f"export_seed{SEED + run_id}")
    os.makedirs(out, exist_ok=True)
    tensors = {}
    for li, mm in model.masked_mlps.items():
        idx = torch.nonzero(gov.owner[li] >= 0).flatten()
        tensors[f"layers.{li}.unit_index"] = idx.int().cpu()
        tensors[f"layers.{li}.owner"] = gov.owner[li][idx].int().cpu()
        tensors[f"layers.{li}.delta_gate"] = mm.dg[idx].detach().float().cpu().contiguous()
        tensors[f"layers.{li}.delta_up"] = mm.du[idx].detach().float().cpu().contiguous()
        tensors[f"layers.{li}.delta_down"] = mm.dd[:, idx].detach().float().cpu().contiguous()
    for t, h in model.heads.items():
        tensors[f"heads.{t}.weight"] = h.weight.detach().float().cpu().contiguous()
        tensors[f"heads.{t}.bias"] = h.bias.detach().float().cpu().contiguous()
    save_file(tensors, os.path.join(out, "gov_mask.safetensors"))
    cfg = {"base_model": MODEL_NAME, "layers": list(model.masked_mlps.keys()), "pooling": POOLING,
           "max_len": MAX_LEN, "task_order": TASK_ORDER, "seed": SEED + run_id,
           "units_per_task_per_layer": dict(zip(TASK_ORDER, gov.k_hist)),
           "tasks": {t: {"name": DATA[t]["name"], "n_classes": DATA[t]["n_classes"]} for t in TASK_ORDER},
           "test_acc_final": dict(zip(TASK_ORDER, [round(x * 100, 2) for x in res["final_test_acc"]])),
           "avg_test_acc": round(res["avg_test_acc"], 2), "avg_forgetting": res["avg_forgetting"]}
    with open(os.path.join(out, "gov_mask_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    with open(os.path.join(out, "load_gov_mask.py"), "w") as f:
        f.write(LOADER_SRC)

    # exact reload check: fresh base model + saved file -> same test accuracy on every task
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    chk = build_model(run_id)
    g2 = TextMaskGovernor(chk)
    T2 = load_file(os.path.join(out, "gov_mask.safetensors"))
    with torch.no_grad():
        for li, mm in chk.masked_mlps.items():
            idx = T2[f"layers.{li}.unit_index"].long().to(device)
            mm.dg[idx] = T2[f"layers.{li}.delta_gate"].to(device)
            mm.du[idx] = T2[f"layers.{li}.delta_up"].to(device)
            mm.dd[:, idx] = T2[f"layers.{li}.delta_down"].to(device)
            g2.owner[li][idx] = T2[f"layers.{li}.owner"].long().to(device)
        for t, h in chk.heads.items():
            h.weight.copy_(T2[f"heads.{t}.weight"].to(device))
            h.bias.copy_(T2[f"heads.{t}.bias"].to(device))
    for i, t in enumerate(TASK_ORDER):
        chk.unit_masks[t] = {li: ((g2.owner[li] >= 0) & (g2.owner[li] <= i)).float() for li in g2.layer_ids}
    re = [evaluate(chk, *DATA[t]["test"], t) for t in TASK_ORDER]
    d = np.max(np.abs(np.array(re) - np.array(res["final_test_acc"]))) * 100
    print(f"   reload check: max per-task test difference {d:.4f} pts" + ("  ✅ exact" if d == 0 else ""))
    assert d < 0.05, "saved package does not reproduce the model"

    all_res = [r for r in (json.load(open(res_path))["results"] if os.path.exists(res_path) else [])
               if r["method"] == "gov_mask"]
    all_res += [r for r in extra_results if r["method"] in ("packnet", "clnp")]
    if REFERENCE_RESULTS and os.path.exists(REFERENCE_RESULTS):
        all_res += [r for r in json.load(open(REFERENCE_RESULTS))["results"] if r["method"] in REFERENCE_METHODS]
    rows = _summary_rows(all_res)
    size_mb = os.path.getsize(os.path.join(out, "gov_mask.safetensors")) / 1e6
    task_rows = "\n".join(f"| {t} | {DATA[t]['name']} | {DATA[t]['n_classes']} | {cfg['units_per_task_per_layer'][t]} | "
                           f"{cfg['test_acc_final'][t]:.2f} |" for t in TASK_ORDER)
    readme = f"""---
base_model: {MODEL_NAME}
library_name: transformers
license: apache-2.0
tags: [continual-learning, catastrophic-forgetting, task-incremental, text-classification, topo-cbp]
---
# Qwen2.5-0.5B + TOPO gov_mask: 13 text tasks learned in sequence, zero forgetting

**What this is.** {len(TASK_ORDER)} text-classification tasks learned one after another on top of
`{MODEL_NAME}`. The pretrained weights are frozen. In the last {N_TRAIN_LAYERS} blocks each MLP unit can
carry a learned weight change; each task owns the units it was given, they are frozen after that
task, and a task is always evaluated with only its own and earlier tasks' units. So old tasks cannot
be disturbed: forgetting is **0 by construction** (verified on every seed).

**Method (TOPO governor + CBP).** Which units: the free units with the highest CBP contribution
utility (Dohare et al., Nature 2024) on the task's training texts. How many: grow and verify on
validation (16, 64, 256, … units per layer; the smallest within noise of the next size).

**Package.** `gov_mask.safetensors` ({size_mb:.1f} MB) holds only the owned units' weight changes and
the 13 task heads; the base model is loaded from `{MODEL_NAME}`. Seed {SEED + run_id}.

## Results (test, balanced accuracy %, 5 seeds 123-127, mean ± sd)
| method | ACC | plasticity | forgetting | seeds |
|---|---|---|---|---|
{chr(10).join(rows)}

Baselines (bp, ewc, si, gov_utility) fine-tune the embeddings and last {N_TRAIN_LAYERS} blocks;
λ chosen on validation. packnet and clnp use the same frozen Qwen and per-unit changes as gov_mask:
PackNet keeps the largest weight changes, CLNP the most active units. Same tasks, splits and seeds.

## Tasks, unit budgets and this checkpoint's final test accuracy
| task | data | classes | units / layer | test acc % |
|---|---|---|---|---|
{task_rows}

## Usage
```python
from huggingface_hub import snapshot_download
import sys; path = snapshot_download("{HF_REPO_ID}"); sys.path.insert(0, path)
from load_gov_mask import GovMask
gm = GovMask.from_dir(path)
gm.predict(["The central bank raised interest rates."], task="A")
```

## Limitations
- **Task-incremental:** the task must be given at prediction time; this is not a task-free model.
- Classification heads only (not a generative/chat model). Texts truncated to {MAX_LEN} tokens.
- Capacity is finite: each new task uses free units; this checkpoint uses
  {sum(gov.k_hist)} of {gov.I} units per trained layer.
- Datasets keep their own licenses.
"""
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(readme)
    print(f"   💾 package: {out}  ({size_mb:.1f} MB weights)")

    if HF_REPO_ID:
        from huggingface_hub import HfApi
        api = HfApi(token=_hf_token())
        api.create_repo(HF_REPO_ID, private=HF_PRIVATE, exist_ok=True)
        api.upload_folder(folder_path=out, repo_id=HF_REPO_ID,
                          commit_message=f"gov_mask, 13 tasks, seed {SEED + run_id}, zero forgetting")
        print(f"   🤗 uploaded to https://huggingface.co/{HF_REPO_ID} ({'private' if HF_PRIVATE else 'public'})")
    else:
        print("   HF_REPO_ID is None: saved to Drive only, nothing uploaded")


# ============================================================================
# 6. MAIN
# ============================================================================
def mean_sd(rs, key):
    v = np.array([r[key] for r in rs], dtype=float)
    return f"{v.mean():6.2f}±{v.std(ddof=1) if len(v) > 1 else 0.0:5.2f}"


def launch_parallel(n):
    """Start one process per GPU, each with its own methods and folder; wait; return the folders to merge."""
    groups = [[] for _ in range(min(n, len(METHODS)))]
    load = [0.0] * len(groups)
    for m in sorted(METHODS, key=lambda m: -COST.get(m, 1.0)):     # longest first, to the least loaded GPU
        i = int(np.argmin(load))
        groups[i].append(m)
        load[i] += COST.get(m, 1.0)
    procs, dirs = [], []
    print(f"\n🖥️  {len(groups)} parallel processes (one per GPU):")
    for i, g in enumerate(groups):
        d = os.path.join(SAVE_DIR, f"part_{i}")
        os.makedirs(d, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), TOPO_METHODS=",".join(g), TOPO_SAVE_DIR=d,
                   TOPO_CHILD="1", TOPO_GPUS="0", TOPO_MERGE="", PYTHONUNBUFFERED="1")   # live logs
        log = open(os.path.join(d, "log.txt"), "a")
        procs.append((subprocess.Popen([sys.executable, os.path.abspath(sys.argv[0])], env=env, stdout=log,
                                       stderr=subprocess.STDOUT), g, d, log))
        dirs.append(d)
        print(f"   GPU {i}: {', '.join(g):32} → {d}/log.txt")
    t0 = time.time()
    pending = list(procs)
    while pending:
        time.sleep(60)
        for pr in list(pending):
            if pr[0].poll() is not None:
                pending.remove(pr)
                pr[3].close()
                ok = "✅" if pr[0].returncode == 0 else f"❌ exit {pr[0].returncode} (see {pr[2]}/log.txt)"
                print(f"   {', '.join(pr[1])}: finished {ok} | {time.time() - t0:.0f}s | {len(pending)} running")
    bad = [pr for pr in procs if pr[0].returncode != 0]
    if bad:
        raise RuntimeError("some parts failed; fix and rerun the same command (finished runs are kept): "
                           + "; ".join(f"{', '.join(pr[1])} → {pr[2]}/log.txt" for pr in bad))
    return dirs


def main():
    global BASE_LM, TOKENIZER, PAD_ID, DATA, TASK_ORDER, TOKEN_RANK, PROBE_IDS, LOP, MERGE_DIRS
    os.makedirs(SAVE_DIR, exist_ok=True)
    if N_GPUS > 1 and not IS_CHILD:
        if any(m in METHODS for m in ("cbp", "cbp_gov")):
            load_lop()                              # clone once, before the processes start
        if not SMOKE:                               # download the model and build the text cache once, before the
            from huggingface_hub import snapshot_download   # processes start (they then all read the same texts)
            snapshot_download(MODEL_NAME, token=HF_TOKEN)
            load_text_tasks()
        MERGE_DIRS = launch_parallel(N_GPUS)
        print("\n🔗 all parts finished: merging")
    if any(m in METHODS for m in ("cbp", "cbp_gov")):
        LOP = load_lop()

    print("\n📥 Loading model...")
    BASE_LM, TOKENIZER = load_lm()
    BASE_LM.eval()
    PAD_ID = TOKENIZER.pad_token_id if TOKENIZER is not None else 0

    print("\n📥 Loading tasks...")
    if SMOKE:
        tasks = make_smoke_tasks()
    else:
        tasks = tokenize_tasks(load_text_tasks(), TOKENIZER)
    DATA = split_tasks(tasks)
    TASK_ORDER = list(DATA.keys())
    print(f"\n📌 {len(TASK_ORDER)} TASKS (task-incremental, one head per task):")
    for t in TASK_ORDER:
        d = DATA[t]
        print(f"   {t}: {d['name']:32} {d['n_classes']:3d} classes | "
              f"train {len(d['train'][1])} / val {len(d['val'][1])} / test {len(d['test'][1])}")

    # token frequency over all training data -> ranks, for the random-row control
    V = BASE_LM.embed_tokens.weight.shape[0]
    cnt = Counter(tok for t in TASK_ORDER for seq in DATA[t]["train"][0] for tok in seq)
    TOKEN_RANK = np.full(V, V, dtype=np.int64)
    for r, (tok_id, _) in enumerate(cnt.most_common()):
        if tok_id < V:
            TOKEN_RANK[tok_id] = r
    if any(m in METHODS for m in ("gov_prime", "gov_random")):   # diagnostic for those two methods only
        names = TOKENIZER.convert_ids_to_tokens(PRIME_ANCHORS) if TOKENIZER is not None else PRIME_ANCHORS
        print(f"\n🔢 Prime rows {PRIME_ANCHORS} are tokens {names}")
        print(f"   counts in training text: {[cnt.get(p, 0) for p in PRIME_ANCHORS]} | "
              f"frequency ranks: {[int(TOKEN_RANK[p]) for p in PRIME_ANCHORS]} of {len(cnt):,} distinct tokens")

    PROBE_IDS = [ids for t in TASK_ORDER for ids in DATA[t]["test"][0][:32]]

    # λ for gov_utility, chosen on validation (seed offset 999, not a reported run)
    lams = {m: GOV_LAMBDA for m in LAMBDA_METHODS}
    lams.update(FIXED_LAMBDA)
    lam_table, results = {}, []
    # RESUME: a disconnect loses nothing; finished (seed, method) runs and chosen λ are reloaded
    res_path = os.path.join(SAVE_DIR, "results.json")
    if os.path.exists(res_path):
        with open(res_path) as f:
            old = json.load(f)
        results = old.get("results", [])
        lams.update({m: float(v) for m, v in old.get("lambda", {}).items()})
        lam_table = {m: {float(k): v for k, v in t.items()} for m, t in old.get("lambda_table", {}).items()}
        LAM_FGT.update({m: {float(k): v for k, v in t.items()} for m, t in old.get("lambda_val_fgt", {}).items()})
        print(f"\n♻️  Resuming: {len(results)} finished runs | λ values done: "
              + ", ".join(f"{m} {len(t)}/{len(LAMBDA_GRID)}" for m, t in lam_table.items()))
    if MERGE_DIRS:   # combine the folders of parallel processes into SAVE_DIR (finished runs are never retrained)
        import shutil
        have = {(r["run_id"], r["method"]) for r in results}
        for d in MERGE_DIRS:
            pth = os.path.join(d, "results.json")
            if not os.path.exists(pth):
                print(f"   ⚠️ merge: {pth} not found, skipped")
                continue
            o = json.load(open(pth))
            new = [r for r in o.get("results", []) if (r["run_id"], r["method"]) not in have]
            results += new
            have |= {(r["run_id"], r["method"]) for r in new}
            for m, v in o.get("lambda_table", {}).items():
                lam_table.setdefault(m, {}).update({float(k): x for k, x in v.items()})
            for m, v in o.get("lambda_val_fgt", {}).items():
                LAM_FGT.setdefault(m, {}).update({float(k): x for k, x in v.items()})
            for m, v in o.get("lambda", {}).items():
                if m in o.get("lambda_table", {}):          # a λ chosen on validation in that folder
                    lams[m] = float(v)
            bud = os.path.join(d, "budget_estimate.json")
            if os.path.exists(bud) and not os.path.exists(os.path.join(SAVE_DIR, "budget_estimate.json")):
                shutil.copy2(bud, os.path.join(SAVE_DIR, "budget_estimate.json"))
            print(f"   merged {pth}: {len(new)} runs")
        found = {r["method"] for r in results}
        METHODS[:] = [m for m in METHODS if m in found]
        missing = [(SEED + i, m) for m in METHODS for i in range(N_RUNS) if (i, m) not in have]
        print(f"   merge: methods {', '.join(METHODS)} | {len(results)} runs"
              + (f" | still missing (will be trained now): {missing}" if missing else " | complete"))
        save_results(res_path, lams, lam_table, results, tasks)
    for m in LAMBDA_METHODS:
        if not (SELECT_LAMBDA and m in METHODS) or m in FIXED_LAMBDA:
            continue
        grid = REG_LAMBDA_GRID if m in ("ewc", "si") else GOV_LAMBDA_GRID
        lam_table.setdefault(m, {})
        LAM_FGT.setdefault(m, {})
        print(f"\n🎛️  λ for {m} on VALIDATION (final mean val acc; val FGT shown)...")
        for l in grid:
            if l in lam_table[m]:
                print(f"   λ={l:>8g}: val ACC={lam_table[m][l]:6.2f}% | val FGT={LAM_FGT[m].get(l, float('nan')):5.2f}%  (resumed)")
                continue
            r = run_sequence(999, m, lam=l, verbose=False)
            lam_table[m][l] = r["avg_val_acc"]
            LAM_FGT[m][l] = r["val_forgetting"]
            print(f"   λ={l:>8g}: val ACC={r['avg_val_acc']:6.2f}% | val FGT={r['val_forgetting']:5.2f}%")
            save_results(res_path, lams, lam_table, results, tasks)   # per-λ checkpoint
        lams[m] = max(lam_table[m], key=lam_table[m].get)
        edge = " ⚠️ edge of grid, consider widening" if lams[m] in (grid[0], grid[-1]) else ""
        print(f"   → λ = {lams[m]:g}{edge}")
        save_results(res_path, lams, lam_table, results, tasks)
    budgets = None
    if "gov_mask" in METHODS:
        est_path = os.path.join(SAVE_DIR, "budget_estimate.json")
        if os.path.exists(est_path):
            est = json.load(open(est_path))
            print(f"\n📐 Budgets loaded from Drive: {est_path}")
        else:
            print(f"\n📐 Estimating gov_mask budgets on VALIDATION (seed offset 999, grow and verify: "
                  f"k = {AUTO_K0}, ×{AUTO_K_STEP}, … per layer; tol max({AUTO_TOL_MIN * 100:g} pts, {AUTO_Z:g}·SE))")
            r = run_sequence(999, "gov_mask", verbose=True)
            est = {"units_per_task": dict(zip(TASK_ORDER, r["units_per_task"])),
                   "trials_per_task": r["budget_trials"], "val_acc": r["avg_val_acc"],
                   "val_fgt": r["val_forgetting"], "k0": AUTO_K0, "step": AUTO_K_STEP,
                   "tol_min": AUTO_TOL_MIN, "z": AUTO_Z, "reserve": AUTO_K_RESERVE}
            with open(est_path, "w") as f:
                json.dump(est, f, indent=1)
        budgets = est["units_per_task"]
        I = BASE_LM.layers[0].mlp.down_proj.in_features
        for t in TASK_ORDER:
            tr = est["trials_per_task"].get(t, [])
            print(f"   {t} {DATA[t]['name'][:28]:28} k={budgets[t]:5d}/layer   "
                  + "  ".join(f"k={k}→{v:.2f}%" for k, v in tr))
        used = sum(budgets.values())
        print(f"   used {used} of {I} MLP units per layer ({used / I * 100:.1f}%) × {N_TRAIN_LAYERS} layers"
              f" | val ACC {est['val_acc']:.2f}% | val FGT {est['val_fgt']:.2f}%")
        print(f"   💾 {est_path}")

    if EXPORT_RUN_ID is not None:
        rid = EXPORT_RUN_ID
        if rid == "best_val":
            mine = [r for r in results if r["method"] == "gov_mask"]
            rid = max(mine, key=lambda r: r["avg_val_acc"])["run_id"]
            print(f"\n   best VALIDATION seed: {SEED + rid}")
        export_gov_mask(int(rid), budgets, res_path)
        return

    print("\n🎛️  λ used: " + ", ".join(f"{m}={lams[m]:g}" + (" (fixed)" if m in FIXED_LAMBDA else "")
                                     for m in LAMBDA_METHODS if m in METHODS))
    print("\n" + "=" * 80)
    print(f"🚀 {N_RUNS} RUNS × {len(TASK_ORDER)} TASKS × {len(METHODS)} METHODS "
          f"(lr_lm={LR_LM:g}, lr_head={LR_HEAD:g}; runs differ only in seed)")
    print("=" * 80)
    done = {(r["run_id"], r["method"]) for r in results}
    for run_id in range(N_RUNS):
        for method in METHODS:
            if (run_id, method) in done:
                continue
            print(f"\n  RUN {run_id + 1}/{N_RUNS} | seed {SEED + run_id} | {method}")
            r = run_sequence(run_id, method, lam=lams.get(method), budgets=budgets)
            results.append(r)
            print(f"    → ACC={r['avg_test_acc']:.2f}% | PLAST={r['plasticity']:.2f}% | "
                  f"FGT={r['avg_forgetting']:.2f}% | BWT={r['bwt']:.2f}% | erank={r['effective_rank']:.1f}"
                  + (f" | replaced={r['units_replaced']}" if r["units_replaced"] else "")
                  + (f" | units/layer used={sum(r['units_per_task'])}" if r.get("units_per_task") and method != "packnet"
                     else f" | Δ entries kept={sum(r['units_per_task']):,}" if r.get("units_per_task") else ""))
            save_results(res_path, lams, lam_table, results, tasks)

    # ---------------- phase 2: low-forgetting operating point
    low = {}
    if RUN_LOW_FGT_PHASE:
        print("\n" + "=" * 80)
        print(f"🎯 PHASE 2: low-forgetting λ (highest val ACC with val FGT ≤ {LOW_FGT_TARGET:g}%)")
        print("=" * 80)
        for m in LAMBDA_METHODS:
            if m not in METHODS or not LAM_FGT.get(m):
                continue
            tab = {l: (lam_table[m][l], LAM_FGT[m][l]) for l in lam_table[m] if l in LAM_FGT[m]}
            ok = [l for l, (_, f) in tab.items() if f <= LOW_FGT_TARGET]
            l_low = max(ok, key=lambda l: tab[l][0]) if ok else min(tab, key=lambda l: tab[l][1])
            note = "" if ok else f"  ⚠️ no λ reached val FGT ≤ {LOW_FGT_TARGET:g}%: lowest FGT taken"
            if l_low == lams[m]:
                print(f"   {m:12} low-FGT λ = {l_low:g} = best-ACC λ → nothing extra to run{note}")
                continue
            low[m + "_lowfgt"] = (m, l_low)
            print(f"   {m}_lowfgt: λ={l_low:g} | val ACC={tab[l_low][0]:.2f}% val FGT={tab[l_low][1]:.2f}%"
                  f"   (best-ACC λ={lams[m]:g}: val ACC={tab[lams[m]][0]:.2f}% val FGT={tab[lams[m]][1]:.2f}%){note}")
        for run_id in range(N_RUNS):
            for name, (base, l_low) in low.items():
                if (run_id, name) in done:
                    continue
                print(f"\n  RUN {run_id + 1}/{N_RUNS} | seed {SEED + run_id} | {name} (λ={l_low:g})")
                r = run_sequence(run_id, base, lam=l_low)
                r["method"] = name
                results.append(r)
                done.add((run_id, name))
                print(f"    → ACC={r['avg_test_acc']:.2f}% | PLAST={r['plasticity']:.2f}% | "
                      f"FGT={r['avg_forgetting']:.2f}% | BWT={r['bwt']:.2f}% | erank={r['effective_rank']:.1f}")
                save_results(res_path, lams, lam_table, results, tasks)
    METHODS.extend(low)          # summary, pairs and certification include the low-FGT points
    for name, (base, l_low) in low.items():
        lams[name] = l_low

    # ---------------- reference runs (read, not rerun; same seeds -> paired)
    for path, ms_ in REFERENCES:
        if not os.path.exists(path):
            print(f"\n   ⚠️ reference results not found: {path}")
            continue
        ref = json.load(open(path))
        for m in ms_:
            rr = sorted([r for r in ref["results"] if r["method"] == m and r["run_id"] < N_RUNS],
                        key=lambda r: r["run_id"])
            if len(rr) != N_RUNS:
                print(f"   ⚠️ reference {m}: {len(rr)}/{N_RUNS} runs, skipped")
                continue
            results.extend(rr)
            METHODS.append(m)
            if m in ref.get("lambda", {}):
                lams[m] = ref["lambda"][m]
        print(f"   Reference (not rerun): {path}")

    # ---------------- summary
    print("\n" + "=" * 80)
    print("📊 SUMMARY (test set, balanced accuracy %, mean ± sd over seeds)")
    print("=" * 80)
    by = {m: sorted([r for r in results if r["method"] == m], key=lambda r: r["run_id"]) for m in METHODS}
    print(f"   {'method':12} {'ACC':>13} {'PLAST':>13} {'FGT':>13} {'max FGT':>13} {'BWT':>13} {'erank':>13} {'replaced':>9}")
    for m in METHODS:
        rs = by[m]
        na = "—" if m == "frozen" else None   # frozen: only ACC is meaningful (see note below)
        print(f"   {m:12} {mean_sd(rs, 'avg_test_acc'):>13} {na or mean_sd(rs, 'plasticity'):>13} "
              f"{na or mean_sd(rs, 'avg_forgetting'):>13} {na or mean_sd(rs, 'max_forgetting'):>13} "
              f"{na or mean_sd(rs, 'bwt'):>13} {na or mean_sd(rs, 'effective_rank'):>13} "
              f"{int(np.mean([r['units_replaced'] for r in rs])):>9}")

    if "frozen" in METHODS:
        print("   — frozen reports ACC only. The LM is never trained and each task has its own head, so"
              "\n     FGT/BWT are 0 by construction, PLAST equals ACC and erank is the untrained model's."
              "\n     Its ACC is the floor a trained method must beat to justify training.")
    print("\n   Paired differences per seed (A − B). Wanted: ACC > 0, FGT < 0")
    pairs = [("gov_mask", "packnet", "gov_mask vs PackNet (same Δ setup, weight-level magnitude)"),
             ("gov_mask", "clnp", "gov_mask vs CLNP (same Δ setup, unit-level activity)"),
             ("gov_mask", "replay", "gov_mask (no stored data) vs replay (stores past texts)"),
             ("packnet", "replay", "PackNet vs replay"),
             ("clnp", "replay", "CLNP vs replay"),
             ("clnp", "packnet", "CLNP vs PackNet"),
             ("packnet", "gov_utility", "PackNet vs soft utility governor"),
             ("clnp", "gov_utility", "CLNP vs soft utility governor"),
             ("packnet", "bp", "PackNet vs no regularizer"),
             ("clnp", "bp", "CLNP vs no regularizer"),
             ("gov_mask", "bp", "gov_mask vs no regularizer"),
             ("gov_mask", "gov_utility", "gov_mask vs soft utility governor"),
             ("gov_mask", "ewc", "gov_mask vs EWC"),
             ("gov_mask", "si", "gov_mask vs SI"),
             ("gov_prime", "bp", "Prime governor vs no governor"),
             ("gov_prime", "gov_random", "Prime rows vs frequency-matched random rows (do primes matter?)"),
             ("gov_utility", "bp", "Network (utility) governor vs no governor"),
             ("gov_utility", "gov_prime", "Network anchors vs prime anchors"),
             ("cbp_gov", "cbp", "Governor on top of CBP (the integration claim)"),
             ("cbp_gov", "bp", "CBP + governor vs no governor"),
             ("cbp_gov", "gov_utility", "Does adding CBP help the governor?"),
             ("gov_utility", "ewc", "Utility governor vs EWC (Fisher importance)"),
             ("gov_utility", "si", "Utility governor vs SI (path-integral importance)"),
             ("gov_utility", "replay", "Utility governor vs replay (stores past data)"),
             ("cbp_gov", "ewc", "CBP + governor vs EWC"),
             ("cbp_gov", "si", "CBP + governor vs SI"),
             ("ewc", "si", "EWC vs SI"),
             ("cbp_gov", "replay", "CBP + governor vs replay (replay stores past data: different class)"),
             ("gov_utility_lowfgt", "gov_utility", "Governor: low-FGT λ vs best-ACC λ (cost of near-zero forgetting)"),
             ("gov_utility_lowfgt", "bp", "Low-FGT governor vs no regularizer"),
             ("gov_utility_lowfgt", "ewc_lowfgt", "At low forgetting: governor vs EWC"),
             ("gov_utility_lowfgt", "si_lowfgt", "At low forgetting: governor vs SI"),
             ("gov_utility_lowfgt", "ewc", "Low-FGT governor vs EWC (best-ACC λ)"),
             ("gov_utility_lowfgt", "si", "Low-FGT governor vs SI (best-ACC λ)"),
             ("ewc", "bp", "EWC vs no regularizer"),
             ("si", "bp", "SI vs no regularizer")]
    for a, b, title in pairs:
        if a not in by or b not in by:
            continue
        print(f"\n   {title}: {a} − {b}")
        for key, lab in (("avg_test_acc", "ACC"), ("plasticity", "PLAST"), ("avg_forgetting", "FGT")):
            diffs = [x[key] - y[key] for x, y in zip(by[a], by[b])]
            print(f"     {lab:5}: " + "  ".join(f"{v:+6.2f}" for v in diffs)
                  + f" | mean {np.mean(diffs):+6.2f} | {sum(v > 0 for v in diffs)}/{len(diffs)} seeds > 0"
                  + (f" | p = {ttest_1samp(diffs, 0).pvalue:.1e}" if len(diffs) > 1 and np.std(diffs) > 0 else ""))

    print("\n" + "=" * 80)
    print(f"🏅 CERTIFICATION (FGT < {CERT_MAX_FGT:g} %, ACC > {CERT_MIN_ACC:g} %)")
    print("=" * 80)
    for m in METHODS:
        rs = by[m]
        acc = np.mean([r["avg_test_acc"] for r in rs])
        fgt = np.mean([r["avg_forgetting"] for r in rs])
        n_pass = sum(r["avg_test_acc"] > CERT_MIN_ACC and r["avg_forgetting"] < CERT_MAX_FGT for r in rs)
        ok = acc > CERT_MIN_ACC and fgt < CERT_MAX_FGT
        if m == "frozen":
            print(f"   {m:12} ACC={acc:6.2f}%  (reference: ACC only, not certifiable)")
            continue
        tag = "✅ PASS" if ok else "❌ FAIL"
        print(f"   {m:12} ACC={acc:6.2f}%  FGT={fgt:6.2f}%  {tag}  | {n_pass}/{len(rs)} seeds pass")
    if "frozen" in by:
        f_acc = np.mean([r["avg_test_acc"] for r in by["frozen"]])
        verdict = ("frozen FAILS the ACC bar: fine-tuning is needed, so forgetting is a real risk here"
                   if f_acc <= CERT_MIN_ACC else
                   "frozen PASSES the ACC bar: these tasks do not need a fine-tuned LM")
        print(f"\n   Reference: {verdict}.")
    print(f"\n   💾 Results: {os.path.join(SAVE_DIR, 'results.json')}")
    print("=" * 80)

    # ---------------- export gov_mask (best VALIDATION seed of its own run) + optional upload
    if EXPORT_GOV_MASK:
        gm_res = os.path.join(GOV_MASK_DIR, "results.json")
        gm_bud = os.path.join(GOV_MASK_DIR, "budget_estimate.json")
        if not (os.path.exists(gm_res) and os.path.exists(gm_bud)):
            print(f"   ⚠️ gov_mask run not found in {GOV_MASK_DIR}: nothing exported")
            return
        mine = [r for r in json.load(open(gm_res))["results"] if r["method"] == "gov_mask"]
        if len(mine) < N_RUNS or any(r["avg_forgetting"] != 0.0 for r in mine):
            print(f"   ⚠️ gov_mask: {len(mine)}/{N_RUNS} seeds or non-zero forgetting: not exported")
            return
        rid = max(mine, key=lambda r: r["avg_val_acc"])["run_id"]
        print(f"\n   best VALIDATION gov_mask seed: {SEED + rid}")
        export_gov_mask(int(rid), json.load(open(gm_bud))["units_per_task"], gm_res,
                        extra_results=[r for r in results if r["method"] in ("packnet", "clnp")])


if __name__ == "__main__":
    main()