# ============================================================================
# TOPO-2026 × CONTINUAL BACKPROP
# Topological Governor (stability) integrated with Continual Backprop (plasticity)
# ----------------------------------------------------------------------------
# Dohare, Hernandez-Garcia, Lan, Rahman, Mahmood & Sutton (2024), "Loss of
# plasticity in deep continual learning", Nature 632:768-774, introduced
# Continual Backprop (CBP): keep reinitializing a small fraction of
# low-utility hidden units so the network stays able to learn. CBP addresses
# plasticity. It does not protect old tasks; its resets can erase them.
#
# This script adds the stability half. ONE contribution-utility score drives
# both mechanisms:
#
#   CBP       : lowest-utility, mature, UNPROTECTED units  -> reinitialized
#   Governor  : after each task, units with highest utility on that task
#               -> (a) protected from CBP replacement
#               -> (b) softly anchored: λ · Ω_i · ||θ_i − θ_i*||²
#
# The original prime-row hard pinning is kept as a baseline ("gov_prime"),
# with a same-size random-row control ("gov_random").
#
# Pipeline: frozen Gemma VLM -> cached image features (real STL-10 images,
# neutral prompt) -> shared residual adapter (the part that can forget and
# can lose plasticity) -> one linear head per task.
#
# Methods compared, every run, same seed:
#   frozen       adapter never trains (zero-forgetting reference)
#   bp           plain backprop on the adapter
#   gov_prime    original governor: hard-pin rows 2,3,5,7,11,13
#   gov_random   same as gov_prime, 6 random rows (control for "primes")
#   cbp          continual backprop only
#   gov_utility  utility governor only (protect + soft anchor, no resets)
#   cbp_gov      CBP + utility governor  <- the integration
#
# Metrics (test set, balanced accuracy): ACC, plasticity (acc right after
# learning each task; first/last 20% of tasks), FGT, BWT; diagnostics from
# the paper: effective rank, dormant units, weight magnitude, units replaced.
# ============================================================================

import os
import gc
import json
import copy
import random
import itertools
import sys
import subprocess

import numpy as np
from scipy.stats import ttest_1samp
import torch
import torch.nn as nn
import torch.nn.functional as F
F_ = F  # alias: the regularizers use F for importances
import torchvision
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm

print("=" * 80)
print("🔬 TOPO-2026 × CONTINUAL BACKPROP: governor (stability) + CBP (plasticity)")
print("=" * 80)

# ============================================================================
# 1. CONFIGURATION
# ============================================================================
SEED = 123
N_RUNS = 5
try:
    from google.colab import userdata

    # Retrieve your token from Colab Secrets
    HF_TOKEN = userdata.get('HF_TOKEN')
except Exception:  # not running in Colab
    HF_TOKEN = os.environ.get("HF_TOKEN")

user_or_name = 'frankmorales2020'
MODEL_NAME = f"{user_or_name}/gemma-4-e4b-unesco-optimized"
HIDDEN_STATE_INDEX = 24          # output of decoder layer 23 (before K/V-sharing boundary)
PROMPT = "Describe this image."
EXTRACT_BATCH = 16

# DATASET = "cifar100": Split CIFAR-100. SCENARIO picks how it is evaluated:
#   "class_incremental" : N_CI_TASKS tasks of 100/N_CI_TASKS classes, ONE shared
#                         100-way head, no task ID at test time. The shared head
#                         itself forgets, so `frozen` is no longer immune.
#   "task_incremental"  : same splits, one head per task, task ID given.
# DATASET = "stl10": the earlier experiments (TASK_MODE "13" or "long").
DATASET = "stl10"
SCENARIO = "class_incremental"
N_CI_TASKS = 10

# STL-10 only:
# "13"   : the 13 semantic tasks
# "long" : N_LONG_TASKS binary tasks from random STL-10 class pairs, like the
#          paper's Continual ImageNet. Plasticity loss needs long sequences.
TASK_MODE = "13"
N_LONG_TASKS = 200

CLASS_INCREMENTAL = DATASET == "cifar100" and SCENARIO == "class_incremental"
PRINT_EVERY = 20 if (DATASET == "stl10" and TASK_MODE == "long") else 1

# Your certification thresholds (trained methods only; `frozen` is a reference)
CERT_MAX_FGT = 10.0
CERT_MIN_ACC = 85.0

# QUALIFY_ONLY: run only `frozen` once and report whether the dataset/scenario
# makes it FAIL certification. Run this first; it takes minutes once features
# are cached.
QUALIFY_ONLY = False

TRAIN_BATCH = 64
MAX_EPOCHS = 20
PATIENCE = 3
VAL_FRACTION = 0.2
ADAPTER_DIM = 512      # PackNet / CLNP at the same 512 width as the other baselines (generous for them)
# ---------------------------------------------------------------------------
# ADAPTER_DIM = "auto", estimator v2 (GROW AND VERIFY)
#   v1 trained each task on ALL free units and then trimmed; the function spread over
#   the whole pool, so the measured need grew with the pool (2048/2048 used, task B
#   took 1448). v2 never trains on more units than it is testing:
#   Per task t (online, task t's own train/val data only):
#     train t on old units + k fresh units, k = AUTO_K_MIN, 2·AUTO_K_MIN, 4·AUTO_K_MIN, …
#     (each from the same starting state, same seed). Stop at the first k whose val
#     accuracy is within noise of 2k AND 4k:  acc(k) ≥ max(acc(2k), acc(4k)) − tol,
#     tol = max(AUTO_TOL_MIN, AUTO_Z · SE),  SE = sqrt(acc(1−acc)/n_val).
#     The k-unit model is kept as trained (no retrain); its units are frozen; unused
#     free units are re-initialized (CBP recycling).
#   Width: one estimation sequence on VALIDATION seed 999 with a wide pool;
#     ADAPTER_DIM = sum(k_t) × (1 + AUTO_SLACK), rounded up to AUTO_ROUND.
#     Since no task trains on more than 2k units, the estimate does not depend on the pool.
#   Test data is never used. The estimate is saved to Drive and reused on restart.
# ---------------------------------------------------------------------------
ADAPTER_POOL = 2048     # upper bound for the estimation pass only
AUTO_K_MIN = 8          # smallest budget tried (also reserved for every task still to come)
AUTO_TOL_MIN = 0.002    # tolerance floor (fraction of accuracy)
AUTO_Z = 1.0            # tolerance = AUTO_Z standard errors of the val accuracy
AUTO_LOOKAHEAD = 2      # k must match BOTH 2k and 4k (a tie between two undertrained sizes is not a plateau)
AUTO_SLACK = 0.10       # headroom: seeds differ in how many units they need
AUTO_ROUND = 64
ADAPTER_DIM_SETTING = ADAPTER_DIM
AUTO_BUDGET = ADAPTER_DIM_SETTING == "auto"
if AUTO_BUDGET:
    ADAPTER_DIM = ADAPTER_POOL   # replaced by the estimate in main() before any comparison run
WEIGHT_DECAY = 1e-4

# SELECT_HPARAMS = True: each method gets its own learning rate (and λ for the
# utility governors) chosen on VALIDATION with a separate seed; the N_RUNS main
# runs then differ ONLY in seed (true replicates). Test data is never used to
# choose. False: the old protocol, runs cycle through LR_GRID.
SELECT_HPARAMS = True
# STRESS-TEST protocol (same LR grid as the 7-method STL-10 runs). Adapter LRs start at
# 1e-4, where plain BP forgets. Below that (1e-5) the adapter barely moves and every
# method ties with `frozen` (99.15% val on STL-10), so nothing can be compared there.
# Report this openly: frozen features already solve STL-10.
# STRESS TEST: LR fixed at 1e-3 for every method. At this LR plain backprop forgets
# ~11% (val), so methods separate; at 1e-4 every strong method is already near 0.
LR_ADAPTER_SELECT = [1e-3]
LR_HEAD_SELECT = [5e-4, 1e-3, 5e-3]            # head LR candidates for `frozen` (its only trained part)
LR_HEAD_TRAINED = 1e-3                          # head LR for trained methods
# ONE λ grid for every λ method (gov_utility, cbp_gov, ewc, si), so no method gets a wider search
LAMBDA_SELECT = [0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5]   # widened upward: low-FGT λ may sit above 1000. Same grid for every method
REG_LAMBDA_SELECT = LAMBDA_SELECT

LR_GRID = [            # (lr_adapter, lr_head); used only when SELECT_HPARAMS = False
    (5e-3, 1e-3),
    (1e-3, 5e-4),
    (5e-3, 5e-3),
    (2e-3, 1e-3),
    (1e-3, 1e-3),
]

# FINAL STL-10 BENCHMARK: all 12 methods in ONE run, same seeds (123-127), same LR grid,
# same λ grid -> every comparison is paired.
#   Reference  : frozen (adapter never trains; FGT = 0 by construction)
#   No data stored (main class): bp, ewc, si, gov_prime, gov_random, cbp, gov_utility, cbp_gov
#   Data stored (REPLAY_PER_TASK examples per finished task): replay, ewc_replay, cbp_gov_replay
# ---------------------------------------------------------------------------
# FGT STUDY (no data stored only). Two questions:
#  (1) WHERE does the remaining forgetting live? After the last task, for each old
#      task j, revert one parameter group of the adapter to its state right after
#      task j (the rest stays final) and measure how much test accuracy on j comes
#      back. Groups: high-utility units for task j (top GOV_PROTECT_FRAC by the
#      governor's utility, measured right after task j), the other units, and the
#      shared parameters (LayerNorm, output bias). Heads are per task and never
#      change after their task, so ALL forgetting is adapter drift.
#  (2) Does choosing λ for LOW FORGETTING remove it? "<m>_fgt" uses the same LR as
#      <m> and the same validation runs, but picks λ = highest val ACC among those
#      with val FGT <= FGT_TARGET (if none qualify: lowest val FGT).
#      The LR is not re-chosen, because the smallest LR is ~frozen (FGT ~0 by not
#      learning), which would answer nothing.
# bp has no λ, so it has no _fgt variant; it is the anchor.
# ---------------------------------------------------------------------------
# gov_mask: utility-allocated units + CBP recycling (zero forgetting by construction).
#   After task t: the governor's utility ranks the FREE units; the top share
#   (n_free // tasks_left) becomes owned by task t and is frozen; every other free
#   unit is re-initialized (the CBP principle: recycle low-utility units) so the next
#   task gets fresh capacity. Task t is briefly retrained on its kept units first.
#   At test time task j uses only units owned by tasks <= j, so its function never
#   changes. LayerNorm and the output bias are frozen after the first task.
#   Related: PackNet (Mallya & Lazebnik 2018), HAT (Serra et al. 2018); here the
#   allocation is decided by CBP's contribution utility and freed units are recycled.
NO_STORE_METHODS = ["packnet", "clnp"]
# ---------------------------------------------------------------------------
# EXACT-PROTECTION BASELINES (task-incremental, FGT = 0 by construction, like gov_mask)
#   packnet (Mallya & Lazebnik, CVPR 2018): WEIGHT-level. Train task t on the free weights
#     (old weights frozen); keep the largest-|w| free weights in each layer, set the rest
#     to 0 (freed for later tasks), retrain on the kept weights, freeze them. LayerNorm and
#     biases are trained on the first task only, then frozen (as in PackNet). Share kept per
#     task = free // tasks left (same allocation rule as gov_mask's fixed-width variant).
#   clnp (Golkar, Kagan & Cho, 2019): NEURON-level, activity-based. Train task t on the free
#     units; rank free units by mean |activation| on t's training data; keep the smallest
#     number whose val accuracy (with old units) stays within CLNP_TOL of using all units
#     ("graceful forgetting" tolerance); re-initialize the rest; retrain on kept; freeze.
#   gov_mask differs from both: CBP contribution utility (activation variation × outgoing
#     weight) picks the units, and its auto width grows and verifies the budget instead of
#     trimming a model trained on the whole pool.
# Same features, splits, seeds (123-127), LR 1e-3 and width 512 as the stress run.
# ---------------------------------------------------------------------------
CLNP_TOL = 0.005        # allowed val-accuracy drop (fraction) when trimming to the active units
# Baselines are NOT rerun: they come from the 512-unit stress run (same features, split,
# seeds 123-127, LR 1e-3). They were stronger at 512 than at 2304, so comparing against
# them is conservative. gov_mask (equal share, 512) is included as "gov_mask@512".
REFERENCES = [   # (results.json, methods, name suffix): read, not rerun; paired by seed
    ("/content/drive/MyDrive/TOPO2026/topo_stl10_mask_stress/results.json",
     ["bp", "ewc", "si", "gov_utility", "gov_mask"], "@512"),
    ("/content/drive/MyDrive/TOPO2026/topo_stl10_mask_auto_v2/results.json", ["gov_mask"], "@auto"),
]
# ---------------------------------------------------------------------------
# EXPORT (after the comparison): the STL-10 gov_mask model, auto width (v2 run), to Hugging Face
#   Picks the gov_mask@auto seed with the highest VALIDATION ACC (never test), retrains it with
#   the same code, seed, LR and width, checks every task's test accuracy against the logged run,
#   saves a compact package (adapter, task masks, heads, feature normalization, task list,
#   loader) and verifies it reloads exactly. Then uploads it (private) with HF_TOKEN.
#   Same GPU type as the logged run (A100) reproduces exactly; another GPU may differ slightly:
#   up to EXPORT_TOL_PTS the package is still exported and the card reports the difference.
# ---------------------------------------------------------------------------
EXPORT_STL_GOV_MASK = True
STL_AUTO_RESULTS = "/content/drive/MyDrive/TOPO2026/topo_stl10_mask_auto_v2/results.json"
HF_REPO_ID_STL = f"{user_or_name}/TOPO2026-gov_mask-STL10-13tasks"   # None = save to Drive only
HF_PRIVATE = False
EXPORT_TOL_PTS = 2.0     # safety limit only: per-task test difference (points) vs the logged run. A different GPU
                         # changes rounding, so a retrain can differ by a few tenths; the model is still exported
                         # (FGT must be 0) and the card reports ITS OWN test accuracy and the difference.
EXPORT_ONLY = True       # benchmark is done: True = skip all training, only export. False = full benchmark + export
STORE_METHODS = ["replay"]       # stores REPLAY_PER_TASK examples per finished task (different class)
METHODS = NO_STORE_METHODS + STORE_METHODS
LAMBDA_METHODS = ("gov_utility", "ewc", "si")   # λ chosen on validation; *_fgt reuse the same runs
BASE_METHOD = {}
FGT_TARGET = 0.5               # % validation FGT a "_fgt" λ must stay under
FORGET_ATTRIBUTION = True      # question (1)

# Standard continual-learning baselines (reviewers will ask for these)
#   ewc    : Elastic Weight Consolidation (Kirkpatrick et al. 2017), online form:
#            diagonal empirical Fisher of the adapter, summed over tasks.
#   si     : Synaptic Intelligence (Zenke et al. 2017): path-integral importance.
#   replay : Experience replay: a small memory of earlier tasks' training
#            examples mixed into every batch. Unlike every other method it
#            STORES past data; report it as an upper-reference, not a peer.
# EWC and SI importances are normalized to mean 1 (as Ω is for gov_utility),
# so one λ grid is comparable across all regularizers.
EWC_FISHER_SAMPLES = 1024        # training examples per task used to estimate the Fisher
SI_XI = 0.1                      # SI damping (Zenke et al. default)
REPLAY_PER_TASK = 200            # examples stored per finished task
if QUALIFY_ONLY:
    METHODS, N_RUNS = ["frozen"], 1

# Class-incremental only: the "labels trick" (Zeno et al. 2018). Each task's
# cross-entropy is computed over THAT task's classes only, so training a new
# task does not push down the logits of old classes. No replay, no stored data.
# Prediction still ranges over all classes seen so far, without task ID.
LABELS_TRICK = True

# Class-incremental replay methods only: Weight Aligning after each task
# (Zhao et al. 2020) to remove the shared head's bias toward the newest classes.
WEIGHT_ALIGN = False   # tried: made CIFAR-100 replay WORSE (val ~25-38% vs ~53%); off

# Class-incremental only: how predictions are made.
#   "linear": the shared 100-way linear head (trained task by task)
#   "lda"   : statistical head. Per class, the mean of the adapter's output;
#             one shared within-class covariance (with shrinkage). Each class's
#             statistics come from its own data and are never retrained, so
#             new classes cannot overpower old ones, and with a frozen adapter
#             the result does not depend on task order. The linear head is still
#             used as the training signal for the adapter.
HEAD = "linear"
LDA_SHRINK_GRID = [0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 0.6]   # chosen on VALIDATION in the ceiling check
LDA_SHRINK = 0.1                           # overwritten by that choice
# Joint (non-continual) ceiling: what these features allow when all 100 classes
# are trained at once. No continual method can beat it.
RUN_CEILING = True

# Continual Backprop (Dohare et al. 2024)
#   "authors": their CBPLinear from github.com/shibhansh/loss-of-plasticity
#              (MIT), cloned at a pinned commit. Default.
#   "reimpl" : my re-implementation from the paper (bias correction, Adam
#              state reset, running-average utility). Kept for comparison.
CBP_IMPL = "authors"
LOP_REPO_URL = "https://github.com/shibhansh/loss-of-plasticity.git"
LOP_COMMIT = "3138c5556859e0e2918d40f113b40699b6575cfa"
LOP_DIR = "./loss-of-plasticity"
CBP_REPLACEMENT_RATE = 1e-4      # fraction of eligible units replaced per step (CBPLinear default)
CBP_MATURITY = 100               # steps a unit is immune after (re)initialization (CBPLinear default)
CBP_DECAY = 0.99                 # reimpl only: running-average decay for utility / mean activation

# Utility Topological Governor
GOV_LAMBDA = 100.0               # anchor strength (overridden by validation selection below)
SELECT_LAMBDA = True             # pick λ per governor method on VALIDATION before the main runs
GOV_LAMBDA_GRID = LAMBDA_SELECT   # legacy path (SELECT_HPARAMS=False); same grid as everything else
GOV_PROTECT_FRAC = 0.25          # fraction of adapter units shielded from CBP

# Prime-row governor (original)
PRIME_ANCHORS = [2, 3, 5, 7, 11, 13]
SAFETY_CONSTANT = 1.0 - np.prod([1.0 - (p ** -0.5) for p in PRIME_ANCHORS])  # metadata only

RUN_SHUFFLED_LABEL_CONTROL = False   # done in the 12-method final run (mean 49.39%)
# Everything goes to Google Drive. No local fallback: if Drive is not mounted, stop.
from google.colab import drive
drive.mount("/content/drive")
DRIVE_ROOT = "/content/drive/MyDrive/TOPO2026"
CACHE_DIR = f"{DRIVE_ROOT}/feature_cache"
SAVE_DIR = f"{DRIVE_ROOT}/topo_stl10_packnet_clnp"
assert DATASET == "stl10" and TASK_MODE == "13", "This run is STL-10, 13 tasks"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"   💾 Drive cache: {CACHE_DIR}\n   💾 Drive results: {SAVE_DIR}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_mode = f"{DATASET} / {SCENARIO}" if DATASET == "cifar100" else f"{DATASET} / {TASK_MODE}"
print(f"   Device: {device} | {_mode} | Methods: {', '.join(METHODS)}")

# ============================================================================
# 2. TASKS
# ============================================================================
STL_CLASSES = {
    0: "airplane", 1: "bird", 2: "car", 3: "cat", 4: "deer",
    5: "dog", 6: "horse", 7: "monkey", 8: "ship", 9: "truck",
}

TASKS_13 = {
    "A": {"name": "Animal vs Vehicle",           "class0": [1, 3, 4, 5, 6, 7], "class1": [0, 2, 8, 9]},
    "B": {"name": "Flying vs Non-Flying",        "class0": [0, 1],             "class1": [2, 3, 4, 5, 6, 7, 8, 9]},
    "C": {"name": "Mammal vs Non-Mammal",        "class0": [3, 4, 5, 6, 7],    "class1": [0, 1, 2, 8, 9]},
    "D": {"name": "Land vs Air/Water Vehicle",   "class0": [2, 9],             "class1": [0, 8]},
    "E": {"name": "Carnivore vs Herbivore",      "class0": [3, 5],             "class1": [4, 6]},
    "F": {"name": "Hoofed vs Non-Hoofed Mammal", "class0": [4, 6],             "class1": [3, 5, 7]},
    "G": {"name": "Primate vs Other Mammal",     "class0": [7],                "class1": [3, 4, 5, 6]},
    "H": {"name": "Ship vs Other Vehicle",       "class0": [8],                "class1": [0, 2, 9]},
    "I": {"name": "Cat vs Dog",                  "class0": [3],                "class1": [5]},
    "J": {"name": "Car vs Truck",                "class0": [2],                "class1": [9]},
    "K": {"name": "Deer vs Horse",               "class0": [4],                "class1": [6]},
    "L": {"name": "Airplane vs Bird",            "class0": [0],                "class1": [1]},
    "M": {"name": "Quadruped Mammal vs Bird",    "class0": [3, 4, 5, 6],       "class1": [1]},
}


def make_long_tasks(n, seed):
    """Binary tasks from random class pairs with random label orientation."""
    rng = np.random.RandomState(seed)
    pairs = list(itertools.combinations(range(10), 2))
    tasks = {}
    for i in range(n):
        a, b = pairs[rng.randint(len(pairs))]
        if rng.rand() < 0.5:
            a, b = b, a
        tasks[f"T{i:03d}"] = {"name": f"{STL_CLASSES[a]} vs {STL_CLASSES[b]}", "class0": [a], "class1": [b]}
    return tasks


def make_cifar_tasks(n_tasks, seed):
    """Split the 100 CIFAR classes (shuffled with `seed`) into n_tasks equal tasks."""
    assert 100 % n_tasks == 0, "N_CI_TASKS must divide 100"
    order = np.random.RandomState(seed).permutation(100).tolist()
    k = 100 // n_tasks
    return {f"T{i:02d}": {"name": f"classes {order[i * k:(i + 1) * k]}",
                          "classes": order[i * k:(i + 1) * k]} for i in range(n_tasks)}


if DATASET == "cifar100":
    assert SCENARIO in ("class_incremental", "task_incremental"), SCENARIO
    TASKS = make_cifar_tasks(N_CI_TASKS, SEED)
elif TASK_MODE == "13":
    TASKS = TASKS_13
    _seen = set()
    for _t, _d in TASKS.items():
        _key = frozenset([frozenset(_d["class0"]), frozenset(_d["class1"])])
        assert _key not in _seen, f"Task {_t} duplicates another task's partition"
        assert not set(_d["class0"]) & set(_d["class1"]), f"Task {_t} has overlapping classes"
        _seen.add(_key)
elif TASK_MODE == "long":
    TASKS = make_long_tasks(N_LONG_TASKS, SEED)
else:
    raise ValueError(f"Unknown TASK_MODE {TASK_MODE!r}")
TASK_ORDER = list(TASKS.keys())

if DATASET == "cifar100":
    print(f"\n📌 Split CIFAR-100: {len(TASKS)} tasks × {100 // len(TASKS)} classes "
          f"({'one shared 100-way head, no task ID' if CLASS_INCREMENTAL else 'one head per task, task ID given'})")
elif TASK_MODE == "13":
    print("\n📌 TASKS:")
    for t in TASK_ORDER:
        d = TASKS[t]
        c0 = ", ".join(STL_CLASSES[c] for c in d["class0"])
        c1 = ", ".join(STL_CLASSES[c] for c in d["class1"])
        print(f"   {t}: {d['name']:28} | 0 = {c0}  |  1 = {c1}")
else:
    print(f"\n📌 {len(TASK_ORDER)} class-pair tasks, e.g. {TASKS['T000']['name']}, {TASKS['T001']['name']}, ...")


# ============================================================================
# 3. UTILITIES
# ============================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# 4. FEATURE EXTRACTION FROM THE FROZEN VLM (runs once, then cached)
# ============================================================================
def _hf_token():
    """Gated repo: token comes from HF_TOKEN set in the configuration section."""
    if not HF_TOKEN:
        raise RuntimeError(
            f"{MODEL_NAME} is a gated repo and HF_TOKEN is empty.\n"
            "Add HF_TOKEN in Colab Secrets (key icon, left sidebar), enable notebook access,\n"
            "and run the cell from the Colab UI."
        )
    return HF_TOKEN


def load_vlm():
    token = _hf_token()
    try:
        from unsloth import FastVisionModel
        model, processor = FastVisionModel.from_pretrained(MODEL_NAME, load_in_4bit=True, token=token)
        FastVisionModel.for_inference(model)
        print("✅ Gemma loaded (Unsloth, 4-bit)")
    except Exception as e:
        print(f"⚠️ Unsloth load failed: {e!r}\n   Trying transformers...")
        from transformers import AutoModelForImageTextToText, AutoProcessor
        kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto", "token": token}
        try:  # 4-bit like the Unsloth path, so it fits on smaller GPUs
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
            how = "4-bit"
        except ImportError:
            how = "bf16 (pip install bitsandbytes for 4-bit)"
        model = AutoModelForImageTextToText.from_pretrained(MODEL_NAME, **kwargs)
        processor = AutoProcessor.from_pretrained(MODEL_NAME, token=token)
        print(f"✅ Gemma loaded (transformers, {how})")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, processor


@torch.inference_mode()
def extract_features(model, processor, dataset, split_name):
    cache_path = os.path.join(CACHE_DIR, f"{DATASET}_{split_name}_hs{HIDDEN_STATE_INDEX}.pt")
    if os.path.exists(cache_path):
        blob = torch.load(cache_path)
        print(f"   📦 Loaded cached {split_name} features: {tuple(blob['feats'].shape)}")
        return blob["feats"].float(), blob["labels"]

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    raw = dataset.labels if hasattr(dataset, "labels") else dataset.targets
    labels = torch.as_tensor(np.asarray(raw), dtype=torch.long)
    feats, checked = [], False

    for start in tqdm(range(0, len(dataset), EXTRACT_BATCH), desc=f"   Extracting {split_name}"):
        idx = range(start, min(start + EXTRACT_BATCH, len(dataset)))
        images = [dataset[i][0].convert("RGB") for i in idx]
        inputs = processor(
            text=[prompt] * len(images),
            images=[[im] for im in images],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        if not any("pixel" in k for k in inputs):
            raise RuntimeError("the processor returned no image tensor: features would come from the text only")
        inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

        try:
            out = model(**inputs, output_hidden_states=True, logits_to_keep=1)
        except TypeError:
            out = model(**inputs, output_hidden_states=True)

        hs = out.hidden_states
        if not checked:
            print(f"   hidden_states has {len(hs)} entries; using index {HIDDEN_STATE_INDEX}")
            assert len(hs) > HIDDEN_STATE_INDEX, "HIDDEN_STATE_INDEX out of range"
            checked = True

        h = hs[HIDDEN_STATE_INDEX].float()
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        feats.append(pooled.cpu().half())

    feats = torch.cat(feats)
    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save({"feats": feats, "labels": labels}, cache_path)
    print(f"   💾 Cached {split_name} features: {tuple(feats.shape)} -> {cache_path}")
    return feats.float(), labels


def get_features():
    if DATASET == "cifar100":
        trainset = torchvision.datasets.CIFAR100(root="./data", train=True, download=True)
        testset = torchvision.datasets.CIFAR100(root="./data", train=False, download=True)
    else:
        trainset = torchvision.datasets.STL10(root="./data", split="train", download=True)
        testset = torchvision.datasets.STL10(root="./data", split="test", download=True)
    print(f"   {DATASET} train: {len(trainset):,} | test: {len(testset):,}")

    need = [s for s in ("train", "test")
            if not os.path.exists(os.path.join(CACHE_DIR, f"{DATASET}_{s}_hs{HIDDEN_STATE_INDEX}.pt"))]
    model = processor = None
    if need:
        print(f"\n👁️ Loading VLM to extract: {need}")
        model, processor = load_vlm()

    Xtr_all, ytr_all = extract_features(model, processor, trainset, "train")
    Xte, yte = extract_features(model, processor, testset, "test")

    del model, processor
    free_memory()
    return Xtr_all, ytr_all, Xte, yte


# ============================================================================
# 5. SPLITS + PER-TASK DATA
# ============================================================================
def stratified_split(labels, val_fraction, seed):
    rng = np.random.RandomState(seed)
    labels = labels.numpy()
    tr, va = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = int(len(idx) * val_fraction)
        va.extend(idx[:n_val])
        tr.extend(idx[n_val:])
    return torch.as_tensor(sorted(tr)), torch.as_tensor(sorted(va))


def task_subset(X, y, task):
    if "classes" in task:  # CIFAR-100 split
        classes = torch.as_tensor(task["classes"])
        mask = torch.isin(y, classes)
        ym = y[mask]
        if CLASS_INCREMENTAL:
            yt = ym  # global class id 0..99 -> shared head
        else:
            remap = torch.full((100,), -1, dtype=torch.long)
            remap[classes] = torch.arange(len(classes))
            yt = remap[ym]  # local index -> per-task head
        return X[mask].to(device), yt.to(device)
    classes = torch.as_tensor(task["class0"] + task["class1"])
    mask = torch.isin(y, classes)
    yt = torch.isin(y[mask], torch.as_tensor(task["class1"])).long()
    return X[mask].to(device), yt.to(device)


def build_task_data(Xtr, ytr, Xva, yva, Xte, yte):
    data = {}
    for t in TASK_ORDER:
        task = TASKS[t]
        data[t] = {
            "train": task_subset(Xtr, ytr, task),
            "val": task_subset(Xva, yva, task),
            "test": task_subset(Xte, yte, task),
        }
        if DATASET == "stl10" and TASK_MODE == "13":
            n = {k: len(v[1]) for k, v in data[t].items()}
            frac1 = data[t]["train"][1].float().mean().item()
            print(f"   Task {t}: train={n['train']:5d} val={n['val']:4d} test={n['test']:5d} | label-1 share={frac1:.2f}")
    if DATASET == "cifar100":
        t0 = TASK_ORDER[0]
        print(f"   Each task: train={len(data[t0]['train'][1])} val={len(data[t0]['val'][1])} "
              f"test={len(data[t0]['test'][1])}")
    return data


# ============================================================================
# 6. MODEL: shared adapter + one head per task
# ============================================================================
class SharedAdapter(nn.Module):
    """x + up(GELU(down(LN(x)))). Hidden units of `down` are what CBP replaces
    and what the utility governor protects."""

    def __init__(self, d, r):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.down = nn.Linear(d, r)
        self.up = nn.Linear(r, d)
        nn.init.zeros_(self.up.weight)  # starts as identity
        nn.init.zeros_(self.up.bias)
        self.last_h = None

    def hidden(self, x):
        return F.gelu(self.down(self.norm(x)))

    unit_mask = None   # set per call by ContinualClassifier (gov_mask only)

    weight_mask = None   # PackNet: (down.weight mask, up.weight mask), set per call

    def forward(self, x):
        if self.weight_mask is not None:
            md, mu = self.weight_mask
            h = F.gelu(F.linear(self.norm(x), self.down.weight * md, self.down.bias))
            self.last_h = h
            return x + F.linear(h, self.up.weight * mu, self.up.bias)
        h = self.hidden(x)
        if self.unit_mask is not None:
            h = h * self.unit_mask
        self.last_h = h
        return x + self.up(h)


def n_outputs(task):
    return len(task["classes"]) if "classes" in task else 2



class LDAHead:
    """Incremental LDA on the adapter's output z. Keeps per-class sums and
    counts plus the global Gram matrix, so adding a task is exact: after any
    sequence of tasks the statistics equal those of joint training (for a
    fixed adapter). logits_c = z·Σ⁻¹μ_c − ½ μ_cᵀΣ⁻¹μ_c (equal class priors)."""

    def __init__(self, d, n_classes=100, shrink=None):
        self.d, self.C = d, n_classes
        self.shrink = LDA_SHRINK if shrink is None else shrink
        self.sum = torch.zeros(n_classes, d, dtype=torch.float64, device=device)
        self.n = torch.zeros(n_classes, dtype=torch.float64, device=device)
        self.G = torch.zeros(d, d, dtype=torch.float64, device=device)
        self.N = 0
        self.W = torch.zeros(n_classes, d, device=device)
        self.b = torch.zeros(n_classes, device=device)

    @torch.no_grad()
    def update(self, Z, y):
        Z = Z.double()
        self.sum.index_add_(0, y, Z)
        self.n += torch.bincount(y, minlength=self.C).double()
        self.G += Z.T @ Z
        self.N += len(y)
        self.solve()

    @torch.no_grad()
    def solve(self):
        seen = self.n > 0
        k = int(seen.sum())
        mu = self.sum[seen] / self.n[seen, None]
        within = self.G - (self.n[seen, None] * mu).T @ mu
        S = within / max(self.N - k, 1)
        a = self.shrink
        S = (1 - a) * S + a * (torch.trace(S) / self.d) * torch.eye(self.d, dtype=S.dtype, device=S.device)
        P = torch.linalg.solve(S, mu.T)                     # d × k
        self.W.zero_()
        self.b.zero_()
        self.W[seen] = P.T.float()
        self.b[seen] = (-0.5 * (mu * P.T).sum(1)).float()

    def logits(self, z):
        return z @ self.W.T + self.b


class ContinualClassifier(nn.Module):
    """Task-incremental: one head per task, task ID selects it.
    Class-incremental: one shared 100-way head; logits of classes not yet seen
    are masked out, and the task ID is ignored at prediction time."""

    def __init__(self, d, r, task_ids):
        super().__init__()
        self.adapter = SharedAdapter(d, r)
        self.ci = CLASS_INCREMENTAL
        if self.ci:
            self.heads = nn.ModuleDict({"shared": nn.Linear(d, 100)})
            self.register_buffer("seen", torch.zeros(100, dtype=torch.bool))
        else:
            self.heads = nn.ModuleDict({t: nn.Linear(d, n_outputs(TASKS[t])) for t in task_ids})

    def head_for(self, task_id):
        return self.heads["shared"] if self.ci else self.heads[task_id]

    def set_seen(self, classes):
        if self.ci:
            self.seen[torch.as_tensor(classes, device=self.seen.device)] = True

    def forward(self, x, task_id):
        masks = getattr(self, "task_masks", None)
        self.adapter.unit_mask = masks.get(task_id) if masks else None
        wmasks = getattr(self, "task_wmasks", None)
        self.adapter.weight_mask = wmasks.get(task_id) if wmasks else None
        z = self.adapter(x)
        if self.ci and getattr(self, "use_lda", False):
            logits = self.lda.logits(z)       # prediction with the statistical head
        else:
            logits = self.head_for(task_id)(z)
        if self.ci:
            logits = logits.masked_fill(~self.seen, -1e9)
        return logits


# ============================================================================
# 7. CONTINUAL BACKPROP (Dohare et al., Nature 2024) on the adapter's hidden units
# ============================================================================
class ContinualBackprop:
    """Contribution utility per hidden unit i (mean-corrected, as in the paper):
           u_i <- η u_i + (1-η) · mean_batch|h_i − f_i| · Σ_k |W_up[k, i]|
       f_i is the running mean activation. Each step, a fraction ρ of eligible
       units (age > maturity, not protected) is accumulated; whole units with
       the lowest utility are reinitialized: fresh incoming weights, zero
       outgoing weights, and the output bias absorbs f_i · W_up[:, i] so the
       network's mean output is unchanged."""

    def __init__(self, adapter, rho=CBP_REPLACEMENT_RATE, maturity=CBP_MATURITY, decay=CBP_DECAY):
        self.a = adapter
        self.rho, self.maturity, self.decay = rho, maturity, decay
        r = adapter.down.out_features
        dev = adapter.down.weight.device
        self.utility = torch.zeros(r, device=dev)
        self.mean_act = torch.zeros(r, device=dev)
        self.age = torch.zeros(r, dtype=torch.long, device=dev)
        self.accum = 0.0
        self.n_replaced = 0

    @torch.no_grad()
    def step(self, optimizer, protected=None):
        h = self.a.last_h.detach()
        η = self.decay
        self.mean_act.mul_(η).add_((1 - η) * h.mean(0))
        contrib = (h - self.mean_act).abs().mean(0) * self.a.up.weight.abs().sum(0)
        self.utility.mul_(η).add_((1 - η) * contrib)
        self.age += 1

        eligible = self.age > self.maturity
        if protected is not None:
            eligible &= ~protected
        n_elig = int(eligible.sum())
        if n_elig == 0:
            return
        self.accum += self.rho * n_elig
        k = int(self.accum)
        if k < 1:
            return
        self.accum -= k
        k = min(k, n_elig)
        u = self.utility.clone()
        u[~eligible] = float("inf")
        idx = torch.topk(u, k, largest=False).indices
        self._reinit(idx, optimizer)
        return idx

    @torch.no_grad()
    def _reinit(self, idx, optimizer):
        down, up = self.a.down, self.a.up
        up.bias.add_(up.weight[:, idx] @ self.mean_act[idx])  # keep mean output unchanged
        bound = 1.0 / np.sqrt(down.in_features)               # nn.Linear default init range
        down.weight[idx] = torch.empty_like(down.weight[idx]).uniform_(-bound, bound)
        down.bias[idx] = torch.empty_like(down.bias[idx]).uniform_(-bound, bound)
        up.weight[:, idx] = 0.0
        for p, col in ((down.weight, False), (down.bias, False), (up.weight, True)):
            st = optimizer.state.get(p, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in st:
                    if col:
                        st[key][:, idx] = 0.0
                    else:
                        st[key][idx] = 0.0
        self.utility[idx] = 0.0
        self.mean_act[idx] = 0.0
        self.age[idx] = 0
        self.n_replaced += len(idx)

    def state_dict(self):
        return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in
                {"utility": self.utility, "mean_act": self.mean_act, "age": self.age,
                 "accum": self.accum, "n_replaced": self.n_replaced}.items()}

    def load_state_dict(self, s):
        self.utility, self.mean_act, self.age = s["utility"].clone(), s["mean_act"].clone(), s["age"].clone()
        self.accum, self.n_replaced = s["accum"], s["n_replaced"]



class AuthorsCBP:
    """Dohare et al.'s own CBPLinear wired to the adapter: in_layer = down,
    out_layer = up, hidden units = GELU(down(LN(x))). Their code measures
    utility and chooses units (get_features_to_reinit, reinit_features,
    verbatim). Our only addition is the integration hook: units the governor
    protects are held below maturity for that selection, so CBP cannot pick
    them. Same interface as ContinualBackprop above."""

    def __init__(self, adapter, rho=CBP_REPLACEMENT_RATE, maturity=CBP_MATURITY):
        CBPLinear, self._log = LOP
        self.a = adapter
        self.u = CBPLinear(in_layer=adapter.down, out_layer=adapter.up, replacement_rate=rho,
                           maturity_threshold=maturity, init="default", decay_rate=0)
        self.u.to(adapter.down.weight.device)
        self.n_replaced = 0

    @torch.no_grad()
    def step(self, optimizer, protected=None):
        self._log(self.u, (self.a.last_h.detach(),), None)   # their feature logging (decay_rate=0)
        if protected is not None and bool(protected.any()):
            saved = self.u.ages.data[protected].clone()
            self.u.ages.data[protected] = 0
            idx = self.u.get_features_to_reinit()             # authors' code (ages += 1 inside)
            self.u.ages.data[protected] = saved + 1
        else:
            idx = self.u.get_features_to_reinit()
        self.u.reinit_features(idx)                           # authors' code
        self.n_replaced += int(idx.shape[0])
        return idx

    def state_dict(self):
        return {"util": self.u.util.detach().clone(), "ages": self.u.ages.detach().clone(),
                "acc": self.u.accumulated_num_features_to_replace.detach().clone(),
                "n_replaced": self.n_replaced}

    def load_state_dict(self, s):
        self.u.util.data.copy_(s["util"])
        self.u.ages.data.copy_(s["ages"])
        self.u.accumulated_num_features_to_replace.data.copy_(s["acc"])
        self.n_replaced = s["n_replaced"]
        self.u.features = None


def load_lop():
    """Clone the authors' repository at a pinned commit and import CBPLinear.
    No silent fallback to the re-implementation."""
    if not os.path.isdir(os.path.join(LOP_DIR, "lop")):
        subprocess.run(["git", "clone", "-q", LOP_REPO_URL, LOP_DIR], check=True)
    subprocess.run(["git", "-C", LOP_DIR, "checkout", "-q", LOP_COMMIT], check=True)
    sys.path.insert(0, os.path.abspath(LOP_DIR))
    from lop.algos.cbp_linear import CBPLinear, log_features
    print(f"   ✅ Continual Backprop: authors' CBPLinear from {LOP_REPO_URL} @ {LOP_COMMIT[:10]}")
    return CBPLinear, log_features


def make_cbp(adapter):
    return AuthorsCBP(adapter) if CBP_IMPL == "authors" else ContinualBackprop(adapter)


# ============================================================================
# 8. TOPOLOGICAL GOVERNOR
# ============================================================================
class TopologicalGovernor:
    """anchor_mode:
         "prime"   original: hard-pin rows 2,3,5,7,11,13 of every adapter tensor
         "random"  control:  hard-pin the same number of random rows
         "utility" stability half of CBP: after each task, score hidden units by
                   the same contribution utility CBP uses, accumulate
                   Ω_i = max over tasks of normalized utility, then
                   (a) shield the top GOV_PROTECT_FRAC units from CBP replacement
                   (b) add λ · mean_i(Ω_i · msd_i) to the loss, where msd_i is the
                       mean-squared change of unit i's incoming + outgoing weights
                       since the last consolidation. Shared params (LayerNorm,
                       output bias) are anchored with weight mean(Ω).
                   Class-incremental: the shared head also forgets, so its rows
                   for classes from earlier tasks are anchored too, with the
                   same λ (mean-squared change per row)."""

    def __init__(self, adapter, anchor_mode, lam=None, protect_frac=None, seed=0, head=None):
        assert anchor_mode in ("prime", "random", "utility")
        self.a, self.mode = adapter, anchor_mode
        self.head = head          # shared head (class-incremental only)
        self.head_anchor = None
        self.old_classes = None
        self.lam = GOV_LAMBDA if lam is None else lam
        self.protect_frac = GOV_PROTECT_FRAC if protect_frac is None else protect_frac
        r = adapter.down.out_features
        dev = adapter.down.weight.device
        self.omega = torch.zeros(r, device=dev)
        self.protected = torch.zeros(r, dtype=torch.bool, device=dev)
        self.anchor = None
        self.rows = {}

        if anchor_mode in ("prime", "random"):
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for name, p in adapter.named_parameters():
                    if anchor_mode == "prime":
                        rows = [q for q in PRIME_ANCHORS if q < p.shape[0]]
                    else:
                        n = sum(q < p.shape[0] for q in PRIME_ANCHORS)
                        rows = torch.randperm(p.shape[0], generator=g)[:n].tolist()
                    if rows:
                        self.rows[name] = (rows, p.data[rows].clone())
            pinned = sum(v[1].numel() for v in self.rows.values())
            total = sum(p.numel() for p in adapter.parameters())
            print(f"      🔒 Governor[{anchor_mode}]: {pinned:,}/{total:,} adapter values hard-pinned "
                  f"({100 * pinned / total:.2f}%)")

    # ---- hard pinning (prime / random)
    def zero_anchor_gradients(self):
        for name, p in self.a.named_parameters():
            if name in self.rows and p.grad is not None:
                p.grad[self.rows[name][0]] = 0.0

    @torch.no_grad()
    def enforce_anchors(self):
        for name, p in self.a.named_parameters():
            if name in self.rows:
                rows, vals = self.rows[name]
                p.data[rows] = vals

    @torch.no_grad()
    def verify_integrity(self):
        for name, p in self.a.named_parameters():
            if name in self.rows:
                rows, vals = self.rows[name]
                if not torch.equal(p.data[rows], vals):
                    return False
        return True

    # ---- utility anchoring
    def penalty(self):
        if self.mode != "utility" or self.anchor is None:
            return None
        a, s = self.a, self.anchor
        d_in = a.down.in_features
        per_unit = ((a.down.weight - s["down.weight"]).pow(2).sum(1)
                    + (a.down.bias - s["down.bias"]).pow(2)
                    + (a.up.weight - s["up.weight"]).pow(2).sum(0)) / (2 * d_in + 1)
        shared = sum((getattr_path(a, k) - s[k]).pow(2).mean() for k in ("norm.weight", "norm.bias", "up.bias"))
        pen = (self.omega * per_unit).mean() + self.omega.mean() * shared
        # With the labels trick, old-class head rows get no push-down from the loss,
        # so anchoring them is redundant and only freezes their scale while new
        # rows grow (re-creating a bias toward new classes). Anchor the adapter only.
        if (self.head is not None and self.head_anchor is not None and self.old_classes.any()
                and not LABELS_TRICK):
            W, b = self.head.weight, self.head.bias
            W0, b0 = self.head_anchor
            m = self.old_classes
            rows = ((W[m] - W0[m]).pow(2).sum(1) + (b[m] - b0[m]).pow(2)) / (W.shape[1] + 1)
            pen = pen + rows.mean()
        return self.lam * pen

    @torch.no_grad()
    def consolidate(self, X, old_classes=None):
        """Call after finishing a task, with that task's training features.
        old_classes: bool mask of classes learned so far (class-incremental)."""
        if self.mode != "utility":
            return
        if self.head is not None:
            self.head_anchor = (self.head.weight.detach().clone(), self.head.bias.detach().clone())
            self.old_classes = old_classes.clone()
        h = torch.cat([self.a.hidden(X[i:i + 2048]) for i in range(0, len(X), 2048)])
        u = (h - h.mean(0)).abs().mean(0) * self.a.up.weight.abs().sum(0)
        if u.sum() <= 0:  # up.weight is all zeros before the adapter learns anything
            u = (h - h.mean(0)).abs().mean(0)
        u = u / u.mean().clamp(min=1e-12)
        self.omega = torch.maximum(self.omega, u)
        k = int(self.protect_frac * len(self.omega))
        self.protected = torch.zeros_like(self.protected)
        if k > 0:
            self.protected[torch.topk(self.omega, k).indices] = True
        self.anchor = {k_: v.detach().clone() for k_, v in self.a.state_dict().items()}

    def protected_mask(self):
        return self.protected if self.mode == "utility" else None

    @torch.no_grad()
    def release_units(self, idx):
        """CBP replaced these units: their old function is gone, so drop their
        importance and re-anchor them at their fresh weights. Without this the
        penalty pulls new random weights back toward the deleted unit."""
        if self.mode != "utility" or self.anchor is None or idx is None or len(idx) == 0:
            return
        self.omega[idx] = 0.0
        self.anchor["down.weight"][idx] = self.a.down.weight[idx]
        self.anchor["down.bias"][idx] = self.a.down.bias[idx]
        self.anchor["up.weight"][:, idx] = self.a.up.weight[:, idx]


class UnitMaskGovernor:
    """gov_mask: utility decides which units each task keeps; the rest are recycled."""
    mode = "mask"

    def __init__(self, model):
        self.model, self.a = model, model.adapter
        r = self.a.down.out_features
        dev = self.a.down.weight.device
        self.owner = torch.full((r,), -1, dtype=torch.long, device=dev)   # task index owning each unit
        self.t = 0
        self.keep = None
        self.lam = 0.0
        self.protected = torch.zeros(r, dtype=torch.bool, device=dev)
        self.frozen = None          # snapshot of frozen values
        self.shared_frozen = False
        self.k_hist = []            # units kept per task (the data-estimated budget)
        model.task_masks = {}

    def penalty(self):
        return None

    def protected_mask(self):
        return self.owner >= 0

    def release_units(self, idx):
        pass

    def _owned(self):
        return self.owner >= 0

    @torch.no_grad()
    def _utility(self, X):
        self.a.unit_mask = None
        h = torch.cat([self.a.hidden(X[i:i + 2048]) for i in range(0, len(X), 2048)])
        u = (h - h.mean(0)).abs().mean(0) * self.a.up.weight.abs().sum(0)
        if u.sum() <= 0:
            u = (h - h.mean(0)).abs().mean(0)
        return u

    def zero_anchor_gradients(self):
        a, own = self.a, self._owned()
        if own.any():
            for g, sel in ((a.down.weight.grad, own), (a.down.bias.grad, own)):
                if g is not None:
                    g[sel] = 0.0
            if a.up.weight.grad is not None:
                a.up.weight.grad[:, own] = 0.0
        if self.shared_frozen:
            for p in (a.norm.weight, a.norm.bias, a.up.bias):
                if p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def enforce_anchors(self):
        """Weight decay and Adam momentum can still move frozen values: restore them."""
        if self.frozen is None:
            return
        a, own = self.a, self._owned()
        a.down.weight[own] = self.frozen["down.weight"][own]
        a.down.bias[own] = self.frozen["down.bias"][own]
        a.up.weight[:, own] = self.frozen["up.weight"][:, own]
        if self.shared_frozen:
            for k in ("norm.weight", "norm.bias", "up.bias"):
                getattr_path(a, k).copy_(self.frozen[k])

    @torch.no_grad()
    def verify_integrity(self):
        if self.frozen is None:
            return True
        a, own = self.a, self._owned()
        ok = (torch.equal(a.down.weight[own], self.frozen["down.weight"][own])
              and torch.equal(a.up.weight[:, own], self.frozen["up.weight"][:, own]))
        if self.shared_frozen:
            ok = ok and all(torch.equal(getattr_path(a, k), self.frozen[k]) for k in ("norm.weight", "norm.bias", "up.bias"))
        return ok

    @torch.no_grad()
    def prune(self, X, task_id, val=None):
        """After training task t: keep the top-utility free units, re-initialize the other
        free units, mask task t to old + kept units.
        Budget: an equal share of the free capacity left (fixed-width variant)."""
        T = len(TASK_ORDER)
        own = self._owned()
        free = ~own
        n_free = int(free.sum())
        u = self._utility(X)
        u[~free] = -float("inf")
        order = torch.argsort(u, descending=True)          # free units first, by utility
        if True:
            k = n_free if self.t == T - 1 else max(1, n_free // (T - self.t))
        self.keep = torch.zeros_like(free)
        self.keep[order[:k]] = True
        self.k_hist.append(int(k))
        rest = free & ~self.keep
        a = self.a
        if rest.any():                                   # CBP principle: recycle low-utility units
            bound = 1.0 / np.sqrt(a.down.in_features)
            a.down.weight[rest] = torch.empty_like(a.down.weight[rest]).uniform_(-bound, bound)
            a.down.bias[rest] = torch.empty_like(a.down.bias[rest]).uniform_(-bound, bound)
            a.up.weight[:, rest] = 0.0                    # fresh units start with no output
        self.model.task_masks[task_id] = (self._owned() | self.keep).float()
        return k

    @torch.no_grad()
    def consolidate(self, X, old_classes=None):
        """After the retrain on kept units: freeze them (and shared params after task 1)."""
        self.owner[self.keep] = self.t
        self.protected = self._owned()
        self.t += 1
        self.shared_frozen = True
        self.frozen = {k: v.detach().clone() for k, v in self.a.state_dict().items()}


class CLNPGovernor(UnitMaskGovernor):
    """CLNP: keep the most ACTIVE free units (mean |activation|), as few as keep val accuracy
    within CLNP_TOL; recycle the rest. Everything else as gov_mask (freeze, masks, retrain)."""
    mode = "mask"

    @torch.no_grad()
    def prune(self, X, task_id, val=None):
        T = len(TASK_ORDER)
        own = self._owned()
        free = ~own
        n_free = int(free.sum())
        self.a.unit_mask = None
        h = torch.cat([self.a.hidden(X[i:i + 2048]) for i in range(0, len(X), 2048)])
        act = h.abs().mean(0)
        act[~free] = -float("inf")
        order = torch.argsort(act, descending=True)
        left = T - self.t - 1
        k_max = max(1, n_free - left)                       # at least one unit for every task to come
        full = evaluate(self.model, *val, task_id)
        k, i = k_max, 0
        while True:
            c = min(int(round(2 ** (i / 2))), k_max)       # 1, 1, 2, 3, 4, 6, 8, 11, 16, ...
            m = own.clone()
            m[order[:c]] = True
            self.model.task_masks[task_id] = m.float()
            if evaluate(self.model, *val, task_id) >= full - CLNP_TOL:
                k = c
                break
            if c >= k_max:
                break
            i += 1
        self.keep = torch.zeros_like(free)
        self.keep[order[:k]] = True
        self.k_hist.append(int(k))
        rest = free & ~self.keep
        a = self.a
        if rest.any():
            bound = 1.0 / np.sqrt(a.down.in_features)
            a.down.weight[rest] = torch.empty_like(a.down.weight[rest]).uniform_(-bound, bound)
            a.down.bias[rest] = torch.empty_like(a.down.bias[rest]).uniform_(-bound, bound)
            a.up.weight[:, rest] = 0.0
        self.model.task_masks[task_id] = (own | self.keep).float()
        return k


class PackNetGovernor:
    """PackNet on the adapter's two weight matrices (per-weight ownership)."""
    mode = "packnet"

    def __init__(self, model):
        self.model, self.a = model, model.adapter
        dev = self.a.down.weight.device
        self.own_d = torch.full(self.a.down.weight.shape, -1, dtype=torch.long, device=dev)
        self.own_u = torch.full(self.a.up.weight.shape, -1, dtype=torch.long, device=dev)
        self.t, self.lam, self.k_hist = 0, 0.0, []
        self.keep_d = self.keep_u = None
        self.frozen, self.shared_frozen = None, False
        self.protected = torch.zeros(self.a.down.out_features, dtype=torch.bool, device=dev)
        model.task_wmasks = {}

    def penalty(self):
        return None

    def protected_mask(self):
        return None

    def release_units(self, idx):
        pass

    def zero_anchor_gradients(self):
        a = self.a
        if a.down.weight.grad is not None:
            a.down.weight.grad[self.own_d >= 0] = 0.0
        if a.up.weight.grad is not None:
            a.up.weight.grad[self.own_u >= 0] = 0.0
        if self.shared_frozen:
            for p in (a.norm.weight, a.norm.bias, a.down.bias, a.up.bias):
                if p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def enforce_anchors(self):
        if self.frozen is None:
            return
        a = self.a
        od, ou = self.own_d >= 0, self.own_u >= 0
        a.down.weight[od] = self.frozen["down.weight"][od]
        a.up.weight[ou] = self.frozen["up.weight"][ou]
        for k in ("norm.weight", "norm.bias", "down.bias", "up.bias"):
            getattr_path(a, k).copy_(self.frozen[k])

    @torch.no_grad()
    def verify_integrity(self):
        if self.frozen is None:
            return True
        a = self.a
        od, ou = self.own_d >= 0, self.own_u >= 0
        return (torch.equal(a.down.weight[od], self.frozen["down.weight"][od])
                and torch.equal(a.up.weight[ou], self.frozen["up.weight"][ou])
                and all(torch.equal(getattr_path(a, k), self.frozen[k])
                        for k in ("norm.weight", "norm.bias", "down.bias", "up.bias")))

    @torch.no_grad()
    def prune(self, X, task_id, val=None):
        """Keep the largest-|w| free weights in each matrix (free // tasks left), zero the rest."""
        T = len(TASK_ORDER)
        kept = []
        for W, own, name in ((self.a.down.weight, self.own_d, "d"), (self.a.up.weight, self.own_u, "u")):
            free = own < 0
            n_free = int(free.sum())
            k = n_free if self.t == T - 1 else max(1, n_free // (T - self.t))
            mag = W.abs().masked_fill(~free, -1.0).flatten()
            keep = torch.zeros_like(free).flatten()
            keep[torch.topk(mag, k).indices] = True
            keep = keep.view_as(free)
            W[free & ~keep] = 0.0                         # PackNet: pruned weights set to 0, freed
            if name == "d":
                self.keep_d = keep
            else:
                self.keep_u = keep
            kept.append(k)
        self.k_hist.append(int(sum(kept)))
        self.model.task_wmasks[task_id] = ((self.own_d >= 0) | self.keep_d).float(), \
                                          ((self.own_u >= 0) | self.keep_u).float()
        return sum(kept)

    @torch.no_grad()
    def consolidate(self, X, old_classes=None):
        self.own_d[self.keep_d] = self.t
        self.own_u[self.keep_u] = self.t
        self.t += 1
        self.shared_frozen = True
        self.frozen = {k: v.detach().clone() for k, v in self.a.state_dict().items()}


class ParamRegularizer:
    """EWC / SI on the adapter's parameters: λ · mean_k( F_k · (θ_k − θ*_k)² ),
    F normalized to mean 1 over all adapter values. The head is not regularized
    (task-incremental: old heads are never trained; class-incremental: the
    labels trick already protects old-class rows), matching gov_utility."""

    def __init__(self, model, mode, lam):
        assert mode in ("ewc", "si")
        self.model, self.mode, self.lam = model, mode, lam
        self.params = dict(model.adapter.named_parameters())
        self.F = {k: torch.zeros_like(p) for k, p in self.params.items()}
        self.anchor = None
        if mode == "si":
            self.w = {k: torch.zeros_like(p) for k, p in self.params.items()}
            self.start = {k: p.detach().clone() for k, p in self.params.items()}
            self.prev = None

    def penalty(self):
        if self.anchor is None:
            return None
        num = sum((self.F[k] * (p - self.anchor[k]).pow(2)).sum() for k, p in self.params.items())
        return self.lam * num / self.n_total

    # ---- SI path integral: called around every optimizer step
    def before_step(self):
        if self.mode == "si":
            self.prev = {k: p.detach().clone() for k, p in self.params.items()}
            self.grad = {k: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
                         for k, p in self.params.items()}

    @torch.no_grad()
    def after_step(self):
        if self.mode == "si":
            for k, p in self.params.items():
                self.w[k] -= self.grad[k] * (p - self.prev[k])

    def consolidate(self, task_id, data):
        if self.mode == "ewc":
            F_new = self._fisher(task_id, data)
        else:
            F_new = {}
            with torch.no_grad():
                for k, p in self.params.items():
                    F_new[k] = (self.w[k] / ((p - self.start[k]).pow(2) + SI_XI)).clamp(min=0)
                    self.w[k].zero_()
                    self.start[k] = p.detach().clone()
        with torch.no_grad():
            tot = sum(v.sum() for v in F_new.values())
            n = sum(v.numel() for v in F_new.values())
            self.n_total = n
            scale = n / tot.clamp(min=1e-12)
            for k in self.F:                         # online: importances add up over tasks
                self.F[k] += F_new[k] * scale
            m = sum(v.sum() for v in self.F.values()) / n
            for k in self.F:                         # keep mean 1, so λ stays on one scale
                self.F[k] /= m.clamp(min=1e-12)
            self.anchor = {k: p.detach().clone() for k, p in self.params.items()}

    def _fisher(self, task_id, data):
        Xtr, ytr = data["train"]
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(ytr), generator=g)[:EWC_FISHER_SAMPLES].to(Xtr.device)
        F = {k: torch.zeros_like(p) for k, p in self.params.items()}
        self.model.eval()
        n_b = 0
        for i in range(0, len(idx), 16):             # small batches approximate per-example squares
            b = idx[i:i + 16]
            logits, y = task_logits_labels(self.model, task_id, Xtr[b], ytr[b])
            loss = F_.cross_entropy(logits, y)
            self.model.zero_grad(set_to_none=True)
            loss.backward()
            for k, p in self.params.items():
                if p.grad is not None:
                    F[k] += p.grad.detach().pow(2)
            n_b += 1
        self.model.zero_grad(set_to_none=True)
        return {k: v / max(n_b, 1) for k, v in F.items()}


def task_logits_labels(model, task_id, X, y):
    """Logits and labels exactly as the task's training loss sees them."""
    logits = model(X, task_id)
    if CLASS_INCREMENTAL and LABELS_TRICK:
        task_cls = torch.as_tensor(TASKS[task_id]["classes"], device=X.device)
        remap = torch.full((100,), -1, dtype=torch.long, device=X.device)
        remap[task_cls] = torch.arange(len(task_cls), device=X.device)
        return logits[:, task_cls], remap[y]
    return logits, y


class ReplayBuffer:
    """Stores REPLAY_PER_TASK random training examples of each finished task."""

    def __init__(self):
        self.X, self.y, self.t = [], [], []

    def add(self, task_id, data, seed):
        Xtr, ytr = data["train"]
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(ytr), generator=g)[:REPLAY_PER_TASK].to(Xtr.device)
        self.X.append(Xtr[idx]); self.y.append(ytr[idx]); self.t += [task_id] * len(idx)

    def __len__(self):
        return len(self.t)

    def loss(self, model, n, gen):
        X, y = torch.cat(self.X), torch.cat(self.y)
        b = torch.randint(len(self.t), (n,), generator=gen).to(X.device)
        if model.ci:   # shared head: replayed examples compete over all classes seen so far
            return F_.cross_entropy(model(X[b], None), y[b])
        tids = np.array(self.t)[b.cpu().numpy()]
        total = 0.0
        for t in np.unique(tids):                    # task-incremental: each example through its own head
            m = torch.as_tensor(tids == t, device=X.device)
            total = total + F_.cross_entropy(model(X[b][m], str(t)), y[b][m]) * m.float().mean()
        return total


def getattr_path(obj, path):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


# ============================================================================
# 9. TRAIN / EVAL / DIAGNOSTICS
# ============================================================================
@torch.no_grad()
def evaluate(model, X, y, task_id, batch=2048):
    model.eval()
    preds = []
    for i in range(0, len(y), batch):
        preds.append(model(X[i:i + batch], task_id).argmax(1).cpu())
    preds = torch.cat(preds).numpy()
    if CLASS_INCREMENTAL:  # predictions range over ALL seen classes; CIFAR test is class-balanced
        return float((preds == y.cpu().numpy()).mean())
    return balanced_accuracy_score(y.cpu().numpy(), preds)


@torch.no_grad()
def diagnostics(model, X):
    """Plasticity-loss diagnostics from Dohare et al.: effective rank of the
    hidden representation, dormant-unit fraction, mean weight magnitude."""
    model.eval()
    a = model.adapter
    h = a.hidden(X)
    s = torch.linalg.svdvals(h)
    p = s / s.sum().clamp(min=1e-12)
    erank = float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))
    act = h.abs().mean(0)
    dormant = float((act < 0.01 * act.mean()).float().mean())
    wmag = float(torch.cat([a.down.weight.abs().flatten(), a.up.weight.abs().flatten()]).mean())
    return {"effective_rank": erank, "dormant_frac": dormant, "weight_magnitude": wmag}


def train_task(model, task_id, data, lr_adapter, lr_head, seed,
               governor=None, cbp=None, y_override=None, reg=None, replay=None, yva_override=None):
    Xtr, ytr = data["train"]
    if y_override is not None:
        ytr = y_override
    Xva, yva = data["val"]
    if yva_override is not None:   # control: early stopping must not see true labels either
        yva = yva_override
    head = model.head_for(task_id)

    # replay (task-incremental) also refreshes the old heads it replays through
    head_params = (list(model.heads.parameters()) if (replay is not None and not model.ci)
                   else list(head.parameters()))
    opt = torch.optim.AdamW(
        [{"params": model.adapter.parameters(), "lr": lr_adapter},
         {"params": head_params, "lr": lr_head}],
        weight_decay=WEIGHT_DECAY,
    )
    n_out = head.out_features
    task_cls = None
    # Replay methods: NO labels trick. With it, the new task's loss never lifts new-class
    # logits above old ones, while replayed examples (full softmax) push new classes down,
    # so the newest task collapses (seen: T09 val 3-10%). Standard experience replay uses
    # one softmax over all seen classes for both current and replayed examples.
    if CLASS_INCREMENTAL and LABELS_TRICK and replay is None:
        # loss over this task's classes only: old-class logits get no push-down
        task_cls = torch.as_tensor(TASKS[task_id]["classes"], device=device)
        remap = torch.full((100,), -1, dtype=torch.long, device=device)
        remap[task_cls] = torch.arange(len(task_cls), device=device)
        ytr = remap[ytr]
        assert (ytr >= 0).all(), "training labels outside the task's classes"
        n_out = len(task_cls)
    counts = torch.bincount(ytr, minlength=n_out).float()
    n_present = int((counts > 0).sum())
    class_w = counts.sum() / (n_present * counts.clamp(min=1))  # weights only matter for present classes

    gen = torch.Generator().manual_seed(seed)
    trainable = list(model.adapter.parameters()) + head_params
    hard = governor is not None and governor.mode in ("prime", "random", "mask", "packnet")
    best_val, best_state, wait, epochs_run = -1.0, None, 0, 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(ytr), generator=gen).to(device)
        for i in range(0, len(ytr), TRAIN_BATCH):
            b = perm[i:i + TRAIN_BATCH]
            logits = model(Xtr[b], task_id)
            if task_cls is not None:
                logits = logits[:, task_cls]
            loss = F.cross_entropy(logits, ytr[b], weight=class_w)
            if governor is not None:
                pen = governor.penalty()
                if pen is not None:
                    loss = loss + pen
            if reg is not None:
                pen = reg.penalty()
                if pen is not None:
                    loss = loss + pen
            if replay is not None and len(replay):
                loss = loss + replay.loss(model, TRAIN_BATCH, gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if reg is not None:
                reg.before_step()
            if hard:
                governor.zero_anchor_gradients()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            if reg is not None:
                reg.after_step()
            if hard:
                governor.enforce_anchors()
            if cbp is not None:
                replaced = cbp.step(opt, protected=governor.protected_mask() if governor else None)
                if governor is not None:
                    governor.release_units(replaced)
        epochs_run = epoch + 1

        val = evaluate(model, Xva, yva, task_id)
        if val > best_val:
            best_val, wait = val, 0
            best_state = (copy.deepcopy(model.adapter.state_dict()), copy.deepcopy(model.heads.state_dict()),
                          cbp.state_dict() if cbp else None)
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.adapter.load_state_dict(best_state[0])
    model.heads.load_state_dict(best_state[1])
    if cbp is not None:
        cbp.load_state_dict(best_state[2])
    return best_val, epochs_run



def joint_ceiling(Xtr, ytr, Xva, yva, Xte, yte, d):
    """Train on all 100 classes at once (no continual learning) on the frozen
    features. This is the best any continual method can reach with them.
    Also selects the LDA shrinkage on VALIDATION."""
    global LDA_SHRINK
    print("\n📏 JOINT CEILING (all 100 classes at once, frozen features, no continual learning)")
    Xtr_d, ytr_d = Xtr.to(device), ytr.to(device)
    Xva_d, yva_d = Xva.to(device), yva.to(device)
    Xte_d, yte_d = Xte.to(device), yte.to(device)
    acc = lambda logits, y: float((logits.argmax(1) == y).float().mean())
    # LDA, shrinkage chosen on validation
    best = (-1.0, None, None)
    for a in LDA_SHRINK_GRID:
        lda = LDAHead(d, shrink=a)
        lda.update(Xtr_d, ytr_d)
        va = acc(lda.logits(Xva_d), yva_d)
        print(f"   LDA shrink={a:<5g} val={va * 100:6.2f}%")
        if va > best[0]:
            best = (va, a, lda)
    LDA_SHRINK = best[1]
    lda_test = acc(best[2].logits(Xte_d), yte_d)
    # linear probe, early stopping on validation
    set_seed(SEED)
    head = nn.Linear(d, 100).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY)
    best_va, best_state, wait = -1.0, None, 0
    for ep in range(50):
        perm = torch.randperm(len(ytr_d), device=device)
        for k in range(0, len(perm), 256):
            b = perm[k:k + 256]
            loss = F.cross_entropy(head(Xtr_d[b]), ytr_d[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            va = acc(head(Xva_d), yva_d)
        if va > best_va:
            best_va, best_state, wait = va, copy.deepcopy(head.state_dict()), 0
        else:
            wait += 1
            if wait >= 5:
                break
    head.load_state_dict(best_state)
    with torch.no_grad():
        lin_test = acc(head(Xte_d), yte_d)
    ceiling = max(lin_test, lda_test) * 100
    print(f"   → test: linear probe {lin_test * 100:.2f}% | LDA {lda_test * 100:.2f}% (shrink {LDA_SHRINK:g})")
    if ceiling < CERT_MIN_ACC:
        print(f"   ⚠️ Ceiling {ceiling:.2f}% < {CERT_MIN_ACC:g}%: NO continual method can pass the ACC bar "
              f"with these features. Better features are needed, not a better method.")
    else:
        print(f"   ✅ Ceiling {ceiling:.2f}% ≥ {CERT_MIN_ACC:g}%: the ACC bar is reachable in principle.")
    del Xtr_d, Xva_d, Xte_d
    free_memory()
    return ceiling


@torch.no_grad()
def weight_align(model, task_id):
    """Weight Aligning (Zhao et al., CVPR 2020) for the shared class-incremental head.
    After a task, the new classes' head rows have larger norms than the old classes'
    (recency bias), so new classes win most predictions. Rescale the new rows so their
    mean norm equals the old rows' mean norm, and shift their biases to the old mean."""
    head = model.heads["shared"]
    new = torch.zeros_like(model.seen)
    new[torch.as_tensor(TASKS[task_id]["classes"], device=new.device)] = True
    old = model.seen & ~new
    if not old.any():
        return
    W, b = head.weight, head.bias
    gamma = W[old].norm(dim=1).mean() / W[new].norm(dim=1).mean().clamp(min=1e-12)
    W[new] *= gamma
    b[new] += b[old].mean() - b[new].mean()


@torch.no_grad()
def high_utility_units(adapter, X):
    """Top GOV_PROTECT_FRAC units by the governor's utility (same formula as
    TopologicalGovernor.consolidate), measured on this task's data. Computed for
    every method, so the attribution is comparable across methods."""
    h = torch.cat([adapter.hidden(X[i:i + 2048]) for i in range(0, len(X), 2048)])
    u = (h - h.mean(0)).abs().mean(0) * adapter.up.weight.abs().sum(0)
    if u.sum() <= 0:
        u = (h - h.mean(0)).abs().mean(0)
    m = torch.zeros(len(u), dtype=torch.bool, device=u.device)
    m[torch.topk(u, int(GOV_PROTECT_FRAC * len(u))).indices] = True
    return m


ATTRIB_GROUPS = ("all", "hi_units", "lo_units", "shared")


@torch.no_grad()
def forget_attribution(model, data, R, snaps, hi_masks):
    """For each old task j: revert one group of adapter parameters to its value
    right after task j, keep everything else final, and re-test task j.
    rec_<g> = accuracy recovered (points); drift_<g> = ||Δθ_g|| / ||θ_g at j||."""
    a = model.adapter
    final = {k: v.clone() for k, v in a.state_dict().items()}
    T = len(TASK_ORDER)
    rec = {g: [] for g in ATTRIB_GROUPS}
    drift = {g: [] for g in ATTRIB_GROUPS if g != "all"}
    for j in range(T - 1):
        tj, sj, hi = TASK_ORDER[j], snaps[j], hi_masks[j]
        groups = {"all": None, "hi_units": hi, "lo_units": ~hi, "shared": "shared"}
        for g, sel in groups.items():
            sd = {k: v.clone() for k, v in final.items()}
            if sel is None:
                sd = {k: v.clone() for k, v in sj.items()}
            elif isinstance(sel, str):
                for k in ("norm.weight", "norm.bias", "up.bias"):
                    sd[k] = sj[k].clone()
            else:
                sd["down.weight"][sel] = sj["down.weight"][sel]
                sd["down.bias"][sel] = sj["down.bias"][sel]
                sd["up.weight"][:, sel] = sj["up.weight"][:, sel]
            a.load_state_dict(sd)
            rec[g].append(evaluate(model, *data[tj]["test"], tj) - R[-1, j])
        for g, sel in (("hi_units", hi), ("lo_units", ~hi)):
            num = ((final["down.weight"][sel] - sj["down.weight"][sel]).pow(2).sum()
                   + (final["down.bias"][sel] - sj["down.bias"][sel]).pow(2).sum()
                   + (final["up.weight"][:, sel] - sj["up.weight"][:, sel]).pow(2).sum())
            den = (sj["down.weight"][sel].pow(2).sum() + sj["down.bias"][sel].pow(2).sum()
                   + sj["up.weight"][:, sel].pow(2).sum()).clamp(min=1e-12)
            drift[g].append(float((num / den).sqrt()))
        ks = ("norm.weight", "norm.bias", "up.bias")
        num = sum((final[k] - sj[k]).pow(2).sum() for k in ks)
        den = sum(sj[k].pow(2).sum() for k in ks).clamp(min=1e-12)
        drift["shared"].append(float((num / den).sqrt()))
    a.load_state_dict(final)
    out = {f"rec_{g}": float(np.mean(v) * 100) for g, v in rec.items()}
    out.update({f"drift_{g}": float(np.mean(v)) for g, v in drift.items()})
    return out


def grow_budget(model, gov, t, dt, lr_a, lr_h, seed):
    """Estimator v2: smallest k fresh units (on top of old ones) whose val accuracy is
    within noise of 2k and 4k. Returns (val acc, epochs, trials) and leaves the chosen model."""
    a, head = model.adapter, model.head_for(t)
    own = gov._owned()
    free_idx = torch.nonzero(~own).flatten()
    left = len(TASK_ORDER) - gov.t - 1
    k_max = max(1, len(free_idx) - AUTO_K_MIN * left)     # leave a minimum for every future task
    init = (copy.deepcopy(a.state_dict()), copy.deepcopy(head.state_dict()))
    n_val = len(dt["val"][1])
    cands, trials, ep_total, k, j, chosen = [], [], 0, AUTO_K_MIN, 0, None

    def ok(j, upto):                       # acc(k_j) within noise of every larger size tried
        best = max(c[1] for c in cands[j + 1:upto]) if upto > j + 1 else cands[j][1]
        tol = max(AUTO_TOL_MIN, AUTO_Z * np.sqrt(max(best * (1 - best), 1e-4) / n_val))
        return cands[j][1] >= best - tol

    while chosen is None:
        k = min(k, k_max)
        a.load_state_dict(init[0])
        head.load_state_dict(init[1])
        m = own.clone()
        m[free_idx[:k]] = True
        model.task_masks[t] = m.float()
        v, ep = train_task(model, t, dt, lr_a, lr_h, seed, governor=gov)
        ep_total += ep
        trials.append((int(k), round(float(v) * 100, 2)))
        cands.append((k, v, copy.deepcopy(a.state_dict()), copy.deepcopy(head.state_dict())))
        while j + AUTO_LOOKAHEAD < len(cands):          # k_j checked against the next AUTO_LOOKAHEAD sizes
            if ok(j, j + AUTO_LOOKAHEAD + 1):
                chosen = cands[j]
                break
            j += 1
        if chosen is None and k >= k_max:               # pool limit: smallest size within noise of the rest
            chosen = next(cands[i] for i in range(j, len(cands)) if ok(i, len(cands)))
        k *= 2
    k, v = chosen[0], chosen[1]
    a.load_state_dict(chosen[2])
    head.load_state_dict(chosen[3])
    with torch.no_grad():
        gov.keep = torch.zeros_like(own)
        gov.keep[free_idx[:k]] = True
        gov.k_hist.append(int(k))
        rest = ~own & ~gov.keep
        if rest.any():                                   # CBP principle: recycle unused units
            bound = 1.0 / np.sqrt(a.down.in_features)
            a.down.weight[rest] = torch.empty_like(a.down.weight[rest]).uniform_(-bound, bound)
            a.down.bias[rest] = torch.empty_like(a.down.bias[rest]).uniform_(-bound, bound)
            a.up.weight[:, rest] = 0.0
    model.task_masks[t] = (own | gov.keep).float()
    return v, ep_total, trials


def run_sequence(run_id, lr_adapter, lr_head, method, data, d, X_probe, lam=None, dim=None):
    set_seed(SEED + run_id)  # same seed for every method -> paired comparison
    model = ContinualClassifier(d, dim or ADAPTER_DIM, TASK_ORDER).to(device)

    governor = cbp = reg = replay = None
    if method == "frozen":
        lr_adapter = 0.0  # AdamW with lr=0 leaves the adapter untouched
        adapter_init = copy.deepcopy(model.adapter.state_dict())
    elif method == "gov_prime":
        governor = TopologicalGovernor(model.adapter, "prime")
    elif method == "gov_random":
        governor = TopologicalGovernor(model.adapter, "random", seed=SEED + run_id)
    elif method == "gov_utility":
        governor = TopologicalGovernor(model.adapter, "utility", lam=lam,
                                       head=model.heads["shared"] if model.ci else None)
    elif method == "cbp":
        cbp = make_cbp(model.adapter)
    elif method == "cbp_gov":
        cbp = make_cbp(model.adapter)
        governor = TopologicalGovernor(model.adapter, "utility", lam=lam,
                                       head=model.heads["shared"] if model.ci else None)
    elif method in ("ewc", "si"):
        reg = ParamRegularizer(model, method, GOV_LAMBDA if lam is None else lam)
    elif method == "gov_mask":
        governor = UnitMaskGovernor(model)
    elif method == "clnp":
        governor = CLNPGovernor(model)
    elif method == "packnet":
        governor = PackNetGovernor(model)
    elif method == "replay":
        replay = ReplayBuffer()
    elif method == "ewc_replay":          # data-storing class: standard baseline
        reg = ParamRegularizer(model, "ewc", GOV_LAMBDA if lam is None else lam)
        replay = ReplayBuffer()
    elif method == "cbp_gov_replay":      # data-storing class: governor + CBP on top of replay
        cbp = make_cbp(model.adapter)
        governor = TopologicalGovernor(model.adapter, "utility", lam=lam,
                                       head=model.heads["shared"] if model.ci else None)
        replay = ReplayBuffer()
    elif method != "bp":
        raise ValueError(method)

    T = len(TASK_ORDER)
    R = np.full((T, T), np.nan)  # R[i, j] = test acc on task j after training task i
    Rv = np.full((T, T), np.nan)  # same on validation: lets λ be chosen for low forgetting
    snaps, hi_masks = [], []      # adapter state and high-utility units right after each task
    budget_trials = []            # estimator v2: (k, val acc) tried per task

    use_lda = model.ci and HEAD == "lda"
    if use_lda:
        model.lda = LDAHead(d)
    model.use_lda = False
    for i, t in enumerate(TASK_ORDER):
        model.use_lda = False                    # training and its early stopping use the linear head
        if model.ci:
            model.set_seen(TASKS[t]["classes"])  # new classes join the shared head
        if use_lda and method == "frozen":
            best_val, ep = float("nan"), 0       # nothing to train: the adapter is fixed, LDA is closed-form
        else:
            if method == "gov_mask" and AUTO_BUDGET:   # estimator v2: grow and verify the budget
                best_val, ep, trials = grow_budget(model, governor, t, data[t], lr_adapter, lr_head,
                                                   SEED + run_id * 1000 + i)
                budget_trials.append(trials)
            else:
                best_val, ep = train_task(model, t, data[t], lr_adapter, lr_head, SEED + run_id * 1000 + i,
                                          governor=governor, cbp=cbp, reg=reg, replay=replay)
            if method in ("packnet", "clnp") or (method == "gov_mask" and not AUTO_BUDGET):   # prune, then retrain
                n_keep = governor.prune(data[t]["train"][0], t, val=data[t]["val"])
                best_val, ep2 = train_task(model, t, data[t], lr_adapter, lr_head, SEED + run_id * 1000 + i + 500,
                                           governor=governor)
                ep += ep2
            if WEIGHT_ALIGN and model.ci and replay is not None and i > 0:
                weight_align(model, t)
        if use_lda:                              # add this task's class statistics, through the current adapter
            model.eval()
            with torch.no_grad():
                Xt, yt = data[t]["train"]
                model.lda.update(torch.cat([model.adapter(Xt[k:k + 4096]) for k in range(0, len(yt), 4096)]), yt)
            model.use_lda = True
        if reg is not None:
            reg.consolidate(t, data[t])
        if replay is not None:
            replay.add(t, data[t], SEED + run_id * 1000 + i)
        if governor is not None:
            if governor.mode != "utility":       # compare with the state frozen BEFORE this task
                assert governor.verify_integrity(), f"frozen weights changed during task {t}"
            governor.consolidate(data[t]["train"][0], model.seen if model.ci else None)
        for j in range(i + 1):
            tj = TASK_ORDER[j]
            R[i, j] = evaluate(model, *data[tj]["test"], tj)
            Rv[i, j] = evaluate(model, *data[tj]["val"], tj)
        if FORGET_ATTRIBUTION and run_id != 999:
            snaps.append({k: v.detach().clone() for k, v in model.adapter.state_dict().items()})
            hi_masks.append(high_utility_units(model.adapter, data[t]["train"][0]))
        if (i + 1) % PRINT_EVERY == 0 or i == T - 1:
            extra = f" | replaced={cbp.n_replaced}" if cbp else ""
            vtxt = "  (LDA, no training)" if np.isnan(best_val) else f"{best_val * 100:6.2f}% ({ep:2d} ep)"
            print(f"      Task {t}: val={vtxt} | test={R[i, i] * 100:6.2f}% | "
                  f"avg test so far={np.nanmean(R[i, :i + 1]) * 100:6.2f}%{extra}")

    if method == "frozen":
        for k, v in model.adapter.state_dict().items():
            assert torch.equal(v, adapter_init[k]), "frozen adapter changed"

    final = R[-1]
    learned = np.diag(R)
    fgt = np.array([np.nanmax(R[j:T - 1, j]) - final[j] for j in range(T - 1)])  # Chaudhry et al. 2018
    bwt = final[:-1] - learned[:-1]                                               # Lopez-Paz & Ranzato 2017
    q = max(1, T // 5)
    val_final = np.array([evaluate(model, *data[t]["val"], t) for t in TASK_ORDER])
    fgt_val = np.array([np.nanmax(Rv[j:T - 1, j]) - Rv[-1, j] for j in range(T - 1)])
    attrib = forget_attribution(model, data, R, snaps, hi_masks) if snaps else {}
    model.use_lda = False

    result = {
        "run_id": run_id, "method": method, "lr_adapter": lr_adapter, "lr_head": lr_head,
        "avg_test_acc": float(final.mean() * 100),
        "plasticity": float(learned.mean() * 100),
        "plasticity_first": float(learned[:q].mean() * 100),
        "plasticity_last": float(learned[-q:].mean() * 100),
        "avg_forgetting": float(fgt.mean() * 100),
        "max_forgetting": float(fgt.max() * 100),
        "bwt": float(bwt.mean() * 100),
        "avg_val_acc": float(val_final.mean() * 100),  # model selection uses val, not test
        "val_forgetting": float(fgt_val.mean() * 100),
        **attrib,
        "gov_lambda": (float(governor.lam) if governor is not None and governor.mode == "utility"
                       else float(reg.lam) if reg is not None else None),
        "units_replaced": int(cbp.n_replaced) if cbp else 0,
        "units_protected": int(governor.protected.sum()) if governor is not None and governor.mode in ("utility", "mask") else 0,
        "units_per_task": list(governor.k_hist) if method in ("gov_mask", "clnp", "packnet") else None,
        "budget_trials": budget_trials if budget_trials else None,
        "adapter_dim": int(model.adapter.down.out_features),
        **diagnostics(model, X_probe),
        "learned_test_acc": learned.tolist(),
        "final_test_acc": final.tolist(),
    }
    if TASK_MODE == "13":
        result["acc_matrix_test"] = R.tolist()
    return result, model



STL_LOADER_SRC = r"""
# load_gov_mask_stl.py -- TOPO-2026 gov_mask on STL-10 (13 binary tasks, task-incremental)
# The task ID selects the units that task owns; units of later tasks are switched off,
# so every task runs through exactly the network it was trained with (zero forgetting).
import json, os
import torch, torch.nn.functional as F
from safetensors.torch import load_file

LOADER_VERSION = "3: the image always reaches the feature model (newer processors: no silent text-only features)"

class GovMaskSTL:
    def __init__(self, cfg, w, device="cpu"):
        self.cfg, self.dev = cfg, device
        self.w = {k: v.to(device).float() for k, v in w.items()}
        self.tasks = cfg["tasks"]

    @classmethod
    def from_dir(cls, path, device="cpu"):
        cfg = json.load(open(os.path.join(path, "gov_mask_stl_config.json")))
        return cls(cfg, load_file(os.path.join(path, "gov_mask_stl.safetensors")), device)

    @torch.no_grad()
    def logits_from_features(self, feats, task):
        # feats: [N, d] RAW pooled VLM features (see extract_features); task: "A".."M"
        w = self.w
        x = (feats.to(self.dev).float() - w["feat_mean"]) / w["feat_std"]
        h = F.gelu(F.linear(F.layer_norm(x, (x.shape[1],), w["norm.weight"], w["norm.bias"], 1e-5),
                            w["down.weight"], w["down.bias"]))
        h = h * w["task_masks"][self.cfg["task_order"].index(task)]
        z = x + F.linear(h, w["up.weight"], w["up.bias"])
        return F.linear(z, w[f"head.{task}.weight"], w[f"head.{task}.bias"])

    def predict_features(self, feats, task):
        # returns 0/1 per input: 0 = first group of classes, 1 = second (see self.tasks[task])
        return self.logits_from_features(feats, task).argmax(1).cpu()

    @torch.no_grad()
    def extract_features(self, images, token=None, batch=16):
        # PIL images -> raw features, with the same frozen VLM, prompt, layer and pooling as
        # training. Needs access to cfg['feature_model'] (gated) and a GPU.
        c = self.cfg
        if not hasattr(self, "_vlm"):
            # Load exactly as in training: Unsloth 4-bit if available, else transformers 4-bit.
            # The repo is stored pre-quantized (bitsandbytes 4-bit): keep it on ONE GPU, never
            # device_map="auto" (that can leave 4-bit layers without their quantization state).
            try:
                from unsloth import FastVisionModel
                self._vlm, self._proc = FastVisionModel.from_pretrained(c["feature_model"], load_in_4bit=True, token=token)
                FastVisionModel.for_inference(self._vlm)
                how = "Unsloth 4-bit"
            except Exception:
                from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
                self._vlm = AutoModelForImageTextToText.from_pretrained(
                    c["feature_model"], dtype=torch.bfloat16, device_map={"": 0}, token=token,
                    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))
                self._proc = AutoProcessor.from_pretrained(c["feature_model"], token=token)
                how = "transformers 4-bit"
            self._vlm.eval()
            print(f"   feature model loaded ({how}): {c['feature_model']}")
        out = []
        for i in range(0, len(images), batch):
            inp = self._image_inputs([im.convert("RGB") for im in images[i:i + batch]], token)
            try:
                o = self._vlm(**inp, output_hidden_states=True, logits_to_keep=1)   # as in training
            except TypeError:
                o = self._vlm(**inp, output_hidden_states=True)
            h = o.hidden_states[c["hidden_state_index"]].float()
            m = inp["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1.0)).cpu())
        return torch.cat(out)

    def _image_inputs(self, ims, token=None):
        # Processor inputs WITH the image tensor. Training called processor(text=[prompt], images=[[im]]) and got
        # pixel_values; newer Unsloth/transformers versions can return no image tensor for that call, and the
        # model then sees the prompt alone: every image gets the same features. The processor from loading is
        # tried first in three ways, then a freshly loaded AutoProcessor; the first inputs that carry the image
        # are used (and that way is kept). If none does, it stops and says what each way returned.
        c, notes = self.cfg, []
        if getattr(self, "_way", None) is not None:
            return self._to_device(self._way(ims))
        for proc in self._processors(token, notes):
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": c["prompt"]}]}]
            try:
                prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            except Exception as e:  # noqa: BLE001
                notes.append(f"{type(proc).__name__}.apply_chat_template: {type(e).__name__}"); continue
            kw = dict(return_tensors="pt", padding=True, add_special_tokens=False)
            ways = {
                "images=[[im]] (training)": lambda x, p=proc, q=prompt: p(text=[q] * len(x), images=[[im] for im in x], **kw),
                "images=[im]": lambda x, p=proc, q=prompt: p(text=[q] * len(x), images=list(x), **kw),
                "chat template with images": lambda x, p=proc: p.apply_chat_template(
                    [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": c["prompt"]}]}]
                     for im in x], add_generation_prompt=True, tokenize=True, return_dict=True,
                    return_tensors="pt", padding=True)}
            for name, way in ways.items():
                try:
                    inp = dict(way(ims))
                except Exception as e:  # noqa: BLE001
                    notes.append(f"{type(proc).__name__} {name}: {type(e).__name__}: {str(e)[:80]}"); continue
                if any("pixel" in k for k in inp):
                    self._way = lambda x, w=way: dict(w(x))
                    return self._to_device(inp)
                notes.append(f"{type(proc).__name__} {name}: no image tensor (keys {sorted(inp)})")
        raise RuntimeError("no way of building the inputs carried the image, so the feature model would see the "
                           "text only:\n   " + "\n   ".join(notes))

    def _processors(self, token, notes):
        # 1) the processor returned at loading (Unsloth may return only the tokenizer); 2) AutoProcessor; 3) the
        # model's processor class built from its image processor and tokenizer WITHOUT the video processor: in
        # some environments the video part cannot be imported (VideoProcessorMixin), which makes 2) fail and
        # makes Unsloth fall back to the tokenizer. Images never use the video part.
        yield self._proc
        repo = self.cfg["feature_model"]
        try:
            from transformers import AutoProcessor
            yield AutoProcessor.from_pretrained(repo, token=token)
        except Exception as e:  # noqa: BLE001
            notes.append(f"AutoProcessor.from_pretrained: {type(e).__name__}: {str(e)[:80]}")
        try:
            yield self._processor_without_video(repo, token)
        except Exception as e:  # noqa: BLE001
            notes.append(f"processor without video: {type(e).__name__}: {str(e)[:120]}")
        try:
            import torch as _t, torchvision as _tv
            from transformers.utils import is_torchvision_available
            notes.append(f"environment: torch {_t.__version__}, torchvision {_tv.__version__}, "
                         f"transformers sees torchvision: {is_torchvision_available()}")
        except Exception as e:  # noqa: BLE001
            notes.append(f"environment: torchvision import fails ({type(e).__name__}: {str(e)[:80]})")

    @staticmethod
    def _processor_without_video(repo, token):
        import importlib, json as _json
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor, AutoTokenizer
        from transformers.processing_utils import ProcessorMixin
        pcfg = {}
        for f in ("processor_config.json", "preprocessor_config.json"):
            try:
                pcfg.update(_json.load(open(hf_hub_download(repo, f, token=token))))
            except Exception:  # noqa: BLE001
                pass
        name = pcfg.get("processor_class", "Gemma4Processor")
        mod = importlib.import_module("transformers")
        cls = getattr(mod, name)
        try:
            ip = AutoImageProcessor.from_pretrained(repo, token=token, use_fast=False)
        except Exception:  # noqa: BLE001
            ip = AutoImageProcessor.from_pretrained(repo, token=token)
        tok = AutoTokenizer.from_pretrained(repo, token=token)
        extra = {k: pcfg[k] for k in ("image_seq_length", "audio_seq_length", "audio_ms_per_token") if k in pcfg}
        orig = ProcessorMixin.check_argument_for_proper_class

        def check(self_, argument_name, argument):          # skip the (unused) video / audio parts
            if argument is None:
                return None
            return orig(self_, argument_name, argument)
        ProcessorMixin.check_argument_for_proper_class = check
        try:
            return cls(feature_extractor=None, image_processor=ip, tokenizer=tok, video_processor=None,
                       chat_template=getattr(tok, "chat_template", None), **extra)
        finally:
            ProcessorMixin.check_argument_for_proper_class = orig

    def _to_device(self, inp):
        return {k: (v.to(self._vlm.device, torch.bfloat16) if torch.is_tensor(v) and "pixel" in k
                    else v.to(self._vlm.device) if torch.is_tensor(v) else v) for k, v in inp.items()}

    def predict_images(self, images, task, token=None):
        return self.predict_features(self.extract_features(images, token=token), task)
"""


def _upload_stl(out, seed):
    """Upload the package folder and set the repo's visibility to HF_PRIVATE."""
    if not HF_REPO_ID_STL:
        print("   HF_REPO_ID_STL is None: saved to Drive only")
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=HF_TOKEN or None)
        api.create_repo(HF_REPO_ID_STL, private=HF_PRIVATE, exist_ok=True)
        api.upload_folder(folder_path=out, repo_id=HF_REPO_ID_STL,
                          commit_message=f"gov_mask STL-10, 13 tasks, seed {seed}, zero forgetting")
        api.update_repo_settings(HF_REPO_ID_STL, private=HF_PRIVATE)   # also fixes an older private upload
        print(f"   🤗 uploaded to https://huggingface.co/{HF_REPO_ID_STL} ({'private' if HF_PRIVATE else 'public'})")
    except Exception as e:
        print(f"   ⚠️ upload failed ({type(e).__name__}: {str(e)[:200]})\n"
              f"      the package is saved in {out}; check HF_TOKEN has WRITE permission, then upload that folder")


def export_stl_gov_mask(data, d, X_probe, mu, sd, results):
    """Retrain the best-VALIDATION gov_mask@auto seed, verify, package, reload-check, upload."""
    global AUTO_BUDGET, ADAPTER_DIM
    print("\n" + "=" * 80 + "\n📦 EXPORT: STL-10 gov_mask (auto width)\n" + "=" * 80)
    if not os.path.exists(STL_AUTO_RESULTS):
        print(f"   ⚠️ {STL_AUTO_RESULTS} not found: nothing exported")
        return
    src = json.load(open(STL_AUTO_RESULTS))
    mine = [r for r in src["results"] if r["method"] == "gov_mask" and r["run_id"] < N_RUNS]
    if len(mine) < N_RUNS or any(r["avg_forgetting"] != 0.0 for r in mine):
        print(f"   ⚠️ gov_mask@auto: {len(mine)}/{N_RUNS} seeds or non-zero forgetting: not exported")
        return
    best = max(mine, key=lambda r: r["avg_val_acc"])
    rid, dim = best["run_id"], int(best.get("adapter_dim") or src.get("adapter_dim"))
    print(f"   best VALIDATION seed: {SEED + rid} (val ACC {best['avg_val_acc']:.2f}%) | width {dim}")
    out = os.path.join(SAVE_DIR, f"export_gov_mask_auto_seed{SEED + rid}")
    if os.path.exists(os.path.join(out, "gov_mask_stl.safetensors")):
        print(f"   already exported to {out}: not retrained (delete it to redo); refreshing the loader, uploading")
        open(os.path.join(out, "load_gov_mask_stl.py"), "w").write(STL_LOADER_SRC.lstrip())   # latest loader
        _upload_stl(out, SEED + rid)
        return
    saved = (AUTO_BUDGET, ADAPTER_DIM)
    AUTO_BUDGET, ADAPTER_DIM = True, dim            # the v2 run's settings: grow and verify, width dim
    try:
        r, model = run_sequence(rid, best["lr_adapter"], best["lr_head"], "gov_mask", data, d, X_probe, dim=dim)
    finally:
        AUTO_BUDGET, ADAPTER_DIM = saved
    diff = np.abs(np.array(r["final_test_acc"]) - np.array(best["final_test_acc"])) * 100
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"   retrained on {gpu}: ACC {r['avg_test_acc']:.2f}% FGT {r['avg_forgetting']:.2f}% | logged: ACC "
          f"{best['avg_test_acc']:.2f}% | max per-task test difference {diff.max():.3f} pts"
          + ("  ✅ exact" if diff.max() == 0 else
             "  (GPU floating-point nondeterminism; this model's own test results go in the card)" if diff.max() <= EXPORT_TOL_PTS else ""))
    if r["avg_forgetting"] != 0.0:
        print("   ❌ retrained model shows forgetting: not exported")
        return
    if diff.max() > EXPORT_TOL_PTS:
        print(f"   ❌ differs from the logged run by more than {EXPORT_TOL_PTS} pts: not exported")
        return
    from safetensors.torch import save_file, load_file
    os.makedirs(out, exist_ok=True)
    a = model.adapter
    w = {f"{k}": v.detach().float().cpu().contiguous() for k, v in a.state_dict().items()}
    w["task_masks"] = torch.stack([model.task_masks[t].float().cpu() for t in TASK_ORDER]).contiguous()
    for t in TASK_ORDER:
        w[f"head.{t}.weight"] = model.heads[t].weight.detach().float().cpu().contiguous()
        w[f"head.{t}.bias"] = model.heads[t].bias.detach().float().cpu().contiguous()
    w["feat_mean"] = mu.flatten().float().cpu().contiguous()
    w["feat_std"] = sd.flatten().float().cpu().contiguous()
    save_file(w, os.path.join(out, "gov_mask_stl.safetensors"))
    cfg = {"method": "gov_mask (TOPO governor + CBP utility), auto width (grow and verify)",
           "dataset": "STL-10", "scenario": "task-incremental, 13 binary tasks, task ID given",
           "task_order": TASK_ORDER,
           "tasks": {t: {"name": TASKS[t]["name"],
                         "label0": [STL_CLASSES[c] for c in TASKS[t]["class0"]],
                         "label1": [STL_CLASSES[c] for c in TASKS[t]["class1"]]} for t in TASK_ORDER},
           "feature_model": MODEL_NAME, "hidden_state_index": HIDDEN_STATE_INDEX, "prompt": PROMPT,
           "pooling": "attention-masked mean over tokens", "feature_dim": int(d), "adapter_dim": dim,
           "units_per_task": dict(zip(TASK_ORDER, r["units_per_task"])), "seed": SEED + rid,
           "lr_adapter": best["lr_adapter"], "lr_head": best["lr_head"],
           "test_acc_per_task": dict(zip(TASK_ORDER, [round(x * 100, 2) for x in r["final_test_acc"]])),
           "test_acc": round(r["avg_test_acc"], 2), "test_forgetting": r["avg_forgetting"],
           "max_diff_vs_logged_pts": round(float(diff.max()), 3), "trained_on": gpu,
           "logged_run_test_acc": round(best["avg_test_acc"], 2)}
    json.dump(cfg, open(os.path.join(out, "gov_mask_stl_config.json"), "w"), indent=1)
    open(os.path.join(out, "load_gov_mask_stl.py"), "w").write(STL_LOADER_SRC.lstrip())

    # reload check: the saved package, from RAW features, must give the same test accuracy
    import importlib.util
    spec = importlib.util.spec_from_file_location("load_gov_mask_stl", os.path.join(out, "load_gov_mask_stl.py"))
    lm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lm)
    gm = lm.GovMaskSTL.from_dir(out, device=str(device))
    import shutil
    shutil.rmtree(os.path.join(out, "__pycache__"), ignore_errors=True)   # not part of the package
    rel = []
    for j, t in enumerate(TASK_ORDER):
        X, y = data[t]["test"]
        raw = X * sd.to(X.device) + mu.to(X.device)
        p = torch.cat([gm.predict_features(raw[i:i + 2048], t) for i in range(0, len(y), 2048)]).numpy()
        rel.append(abs(balanced_accuracy_score(y.cpu().numpy(), p) - r["final_test_acc"][j]) * 100)
    print(f"   reload check: max per-task test difference {max(rel):.4f} pts"
          + ("  ✅ exact" if max(rel) == 0 else ""))
    if max(rel) > 0.05:
        print("   ❌ reloaded package does not reproduce the model: not uploaded")
        return

    # model card
    by = {}
    for x in results:
        by.setdefault(x["method"], []).append(x)
    by.setdefault("gov_mask@auto", mine)        # this model's method, 5 seeds, if not already loaded
    order = ["gov_mask@auto"] + [m for m in by if m != "gov_mask@auto"]
    rows = []
    for m in order:
        rr = by[m]
        acc = np.array([x["avg_test_acc"] for x in rr]); f = np.array([x["avg_forgetting"] for x in rr])
        pl = np.array([x["plasticity"] for x in rr])
        rows.append(f"| {m} | {len(rr)} | {acc.mean():.2f} ± {acc.std(ddof=1) if len(rr) > 1 else 0:.2f} | "
                    f"{pl.mean():.2f} | {f.mean():.2f} |")
    tasks_md = "\n".join(f"| {t} | {cfg['tasks'][t]['name']} | {', '.join(cfg['tasks'][t]['label0'])} | "
                         f"{', '.join(cfg['tasks'][t]['label1'])} | {cfg['test_acc_per_task'][t]:.2f} |"
                         for t in TASK_ORDER)
    repo = HF_REPO_ID_STL or "<repo>"
    card = f"""---
license: apache-2.0
tags: [continual-learning, catastrophic-forgetting, stl10, topo-2026]
---
# TOPO-2026 gov_mask: STL-10, 13 tasks, zero forgetting

A small adapter on frozen image features from `{MODEL_NAME}` (hidden state {HIDDEN_STATE_INDEX},
masked mean pooling, prompt "{PROMPT}"), trained on 13 binary STL-10 tasks in sequence. Each task
owns the adapter units it was trained with (chosen by CBP contribution utility; how many, estimated
on validation by grow-and-verify), and those units are frozen afterwards. The task ID selects them,
so every task runs through exactly the network it was trained with: forgetting is zero by
construction, and measured at 0.00 on test in all 5 seeds.

**Scope:** task-incremental (the task ID must be given). Width {dim} units in total.

## This model (seed {SEED + rid}, chosen by validation ACC)
Test ACC {r['avg_test_acc']:.2f}% | FGT {r['avg_forgetting']:.2f}% (these are THIS model's own test results)

Retrained on {gpu} with the logged run's code, seed, learning rates and width. The logged seed
(5-seed table below) scored ACC {best['avg_test_acc']:.2f}%; the largest per-task difference is
{diff.max():.3f} pts{" (identical)" if diff.max() == 0 else ", from floating-point nondeterminism on the GPU (run-to-run, or a different GPU or library version)"}.

| Task | Name | Label 0 | Label 1 | Test bal. acc. % |
|---|---|---|---|---|
{tasks_md}

## 5-seed comparison (test, balanced accuracy %, seeds 123-127)
| Method | Seeds | ACC | PLAST | FGT |
|---|---|---|---|---|
{chr(10).join(rows)}

## Use
```python
from huggingface_hub import snapshot_download
import sys; path = snapshot_download("{repo}"); sys.path.insert(0, path)
from load_gov_mask_stl import GovMaskSTL
gm = GovMaskSTL.from_dir(path)
# from images (needs access to the feature model and a GPU):
# labels = gm.predict_images([pil_image], task="I")     # Cat (0) vs Dog (1)
# from precomputed raw features [N, {d}]:
# labels = gm.predict_features(feats, task="I")
```
"""
    open(os.path.join(out, "README.md"), "w").write(card)
    print(f"   💾 package: {out}")
    _upload_stl(out, SEED + rid)


# ============================================================================
# 10. MAIN
# ============================================================================
def main():
    global LOP
    set_seed(SEED)
    if CBP_IMPL == "authors" and any(m in METHODS for m in ("cbp", "cbp_gov", "cbp_gov_replay")):
        LOP = load_lop()
    if CLASS_INCREMENTAL:
        print(f"   Class-incremental | labels trick: {'ON (loss over current task classes)' if LABELS_TRICK else 'OFF'}")

    print("\n📚 FEATURES")
    Xtr_all, ytr_all, Xte, yte = get_features()

    tr_idx, va_idx = stratified_split(ytr_all, VAL_FRACTION, SEED)
    Xtr, ytr = Xtr_all[tr_idx], ytr_all[tr_idx]
    Xva, yva = Xtr_all[va_idx], ytr_all[va_idx]

    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp(min=1e-6)
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    d = Xtr.shape[1]
    print(f"   Feature dim: {d} | train={len(ytr)} val={len(yva)} test={len(yte)}")

    if CLASS_INCREMENTAL and RUN_CEILING:
        joint_ceiling(Xtr, ytr, Xva, yva, Xte, yte, d)
    if CLASS_INCREMENTAL:
        print(f"   Prediction head: {HEAD}" + (f" (shrink {LDA_SHRINK:g})" if HEAD == "lda" else ""))

    print("\n📚 TASK DATA")
    data = build_task_data(Xtr, ytr, Xva, yva, Xte, yte)
    g = torch.Generator().manual_seed(SEED)
    X_probe = Xtr[torch.randperm(len(Xtr), generator=g)[:2000]].to(device)
    if EXPORT_ONLY:
        rp = os.path.join(SAVE_DIR, "results.json")
        saved = json.load(open(rp))["results"] if os.path.exists(rp) else []
        print(f"\n   EXPORT_ONLY: no training; {len(saved)} saved runs used for the model card")
        export_stl_gov_mask(data, d, X_probe, mu, sd, saved)
        return

    global ADAPTER_DIM
    dim_est = None
    if AUTO_BUDGET:
        est_path = os.path.join(SAVE_DIR, "adapter_dim_estimate.json")
        if os.path.exists(est_path):
            dim_est = json.load(open(est_path))
            print(f"\n📐 ADAPTER_DIM estimate loaded from Drive: {dim_est['adapter_dim']}")
        else:
            print(f"\n📐 Estimating ADAPTER_DIM on VALIDATION (seed offset 999, gov_mask, pool {ADAPTER_POOL}, "
                  f"grow-and-verify, tol max({AUTO_TOL_MIN * 100:g} pts, {AUTO_Z:g}·SE))")
            r, mdl = run_sequence(999, LR_ADAPTER_SELECT[0], LR_HEAD_TRAINED, "gov_mask", data, d, X_probe,
                                  dim=ADAPTER_POOL)
            del mdl
            free_memory()
            ks = r["units_per_task"]
            used = int(sum(ks))
            D = int(np.ceil(used * (1 + AUTO_SLACK) / AUTO_ROUND) * AUTO_ROUND)
            dim_est = {"adapter_dim": D, "units_used": used, "units_per_task": dict(zip(TASK_ORDER, ks)),
                       "pool": ADAPTER_POOL, "tol_min": AUTO_TOL_MIN, "z": AUTO_Z, "k_min": AUTO_K_MIN, "slack": AUTO_SLACK,
                       "estimator": "v2 grow-and-verify", "lookahead": AUTO_LOOKAHEAD,
                       "trials_per_task": dict(zip(TASK_ORDER, r["budget_trials"])),
                       "val_acc_pool": r["avg_val_acc"], "val_fgt_pool": r["val_forgetting"]}
            with open(est_path, "w") as f:
                json.dump(dim_est, f, indent=2)
        ks = list(dim_est["units_per_task"].values())
        print("   units per task: " + " ".join(f"{t}={k}" for t, k in dim_est["units_per_task"].items()))
        for t, tr in dim_est.get("trials_per_task", {}).items():
            print(f"     {t}: " + "  ".join(f"k={k}→{v:.2f}%" for k, v in tr))
        print(f"   used {dim_est['units_used']} of pool {dim_est['pool']} → ADAPTER_DIM = {dim_est['adapter_dim']} "
              f"(+{AUTO_SLACK * 100:g}% slack, rounded to {AUTO_ROUND})")
        if dim_est["units_used"] >= 0.9 * dim_est["pool"]:
            print("   ⚠️ estimate used ≥90% of the pool: raise ADAPTER_POOL, the estimate may be capped")
        ADAPTER_DIM = dim_est["adapter_dim"]
        print(f"   💾 {est_path}")

    first = TASK_ORDER[0]
    if RUN_SHUFFLED_LABEL_CONTROL:
        chance = 1.0 / n_outputs(TASKS[first])
        # One shuffle is not a valid test on strongly structured features: a classifier fit to
        # random labels still tends to split along the dominant feature direction, so a single
        # run lands far from chance in EITHER direction. Average over N_CONTROL shuffles instead.
        N_CONTROL = 10
        print(f"\n🧪 CONTROL: task {first}, train AND val labels shuffled, {N_CONTROL} shuffles "
              f"(expect mean ≈{chance * 100:.0f}%)")
        accs = []
        for k in range(N_CONTROL):
            set_seed(SEED + 5000 + k)
            ctrl = ContinualClassifier(d, ADAPTER_DIM, TASK_ORDER).to(device)
            if ctrl.ci:
                ctrl.set_seen(TASKS[first]["classes"])
            y_shuf = data[first]["train"][1][torch.randperm(len(data[first]["train"][1])).to(device)]
            yva_true = data[first]["val"][1]
            yva_shuf = yva_true[torch.randperm(len(yva_true)).to(device)]
            train_task(ctrl, first, data[first], *LR_GRID[0], SEED + 5000 + k,
                       y_override=y_shuf, yva_override=yva_shuf)
            accs.append(evaluate(ctrl, *data[first]["test"], first))
            del ctrl
            free_memory()
        accs = np.array(accs)
        m, se = accs.mean(), accs.std(ddof=1) / np.sqrt(N_CONTROL)
        ok = abs(m - chance) < max(2.5 * se, 0.03)
        print(f"   Per shuffle: {' '.join(f'{a * 100:.1f}' for a in accs)}")
        print(f"   Mean {m * 100:.2f}% ± {se * 100:.2f} (SE)"
              + ("   ✅ consistent with chance" if ok else "   ⚠️ mean off chance — investigate leakage"))

    # ---- Hyper-parameter selection on VALIDATION (seed offset 999); test is never consulted
    chosen_lam, chosen_lr, sel_table = {}, {}, {}
    gov_methods = [m for m in METHODS if m in LAMBDA_METHODS]
    if SELECT_HPARAMS:
        print("\n🎚️ Selecting learning rate (and λ) per method on VALIDATION (seed offset 999)")
        global PRINT_EVERY
        saved_pe, PRINT_EVERY = PRINT_EVERY, 10 ** 9
        for m in METHODS:
            if m in BASE_METHOD:
                continue            # chosen together with its base method, from the same runs
            if m == "frozen":
                cands = ([(0.0, LR_HEAD_TRAINED, None)] if (CLASS_INCREMENTAL and HEAD == "lda")
                         else [(0.0, h, None) for h in LR_HEAD_SELECT])
            elif m in gov_methods:
                grid = REG_LAMBDA_SELECT if m in ("ewc", "si") else LAMBDA_SELECT
                cands = [(a, LR_HEAD_TRAINED, l) for a in LR_ADAPTER_SELECT for l in grid]
            else:
                cands = [(a, LR_HEAD_TRAINED, None) for a in LR_ADAPTER_SELECT]
            if len(cands) == 1 and m not in gov_methods:
                a, h, _ = cands[0]
                chosen_lr[m] = (a, h)
                print(f"   → {m}: lr_adapter={a:g} lr_head={h:g} (only candidate, no selection run)")
                continue
            scores, vfgt = {}, {}
            for a, h, l in cands:
                r, mdl = run_sequence(999, a, h, m, data, d, X_probe, lam=l)
                del mdl
                scores[(a, h, l)] = r["avg_val_acc"]
                vfgt[(a, h, l)] = r["val_forgetting"]
                print(f"   {m:12} lr_adapter={a:<7g} lr_head={h:<7g}"
                      + (f" λ={l:<6g}" if l is not None else " " * 9)
                      + f" val ACC={r['avg_val_acc']:6.2f}% | val FGT={r['val_forgetting']:5.2f}%")
            sel_table[m] = {f"{k[0]:g}|{k[2]}": (scores[k], vfgt[k]) for k in scores}
            a, h, l = max(scores, key=scores.get)
            if m + "_fgt" in METHODS:
                same_lr = [k for k in scores if k[0] == a]
                ok = [k for k in same_lr if vfgt[k] <= FGT_TARGET]
                kf = max(ok, key=scores.get) if ok else min(same_lr, key=vfgt.get)
                chosen_lr[m + "_fgt"], chosen_lam[m + "_fgt"] = (kf[0], kf[1]), kf[2]
                print(f"   → {m}_fgt: same LR {kf[0]:g}, λ={kf[2]:g} | val ACC={scores[kf]:.2f}% "
                      f"val FGT={vfgt[kf]:.2f}%" + ("" if ok else f"  ⚠️ nothing reached FGT ≤ {FGT_TARGET:g}%; lowest FGT taken")
                      + ("  ⚠️ λ at grid edge" if kf[2] in (grid[0], grid[-1]) else ""))
            chosen_lr[m] = (a, h)
            if l is not None:
                chosen_lam[m] = l
            edge = ""
            if m != "frozen" and a in (LR_ADAPTER_SELECT[0], LR_ADAPTER_SELECT[-1]):
                edge += " ⚠️ LR at grid edge"
            if l is not None and l in (grid[0], grid[-1]):
                edge += " ⚠️ λ at grid edge"
            print(f"   → {m}: lr_adapter={a:g} lr_head={h:g}" + (f" λ={l:g}" if l is not None else "") + edge)
            free_memory()
        PRINT_EVERY = saved_pe
    elif SELECT_LAMBDA and gov_methods:
        print("\n🎚️ Selecting governor λ on validation (seed offset 999, LR of run 1)")
        saved_pe, PRINT_EVERY = PRINT_EVERY, 10 ** 9
        for m in gov_methods:
            scores = {}
            for lam in GOV_LAMBDA_GRID:
                r, mdl = run_sequence(999, *LR_GRID[0], m, data, d, X_probe, lam=lam)
                scores[lam] = r["avg_val_acc"]
                del mdl
                print(f"   {m:12} λ={lam:<7g} val ACC={scores[lam]:.2f}%")
            chosen_lam[m] = max(scores, key=scores.get)
            print(f"   → {m}: λ = {chosen_lam[m]:g}")
        PRINT_EVERY = saved_pe
        free_memory()

    print("\n" + "=" * 80)
    print(f"🚀 {N_RUNS} RUNS × {len(TASK_ORDER)} TASKS × {len(METHODS)} METHODS")
    print("=" * 80)

    os.makedirs(SAVE_DIR, exist_ok=True)
    results = []
    best = {m: -1.0 for m in METHODS}

    for run_id in range(N_RUNS):
        for method in METHODS:
            lr_a, lr_h = chosen_lr[method] if SELECT_HPARAMS else LR_GRID[run_id % len(LR_GRID)]
            print(f"\n  RUN {run_id + 1}/{N_RUNS} | seed {SEED + run_id} | lr_adapter={lr_a:.0e} lr_head={lr_h:.0e} | {method}")
            res, model = run_sequence(run_id, lr_a, lr_h, BASE_METHOD.get(method, method), data, d, X_probe,
                                      lam=chosen_lam.get(method))
            res["method"] = method
            results.append(res)
            print(f"    → ACC={res['avg_test_acc']:.2f}% | PLAST={res['plasticity']:.2f}% "
                  f"(first {res['plasticity_first']:.2f} → last {res['plasticity_last']:.2f}) | "
                  f"FGT={res['avg_forgetting']:.2f}% | BWT={res['bwt']:+.2f}% | "
                  f"erank={res['effective_rank']:.1f}")
            if res.get("units_per_task"):
                cap = (res["adapter_dim"] * 2 * 2560 if method == "packnet" else res["adapter_dim"])
                print(f"      {'weights' if method == 'packnet' else 'units'} per task: {res['units_per_task']} | "
                      f"used {sum(res['units_per_task'])}/{cap}")
            if "rec_all" in res:
                print(f"      forgetting recovered by reverting → all {res['rec_all']:+.2f} | "
                      f"high-util units {res['rec_hi_units']:+.2f} | other units {res['rec_lo_units']:+.2f} | "
                      f"shared {res['rec_shared']:+.2f}   (drift hi {res['drift_hi_units']:.3f} "
                      f"lo {res['drift_lo_units']:.3f} shared {res['drift_shared']:.3f})")

            if False:   # no checkpoints in this study
                torch.save({
                    "adapter": model.adapter.state_dict(), "heads": model.heads.state_dict(),
                    "feature_mean": mu, "feature_std": sd, "feature_dim": d, "adapter_dim": ADAPTER_DIM,
                    "hidden_state_index": HIDDEN_STATE_INDEX, "prompt": PROMPT, "model_name": MODEL_NAME,
                    "task_order": TASK_ORDER, "task_definitions": TASKS, "method": method,
                    "cbp": {"rho": CBP_REPLACEMENT_RATE, "maturity": CBP_MATURITY, "decay": CBP_DECAY},
                    "governor": {"lambda": chosen_lam.get(method, GOV_LAMBDA), "protect_frac": GOV_PROTECT_FRAC,
                                 "prime_anchors": PRIME_ANCHORS, "safety_constant": SAFETY_CONSTANT},
                    "result": res,
                }, os.path.join(SAVE_DIR, f"best_{method}.pt"))
                best[method] = res["avg_val_acc"]

            del model
            free_memory()

    # ---- Reference runs (read, not rerun; same seeds -> paired by run_id)
    for path, ms_, suffix in REFERENCES:
        if not os.path.exists(path):
            print(f"\n   ⚠️ reference results not found: {path}")
            continue
        ref = json.load(open(path))
        for m in ms_:
            rr = sorted([dict(r) for r in ref["results"] if r["method"] == m], key=lambda r: r["run_id"])
            rr = [r for r in rr if r["run_id"] < N_RUNS]
            if len(rr) != N_RUNS:
                print(f"   ⚠️ reference {m}{suffix}: {len(rr)} runs, skipped")
                continue
            name = f"{m}{suffix}"
            for r in rr:
                r["method"] = name
            results.extend(rr)
            METHODS.append(name)
            chosen_lr[name] = tuple(ref["chosen_lr"][m])
            if m in ref.get("chosen_lambda", {}):
                chosen_lam[name] = ref["chosen_lambda"][m]
        print(f"   Reference (not rerun): {path}")

    # ---- Summary
    by = {m: sorted([r for r in results if r["method"] == m], key=lambda r: r["run_id"]) for m in METHODS}

    def ms(m, k):
        if m == "frozen" and not CLASS_INCREMENTAL and k != "avg_test_acc":
            return f"{'—':>11}"      # task-incremental frozen: only ACC is meaningful
        v = np.array([r[k] for r in by[m]], dtype=float)
        return f"{v.mean():6.2f}±{v.std(ddof=1) if len(v) > 1 else 0:4.2f}"

    print("\n" + "=" * 80)
    print(f"📊 SUMMARY (test set, {'accuracy' if CLASS_INCREMENTAL else 'balanced accuracy'} %, mean ± sd over runs)")
    print("   ACC final avg | PLAST acc right after learning (first→last 20% of tasks)")
    print("   FGT best-earlier − final | BWT final − just-learned | erank / dormant: paper's diagnostics")
    print("=" * 80)
    print(f"   {'method':16} {'ACC':>11} {'PLAST':>11} {'PLAST 1st':>11} {'PLAST last':>11} "
          f"{'FGT':>11} {'BWT':>11} {'erank':>11} {'dormant':>11} {'replaced':>9}")
    for m in METHODS:
        rep = np.mean([r["units_replaced"] for r in by[m]])
        print(f"   {m:16} {ms(m, 'avg_test_acc')} {ms(m, 'plasticity')} {ms(m, 'plasticity_first')} "
              f"{ms(m, 'plasticity_last')} {ms(m, 'avg_forgetting')} {ms(m, 'bwt')} "
              f"{ms(m, 'effective_rank')} {ms(m, 'dormant_frac')} {rep:9.0f}")

    # ---- (1) where the forgetting lives
    print("\n" + "=" * 80)
    print("🔍 (1) WHERE DOES THE FORGETTING LIVE?  test accuracy (points) recovered on old tasks")
    print("   by reverting ONE group to its value right after that task (rest stays final).")
    print("   'all' = full revert = total forgetting by drift. Groups need not add up (nonlinear).")
    print("=" * 80)
    print(f"   {'method':16} {'FGT':>11} {'all':>11} {'high-util':>11} {'other units':>11} {'shared':>11}"
          f" | drift {'hi':>6} {'lo':>6} {'shared':>6}")
    for m in METHODS:
        if "rec_all" not in by[m][0]:
            continue
        dm = lambda k: np.mean([r[k] for r in by[m]])
        print(f"   {m:16} {ms(m, 'avg_forgetting')} {ms(m, 'rec_all')} {ms(m, 'rec_hi_units')} "
              f"{ms(m, 'rec_lo_units')} {ms(m, 'rec_shared')} | {dm('drift_hi_units'):12.3f} "
              f"{dm('drift_lo_units'):6.3f} {dm('drift_shared'):6.3f}")
    print("   Reading: high-util dominant → anchors too weak (raise λ, see (2));"
          "\n            other-units dominant → utility misses what old tasks use;"
          "\n            shared dominant → LayerNorm / bias need their own anchor.")

    # ---- (2) λ chosen for ACC vs λ chosen for low forgetting
    print("\n" + "=" * 80)
    print(f"🎯 (2) λ FOR ACC vs λ FOR LOW FORGETTING (val FGT ≤ {FGT_TARGET:g}%), same LR")
    print("=" * 80)
    for m in LAMBDA_METHODS:
        if m in by and m + "_fgt" in by:
            print(f"   {m:12} λ={chosen_lam[m]:<7g} ACC {ms(m, 'avg_test_acc')} FGT {ms(m, 'avg_forgetting')}"
                  f"   →  {m}_fgt λ={chosen_lam[m + '_fgt']:<7g} ACC {ms(m + '_fgt', 'avg_test_acc')} "
                  f"FGT {ms(m + '_fgt', 'avg_forgetting')}")

    comparisons = [
        ("gov_mask@auto", "packnet", "gov_mask (auto width, 128) vs PackNet (512)"),
        ("gov_mask@auto", "clnp", "gov_mask (auto width, 128) vs CLNP (512)"),
        ("gov_mask@512", "packnet", "gov_mask (512) vs PackNet (512)"),
        ("gov_mask@512", "clnp", "gov_mask (512) vs CLNP (512)"),
        ("clnp", "packnet", "CLNP vs PackNet"),
        ("packnet", "gov_utility@512", "PackNet vs soft utility governor"),
        ("clnp", "gov_utility@512", "CLNP vs soft utility governor"),
        ("gov_mask", "bp@512", "gov_mask (auto width) vs plain backprop @512"),
        ("gov_mask", "gov_utility@512", "gov_mask (auto width) vs soft utility governor @512"),
        ("gov_mask", "ewc@512", "gov_mask (auto width) vs EWC @512"),
        ("gov_mask", "si@512", "gov_mask (auto width) vs SI @512"),
        ("gov_mask", "gov_mask@512", "gov_mask auto width vs gov_mask equal share @512"),
        ("gov_mask", "bp", "gov_mask vs plain backprop"),
        ("gov_mask", "gov_utility", "gov_mask vs soft utility governor"),
        ("gov_mask", "ewc", "gov_mask vs EWC"),
        ("gov_mask", "si", "gov_mask vs SI"),
        ("cbp_gov", "cbp", "NO-STORE: governor on top of CBP  (the integration claim)"),
        ("cbp_gov", "bp", "NO-STORE: CBP + governor vs plain backprop"),
        ("cbp_gov", "gov_utility", "NO-STORE: CBP + governor vs governor alone"),
        ("cbp_gov", "ewc", "NO-STORE: CBP + governor vs EWC"),
        ("cbp_gov", "si", "NO-STORE: CBP + governor vs SI"),
        ("gov_utility", "bp", "NO-STORE: utility governor vs plain backprop"),
        ("gov_utility", "ewc", "NO-STORE: utility governor vs EWC (Fisher importance)"),
        ("gov_utility", "si", "NO-STORE: utility governor vs SI (path-integral importance)"),
        ("gov_prime", "bp", "NO-STORE: prime governor vs plain backprop"),
        ("gov_prime", "gov_random", "NO-STORE: prime rows vs random rows  (do primes matter?)"),
        ("gov_mask", "replay", "gov_mask (auto width, no stored data) vs replay (stores data)"),
        ("gov_mask@512", "replay", "gov_mask (512, no stored data) vs replay (stores data)"),
        ("packnet", "replay", "PackNet vs replay"),
        ("clnp", "replay", "CLNP vs replay"),
        ("cbp_gov_replay", "replay", "DATA-STORE: CBP + governor + replay vs replay"),
        ("cbp_gov_replay", "ewc_replay", "DATA-STORE: CBP + governor + replay vs EWC + replay"),
        ("ewc_replay", "replay", "DATA-STORE: EWC + replay vs replay"),
    ]
    print("\n   Paired differences per run (A − B). Wanted: ACC > 0, PLAST ≈ or > 0, FGT < 0, BWT > 0")
    for a_, b_, label in comparisons:
        if a_ not in by or b_ not in by:
            continue
        print(f"\n   {label}: {a_} − {b_}")
        for key, name in [("avg_test_acc", "ACC"), ("plasticity", "PLAST"),
                          ("avg_forgetting", "FGT"), ("bwt", "BWT")]:
            dd = np.array([x[key] - y[key] for x, y in zip(by[a_], by[b_])])
            print(f"     {name:5}: {' '.join(f'{v:+6.2f}' for v in dd)} | mean {dd.mean():+.2f} "
                  f"| {int((dd > 0).sum())}/{len(dd)} runs > 0"
                  + (f" | p = {ttest_1samp(dd, 0).pvalue:.1e}" if len(dd) > 1 and dd.std() > 0 else ""))

    # ---- Certification: FGT < CERT_MAX_FGT and ACC > CERT_MIN_ACC
    print("\n" + "=" * 80)
    print(f"🏅 CERTIFICATION  (FGT < {CERT_MAX_FGT:g}%  and  ACC > {CERT_MIN_ACC:g}%)")
    print("=" * 80)
    print(f"   {'method':16} {'ACC':>7} {'FGT':>7}  {'mean':>6}  {'runs passing':>12}")
    for m in METHODS:
        acc = np.array([r["avg_test_acc"] for r in by[m]])
        fgt = np.array([r["avg_forgetting"] for r in by[m]])
        ok_mean = acc.mean() > CERT_MIN_ACC and fgt.mean() < CERT_MAX_FGT
        n_ok = int(((acc > CERT_MIN_ACC) & (fgt < CERT_MAX_FGT)).sum())
        tag = ("   (reference, not certifiable"
               + ("; ACC only, FGT 0 by construction)" if not CLASS_INCREMENTAL else ")")) if m == "frozen" else ""
        if m == "frozen" and not CLASS_INCREMENTAL:
            print(f"   {m:16} {acc.mean():7.2f} {'—':>7}  {'—':>6}  {'—':>9}{tag}")
            continue
        print(f"   {m:16} {acc.mean():7.2f} {fgt.mean():7.2f}  {'PASS' if ok_mean else 'fail':>6}  "
              f"{n_ok:>5}/{len(acc)}{tag}")
    if "frozen" in by:
        f_acc = np.mean([r["avg_test_acc"] for r in by["frozen"]])
        f_fgt = np.mean([r["avg_forgetting"] for r in by["frozen"]])
        if f_acc > CERT_MIN_ACC and f_fgt < CERT_MAX_FGT:
            print("\n   ⚠️ `frozen` PASSES: this dataset/scenario does not need shared learning,")
            print("      so certification here cannot distinguish continual-learning methods.")
        else:
            print("\n   ✅ `frozen` FAILS: this dataset/scenario qualifies. A trained method that")
            print("      passes is doing something freezing cannot.")
    if SELECT_HPARAMS:
        print("\n   Runs differ only in seed; each method used its own validation-selected LR"
              + (" and λ" if chosen_lam else "") + ":")
        for m in METHODS:
            print(f"     {m:12} lr_adapter={chosen_lr[m][0]:g} lr_head={chosen_lr[m][1]:g}"
                  + (f" λ={chosen_lam[m]:g}" if m in chosen_lam else ""))
    else:
        print("\n   ⚠️ Runs differ in LR as well as seed, so they are not pure replicates.")
        print("      For a significance claim, repeat each LR over several seeds.")

    with open(os.path.join(SAVE_DIR, "results.json"), "w") as f:
        json.dump({"results": results, "chosen_lr": {k: list(v) for k, v in chosen_lr.items()},
                   "chosen_lambda": chosen_lam, "selection_val_acc_fgt": sel_table,
                   "fgt_target": FGT_TARGET, "adapter_dim": ADAPTER_DIM,
                   "adapter_dim_setting": ADAPTER_DIM_SETTING, "adapter_dim_estimate": dim_est}, f, indent=2)
    print(f"   💾 Results:     {SAVE_DIR}/results.json")
    print("=" * 80)
    if EXPORT_STL_GOV_MASK:
        export_stl_gov_mask(data, d, X_probe, mu, sd, [r for r in results if r["method"] in METHODS])


if __name__ == "__main__":
    main()
