# ============================================================================
# TOPO-2026: TASK-FREE 2-TASK AG NEWS BENCHMARK | bp, ewc, si, replay, hope_cms, gov_mask_tf5
#   NO task ID at test time, ONE label space: Task A World vs Sports (classes 0,1), then
#   Task B Business vs Sci/Tech (classes 2,3); every test text is classified among all 4 classes.
#
#   Methods (same model, same data, same seeds):
#     bp        plain fine-tuning (embeddings + last 4 blocks + norm + one shared 4-way head)
#     ewc       Elastic Weight Consolidation (online, diagonal Fisher)          λ on validation
#     si        Synaptic Intelligence                                            λ on validation
#     replay    100 stored texts per finished task, mixed into each batch (keeps past data)
#     hope_cms  HOPE-like Continuum Memory System (after Behrouz et al. 2025, Nested Learning): the
#               trained blocks' MLPs are memory levels updated every C^l steps (gradients accumulated),
#               the deepest slowest; C on validation. NOT the full HOPE architecture (no official code).
#     gov_mask_tf5  frozen Qwen; each task owns MLP units of the last 4 blocks chosen by CBP contribution
#               utility (Dohare et al. 2024); budget = the size with the best validation accuracy (at most
#               an equal share of free units); a 2-way head per task; owned units frozen (forgetting with
#               task ID = 0). NO task ID at test: each task keeps only summary statistics of its own
#               training texts (class means / k-means prototypes + shrunk Ledoit-Wolf covariance, in its
#               own, frozen and middle-layer features; no texts); the routing rule is chosen on
#               validation from 17 candidates; the most familiar task answers.
#   All choices on VALIDATION (seed offset 999), never on test. 5 seeds (123-127), paired t-tests.
#   TOPO-2026 certification per seed: last-task (B) accuracy >= 85% AND FGT <= 10%.
#   Metrics (test): ACC = mean final acc | PLAST = acc right after learning | FGT = max earlier - final
#                   ACC with task ID = final acc if the task ID were given (reference).
#   REUSE = True: validation choices and finished runs are read from the benchmark's earlier results
#   (results_fresh.json / results.json); only missing runs train. Resumable (Drive). HF token: Colab Secrets.
#   Model Qwen/Qwen2.5-0.5B (fp32 weights, bf16 autocast).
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
N_TRAIN_POOL, N_TEST, VAL_FRACTION = 1500, 1000, 0.2
MAX_LEN, BATCH, EVAL_BATCH = 128, 16, 64
MAX_EPOCHS, PATIENCE = 5, 2
LR_LM, LR_HEAD, LR_MASK = 2e-5, 1e-3, 1e-4
N_TRAIN_LAYERS = 4
LAMBDA_GRID = [1e2, 1e3, 1e4, 1e5, 1e6]       # EWC, SI
CMS_PERIODS = [2, 4, 8]                       # HOPE-like: C
EWC_FISHER_SAMPLES, SI_XI, REPLAY_PER_TASK = 256, 0.1, 100
UTIL_SAMPLE = 256
AUTO_K0, AUTO_K_STEP, AUTO_TOL_MIN, AUTO_Z, AUTO_K_RESERVE = 16, 4, 0.002, 1.0, 16   # budgets 16, 64, 256, ...
K_PROTO = 4
TF5_RULES = ["maha_cal", "rmaha_cal", "ml_maha_cal", "maha_cal+msp", "rmaha_cal+msp", "ml_maha_cal+msp",
             "fmaha", "fmaha_cal", "fmaha_cal+maha_cal", "mmaha", "mmaha_cal", "mmaha_cal+fmaha_cal",
             "mmaha_cal+maha_cal", "fproto", "fproto_cal", "fproto_cal+fmaha_cal", "vote"]
TF3_RULES = TF5_RULES                         # (name used inside the routing code)
CERT_ACC, CERT_FGT = 85.0, 10.0               # TOPO-2026: last task >= 85 %, FGT <= 10 %
REUSE = True
TASKS = [("A", "World vs Sports", [0, 1]), ("B", "Business vs Sci/Tech", [2, 3])]
N_CLASSES = 4

try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")
SAVE_DIR, CACHE_DIR = "./topo_agnews2_taskfree", "./agnews2_cache"
try:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE_DIR = "/content/drive/MyDrive/TOPO2026/topo_agnews2_taskfree"
    CACHE_DIR = "/content/drive/MyDrive/TOPO2026/agnews2_cache"
except Exception:
    pass
if SMOKE:
    N_RUNS, N_TRAIN_POOL, N_TEST, MAX_EPOCHS = 2, 200, 100, 2
    LAMBDA_GRID, CMS_PERIODS = [1e2, 1e5], [2, 4]
    AUTO_K0, AUTO_K_RESERVE = 4, 4
    SAVE_DIR, CACHE_DIR = "./smoke_tf5bench", "./smoke_tf5bench_cache"
RES_PATH = os.path.join(SAVE_DIR, "results_tf5_bench.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
print("=" * 80)
print(f"🔬 TASK-FREE AG NEWS (no task ID) | {', '.join(METHODS)}")
print(f"   device {device} | AMP {AMP} | model {MODEL_NAME if not SMOKE else 'SMOKE tiny'} | results {RES_PATH}")
print("=" * 80)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_tasks(tok):
    if SMOKE:
        rng = np.random.RandomState(SEED)
        cues = rng.choice(np.arange(20, 400), size=N_CLASSES, replace=False)

        def gen(classes, n):
            ids, ys = [], []
            for _ in range(n):
                y = int(rng.choice(classes))
                seq = rng.randint(14, 500, size=rng.randint(8, 30)).tolist() + [int(cues[y])] * 3
                rng.shuffle(seq); ids.append(seq); ys.append(y)
            return ids, ys
        return {t: {"name": n, "pool": gen(c, N_TRAIN_POOL), "test": gen(c, N_TEST)} for t, n, c in TASKS}
    path = os.path.join(CACHE_DIR, f"agnews2_taskfree_p{N_TRAIN_POOL}_t{N_TEST}.json")
    if os.path.exists(path):
        raw = json.load(open(path))
    else:
        from datasets import load_dataset
        ds = load_dataset("fancyzhx/ag_news", token=HF_TOKEN)
        raw = {}
        for tid, name, classes in TASKS:
            raw[tid] = {"name": name}
            for key, split, n in (("pool", ds["train"], N_TRAIN_POOL), ("test", ds["test"], N_TEST)):
                idx = [i for i, y in enumerate(split["label"]) if y in classes]
                idx = [idx[i] for i in np.random.RandomState(SEED).permutation(len(idx))[:n]]
                sub = split.select(idx)
                raw[tid][key] = ([str(x) for x in sub["text"]], [int(y) for y in sub["label"]])   # GLOBAL labels 0..3
        os.makedirs(CACHE_DIR, exist_ok=True)
        json.dump(raw, open(path, "w"))
    out = {}
    for t, d in raw.items():
        out[t] = {"name": d["name"]}
        for key in ("pool", "test"):
            texts, ys = d[key]
            out[t][key] = (tok(texts, truncation=True, max_length=MAX_LEN, add_special_tokens=False)["input_ids"], ys)
    return out


def split_tasks(tasks):
    data = {}
    for t, d in tasks.items():
        ids, ys = d["pool"]
        perm = np.random.RandomState(SEED + ord(t)).permutation(len(ys))
        nv = int(VAL_FRACTION * len(ys))
        va, tr = perm[:nv], perm[nv:]
        data[t] = {"name": d["name"], "train": ([ids[i] for i in tr], [ys[i] for i in tr]),
                   "val": ([ids[i] for i in va], [ys[i] for i in va]), "test": d["test"]}
    return data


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
    """4-way accuracy (no task ID); with task_classes: argmax restricted to them (task ID given)."""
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


def _min_maha(z, st):
    """Mahalanobis distance of each row of z to the nearest class mean of a task (shared shrunk covariance)."""
    d = []
    for mu in st["mu"]:
        x = z - mu
        d.append(((x @ st["P"]) * x).sum(1))
    return torch.stack(d, 1).min(1).values.clamp(min=0).sqrt()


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
    x0 = feats[0] - st["L"][0]["mu0"]
    d0sq = ((x0 @ st["L"][0]["P0"]) * x0).sum(1).clamp(min=0)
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
        st["L"].append({"mu": mu, "P": torch.from_numpy(LedoitWolf().fit(Xc).precision_).float(), "mu0": mu0,
                        "P0": torch.from_numpy(LedoitWolf().fit((Z - mu0).double().numpy()).precision_).float()})
    for key, Fb in zip(("F", "M"), base_features(model, d["train"][0])):   # frozen final / mid features
        mu = [Fb[torch.from_numpy(y == c)].mean(0) for c in cls]
        Xc = torch.cat([Fb[torch.from_numpy(y == c)] - m for c, m in zip(cls, mu)]).double().numpy()
        st[key] = {"mu": mu, "P": torch.from_numpy(LedoitWolf().fit(Xc).precision_).float()}
        if key == "F":                                     # tf5: K_PROTO k-means centres per class, pooled covariance
            from sklearn.cluster import KMeans
            cen, res = [], []
            for c in cls:
                Xk = Fb[torch.from_numpy(y == c)].double().numpy()
                km = KMeans(n_clusters=min(K_PROTO, len(Xk)), n_init=4, random_state=0).fit(Xk)
                cen += [torch.from_numpy(cc).float() for cc in km.cluster_centers_]
                res.append(Xk - km.cluster_centers_[km.labels_])
            st["FP"] = {"mu": cen, "P": torch.from_numpy(LedoitWolf().fit(np.concatenate(res)).precision_).float()}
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


def run_gov_mask_tf3(run_id, budgets, rule=None, verbose=True, rules_list=None, name="gov_mask_tf5", pick="smallest",
                     vote_comps=None):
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
    stats, tinf, trials_all = {}, {}, {}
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
            vi, vy = DATA[u]["val"]
            Rv[i, j] = (predict_taskfree3(model, vi, seen, stats, [rule], vote=vote_comps if rule == "vote" else None)[rule][0]
                        == np.array(vy)).mean()
            R_tid[i, j] = task_acc(model, ids, [cls[u].index(y) for y in ys], u)
        if verbose:
            print(f"      after {t} (k={gov.k_hist[-1]}/layer): test acc (no task ID) "
                  + "  ".join(f"{u}={R[i, j] * 100:5.2f}%" for j, u in enumerate(seen)))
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
    del model, lm
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if rule is None:
        return rules if budgets is not None else (rules, dict(zip(order, gov.k_hist)), trials_all)
    n = len(order)
    fgt = [max(R[:n - 1, j]) - R[n - 1, j] for j in range(n - 1)]
    fgt_tid = [max(R_tid[:n - 1, j]) - R_tid[n - 1, j] for j in range(n - 1)]
    return {"run_id": run_id, "method": name, "rule": rule, "rules_test": rules, "lam": None, "C": None,
            "avg_test_acc": R[-1].mean() * 100, "plasticity": np.diag(R).mean() * 100,
            "avg_forgetting": np.mean(fgt) * 100, "avg_val_acc": Rv[-1].mean() * 100,
            "val_forgetting": np.mean([max(Rv[:n - 1, j]) - Rv[n - 1, j] for j in range(n - 1)]) * 100,
            "acc_with_task_id": R_tid[-1].mean() * 100, "forgetting_with_task_id": np.mean(fgt_tid) * 100,
            "task_inference_acc": tinf, "units_per_task": dict(zip(order, gov.k_hist)), "acc_matrix_test": R.tolist()}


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
            print(f"      after {t}: test acc (no task ID) " + "  ".join(f"{u}={R[i, j] * 100:5.2f}%" for j, u in enumerate(order[:i + 1])))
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
            "acc_matrix_test": R.tolist()}


# ============================================================================ main
def b_final(r):
    """Last task's (B) final test accuracy, no task ID."""
    return np.array(r["acc_matrix_test"])[-1, -1] * 100


def certified(r):
    return b_final(r) >= CERT_ACC and r["avg_forgetting"] <= CERT_FGT


def main():
    global BASE_LM, TOK, PAD_ID, DATA
    os.makedirs(SAVE_DIR, exist_ok=True)
    BASE_LM, TOK = load_lm()
    BASE_LM.eval()
    PAD_ID = TOK.pad_token_id if TOK is not None else 0
    DATA = split_tasks(load_tasks(TOK))
    for t, d in DATA.items():
        print(f"   {t}: {d['name']:22} train {len(d['train'][1])} / val {len(d['val'][1])} / test {len(d['test'][1])}")
    state = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {"choice": {}, "table": {}, "results": []}

    def save():
        json.dump(state, open(RES_PATH, "w"), indent=1)

    # ---- reuse validation choices + finished runs from the earlier benchmark files (no GPU)
    if REUSE:
        have = {(r["run_id"], r["method"]) for r in state["results"]}
        for f in ("results_fresh.json", "results.json"):
            p = os.path.join(SAVE_DIR, f)
            if not os.path.exists(p):
                continue
            o = json.load(open(p))
            for m in METHODS:
                if m not in state["choice"] and m in o.get("choice", {}):
                    state["choice"][m] = o["choice"][m]
                    state["table"][m] = o.get("table", {}).get(m)
            for r in o.get("results", []):
                if r["method"] in METHODS and r["run_id"] < N_RUNS and (r["run_id"], r["method"]) not in have \
                        and r.get("acc_matrix_test"):
                    state["results"].append(dict(r, reused_from=f)); have.add((r["run_id"], r["method"]))
        print(f"   reused: choices {sorted(state['choice'])} | {len(state['results'])} finished runs")
        save()

    # ---- choices on VALIDATION (seed offset 999) for anything not reused
    grids = {"ewc": ("lam", LAMBDA_GRID), "si": ("lam", LAMBDA_GRID), "hope_cms": ("C", CMS_PERIODS)}
    for m, (key, grid) in grids.items():
        if m not in METHODS or m in state["choice"]:
            continue
        tab = state["table"].setdefault(m, {}) or {}
        state["table"][m] = tab
        print(f"\n🎛️  {m}: {key} on VALIDATION (final mean val acc, no task ID)")
        for v in grid:
            if str(v) in tab:
                continue
            r = run_sequence(999, m, **{key: v}, verbose=False)
            tab[str(v)] = [r["avg_val_acc"], r["val_forgetting"]]
            print(f"   {key}={v:g}: val ACC {r['avg_val_acc']:6.2f}% | val FGT {r['val_forgetting']:6.2f}%")
            save()
        state["choice"][m] = float(max(tab, key=lambda k: tab[k][0]))
        print(f"   → {key} = {state['choice'][m]:g}")
        save()
    if "gov_mask_tf5" in METHODS and "gov_mask_tf5" not in state["choice"]:
        print("\n🧪 gov_mask_tf5 on VALIDATION: budgets with the best val accuracy, then the routing rule")
        rv, units, trials = run_gov_mask_tf3(999, None, rule=None, rules_list=TF5_RULES, name="gov_mask_tf5", pick="best")
        rule = max(TF5_RULES, key=lambda r: rv[r]["final_acc"])
        state["choice"]["gov_mask_tf5"] = {"rule": rule, "budgets": units, "vote": rv["vote"]["components"]}
        state["table"]["gov_mask_tf5"] = dict(rv, budget_trials=trials)
        print(f"   → units per layer {units} | rule {rule}")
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
                    r = run_gov_mask_tf3(rid, c["budgets"], rule=c["rule"], rules_list=TF5_RULES, name=m,
                                         vote_comps=c.get("vote"))
                else:
                    r = run_sequence(rid, m, **kw)
                r["seconds"] = round(time.time() - t0)
                state["results"].append(r)
                save()
            if "task_inference_acc" in r:
                print(f"   task inference: {r['task_inference_acc']} % | FGT with task ID {r['forgetting_with_task_id']:.2f}%")
            print(f"   ACC {r['avg_test_acc']:.2f}% | PLAST {r['plasticity']:.2f}% | FGT {r['avg_forgetting']:.2f}% "
                  f"| ACC with task ID {r['acc_with_task_id']:.2f}%")
            print(f"   TOPO-2026: task B {b_final(r):.2f}% (>= {CERT_ACC:.0f}) | FGT {r['avg_forgetting']:.2f}% "
                  f"(<= {CERT_FGT:.0f}) " + ("✅ CERTIFIED" if certified(r) else "❌ NOT CERTIFIED"))

    # ---- summary
    from scipy.stats import ttest_rel
    by = {m: sorted([r for r in state["results"] if r["method"] == m], key=lambda r: r["run_id"]) for m in METHODS}
    print("\n" + "=" * 80 + "\n📊 TEST, no task ID (mean ± sd over seeds)\n" + "=" * 80)
    print(f"   {'method':13} {'ACC':>14} {'PLAST':>14} {'FGT':>14} {'ACC w/ task ID':>16} {'TOPO-2026':>10} seeds")
    for m in METHODS:
        rs = by[m]
        if not rs:
            continue
        f = lambda k: f"{np.mean([r[k] for r in rs]):6.2f} ± {np.std([r[k] for r in rs], ddof=1) if len(rs) > 1 else 0:4.2f}"
        print(f"   {m:13} {f('avg_test_acc'):>14} {f('plasticity'):>14} {f('avg_forgetting'):>14} "
              f"{f('acc_with_task_id'):>16} {sum(map(certified, rs)):>6}/{len(rs)}    {len(rs)}")
    print("\n" + "=" * 80 + "\n📋 EVERY METHOD, EVERY SEED (test, no task ID)\n" + "=" * 80)
    print(f"   {'seed':>4} {'method':13} {'ACC':>7} {'PLAST':>7} {'FGT':>7} {'ACC w/ ID':>10} {'task B':>7}  TOPO-2026")
    for rid in range(N_RUNS):
        for m in METHODS:
            r = next((x for x in by[m] if x["run_id"] == rid), None)
            if r:
                print(f"   {SEED + rid:4d} {m:13} {r['avg_test_acc']:7.2f} {r['plasticity']:7.2f} {r['avg_forgetting']:7.2f} "
                      f"{r['acc_with_task_id']:10.2f} {b_final(r):7.2f}  {'✅' if certified(r) else '❌'}")
        print()
    g = by.get("gov_mask_tf5", [])
    if g:
        print(f"   gov_mask_tf5: task inference " + ", ".join(
            f"{t} {np.mean([r['task_inference_acc'][t] for r in g]):.1f}%" for t, _, _ in TASKS)
              + f" | forgetting with task ID {np.mean([r['forgetting_with_task_id'] for r in g]):.2f}%"
              + f" | units/layer {g[0]['units_per_task']} | rule {g[0].get('rule')} (validation)")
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
    print(f"\n   💾 {RES_PATH}")


if __name__ == "__main__":
    main()