# ============================================================================
# TOPO-2026: TOWARD SUTTON'S CONTINUAL LEARNER, 2-TASK AG NEWS (task-free)
#   Closes, one switch at a time, three gaps of gov_mask_tf5 named in the paper's discussion:
#
#   (1) NO TASK BOUNDARIES. The learner sees ONE stream of labelled mini-batches (Task A World vs Sports,
#       then Task B Business vs Sci/Tech), with no task flag. A shift detector on FROZEN features decides
#       when a new segment starts: after a warm-up it fits a shrunk Gaussian (Ledoit-Wolf) to the current
#       segment, scores each new batch by its mean Mahalanobis distance, z-scored by the segment's own
#       held-out texts (Worsley-style calibration; v2: text by text, standard error of a batch mean
#       sd/sqrt(n), warm-up 16 batches; v1 calibrated on 4 batch means and raised a false alarm in Task A), and opens a new segment after DETECT_CONSEC
#       consecutive batches above DETECT_Z. A segment is consolidated (units chosen, trained, frozen,
#       statistics kept) when the next one opens or the stream ends; its texts are then discarded.
#       If a new segment's batches are familiar to an earlier segment (recurrence), nothing is allocated.
#       Held: the CURRENT segment's texts (a working memory, as any per-task training needs); no past data.
#   (2) UNIT RELEASE. At consolidation, the segment's own units are ranked by CBP contribution utility
#       (Dohare et al. 2024) and the lowest are released (Δ reset to 0, back to the free pool) while the
#       segment's validation accuracy stays within RELEASE_TOL. Released units were never seen by any
#       other segment, so forgetting with task ID stays exactly 0; the cost is at most RELEASE_TOL of the
#       segment's own accuracy. (Releasing units of OLD segments cannot be verified without their data,
#       so it is not done.)
#   (3) ADAPTING BACKBONE. The attention projections (q, k, v, o) of the trained blocks learn too, shared
#       by all segments, with Gradient Projection Memory (Saha et al. 2021): each segment stores an
#       orthonormal basis of its inputs to every adapted projection (statistics, not texts), and later
#       gradients are projected orthogonal to it (plain SGD + momentum, so updates stay in that space).
#       Routing still uses the ORIGINAL backbone (adaptation switched off for the routing pass), so
#       frozen statistics do not drift. Forgetting with task ID is no longer 0 by construction: measured.
#
#   VARIANTS (same data, same seeds 123-127, paired):
#     oracle          task boundaries given, no release, frozen backbone (reference; gov_mask_tf5 training
#                     with the 'smallest' budget policy, since a stream learner cannot know how many tasks come)
#     stream          (1)
#     stream_release  (1) + (2)
#     full            (1) + (2) + (3)
#   VALIDATION (seed offset 999, never test): detector threshold DETECT_Z (v2: the middle of the grid values
#   that find exactly the true segments on the validation stream), routing rule (fmaha_cal / fproto_cal).
#   Metrics (test, 4 classes, no task ID): ACC, PLAST, FGT, last task (B); with task ID: ACC, FGT;
#   units owned; segments, false alarms, detection delay. TOPO-2026: last task >= 85 % AND FGT <= 10 %.
#   Paired t-tests vs oracle, Holm per metric. Resumable; finished runs print "(saved)".
#   HF token: Colab Secrets (HF_TOKEN) or the HF_TOKEN environment variable; never written in code.
#   Smoke test (CPU, tiny random model, synthetic data): TOPO_SMOKE=1 python topo_agnews2_sutton.py
# ============================================================================
import os, json, copy, random, time, logging, warnings
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("TOPO_SMOKE") == "1"
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
VARIANTS = {                      # name: (boundaries detected, release, adapting backbone)
    "oracle": (False, False, False),
    "stream": (True, False, False),
    "stream_release": (True, True, False),
    "full": (True, True, True),
}
SEED, N_RUNS = 123, 5
N_TRAIN_POOL, N_TEST, VAL_FRACTION = 1500, 1000, 0.2          # same data as the 2-task benchmark
SEG_VAL_FRACTION = 0.2                                         # the learner's own split of each segment
MAX_LEN, BATCH, EVAL_BATCH, STREAM_BATCH = 128, 16, 64, 32
MAX_EPOCHS, PATIENCE = 5, 2
LR_HEAD, LR_MASK = 1e-3, 1e-4
LR_SHARED, MOMENTUM_SHARED = 1e-3, 0.9                         # (3): SGD on the adapted attention weights
N_TRAIN_LAYERS = 4
UTIL_SAMPLE = 256
AUTO_K0, AUTO_K_STEP, AUTO_TOL_MIN, AUTO_Z, AUTO_K_RESERVE = 16, 4, 0.002, 1.0, 64
K_PROTO = 4
DETECT_WARMUP, DETECT_CONSEC, DETECT_REFIT = 16, 2, 8          # batches (v2: warm-up 8 -> 16)
DETECT_Z_GRID = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0]
REC_Z = 3.0                                                    # recurrence: mean score of the new batches within
                                                               # REC_Z standard errors of an old segment's own val
EVAL_LAG = 4                                                   # batches after a true boundary before row k
RELEASE_TOL = 0.005                                            # (2): allowed drop of the segment's val acc
GPM_THRESH, GPM_TOKENS = 0.97, 4096                            # (3): energy kept per segment, tokens sampled
ADAPT_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")
RULES = ["fmaha_cal", "fproto_cal"]
CERT_ACC, CERT_FGT = 85.0, 10.0
TASKS = [("A", "World vs Sports", [0, 1]), ("B", "Business vs Sci/Tech", [2, 3])]
N_CLASSES = 4
PAPER_REF = "gov_mask_tf5 (paper, boundaries given, 'best' budgets): ACC 89.47 ± 0.35 | FGT 6.46 ± 0.09 | last 87.96"

try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")
SAVE_DIR, CACHE_DIR = "./topo_agnews2_sutton_v2", "./agnews2_cache"
try:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE_DIR = "/content/drive/MyDrive/TOPO2026/topo_agnews2_sutton_v2"
    CACHE_DIR = "/content/drive/MyDrive/TOPO2026/agnews2_cache"
except Exception:
    pass
if SMOKE:
    N_RUNS, N_TRAIN_POOL, N_TEST, MAX_EPOCHS = 2, 480, 100, 2
    AUTO_K0, AUTO_K_RESERVE, UTIL_SAMPLE, GPM_TOKENS = 4, 4, 64, 512
    DETECT_WARMUP = 6                                          # smoke tasks are only 12-15 batches long
    SAVE_DIR, CACHE_DIR = "./smoke_sutton", "./smoke_sutton_cache"
RES_PATH = os.path.join(SAVE_DIR, "results.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
CLS = {t: c for t, _, c in TASKS}
print("=" * 80)
print(f"🔬 TOWARD SUTTON'S CONTINUAL LEARNER (v2) | 2-task AG News, task-free | variants {', '.join(VARIANTS)}")
print(f"   device {device} | AMP {AMP} | model {MODEL_NAME if not SMOKE else 'SMOKE tiny'} | results {RES_PATH}")
print("=" * 80)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def autocast():
    return torch.autocast(device.type, dtype=AMP) if AMP else torch.autocast("cpu", enabled=False)


# ============================================================================
# DATA (same cache and splits as topo_agnews2_taskfree_tf5.py)
# ============================================================================
def load_tasks(tok):
    if SMOKE:                                   # each task its own token range, so a shift is visible
        rng = np.random.RandomState(SEED)
        cues = rng.choice(np.arange(20, 400), size=N_CLASSES, replace=False)
        rngs = {"A": (14, 250), "B": (250, 500)}

        def gen(t, classes, n):
            ids, ys = [], []
            for _ in range(n):
                y = int(rng.choice(classes))
                seq = rng.randint(*rngs[t], size=rng.randint(8, 30)).tolist() + [int(cues[y])] * 3
                rng.shuffle(seq); ids.append(seq); ys.append(y)
            return ids, ys
        return {t: {"name": n, "pool": gen(t, c, N_TRAIN_POOL), "test": gen(t, c, N_TEST)} for t, n, c in TASKS}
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
                raw[tid][key] = ([str(x) for x in sub["text"]], [int(y) for y in sub["label"]])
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


def make_stream(run_id, split="val"):
    """One stream of labelled batches; the true task is kept ONLY for evaluation bookkeeping.
    Test runs stream ALL 1,500 texts of a task (train + val pool), so a segment's own 80/20 split gives
    1,200 / 300, the sizes the paper's gov_mask_tf5 used for its unit training and its frozen statistics.
    Validation runs stream only the train part, since they are scored on the val part."""
    rng = np.random.RandomState(SEED + run_id + 77)
    stream, ends = [], []
    for t, _, _ in TASKS:
        ids, ys = DATA[t]["train"]
        if split == "test":
            ids, ys = ids + DATA[t]["val"][0], ys + DATA[t]["val"][1]
        perm = rng.permutation(len(ys))
        for b in range(0, len(perm), STREAM_BATCH):
            k = perm[b:b + STREAM_BATCH]
            stream.append(([ids[j] for j in k], [ys[j] for j in k], t))
        ends.append(len(stream) - 1)
    return stream, ends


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


# ============================================================================
# MODEL: frozen LM, per-unit MLP changes owned by segments, optional adapted attention (GPM)
# ============================================================================
class MaskedMLP(nn.Module):
    """Qwen2 MLP, pretrained weights frozen, a trainable change per unit (as in the paper)."""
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


class AdaptLinear(nn.Module):
    """A pretrained projection W0 (frozen) + a shared change dW (gap 3); dW off for the routing pass."""
    def __init__(self, lin):
        super().__init__()
        self.register_buffer("W0", lin.weight.detach().clone())
        self.register_buffer("b0", None if lin.bias is None else lin.bias.detach().clone())
        self.dW = nn.Parameter(torch.zeros_like(self.W0))
        self.on, self.rec, self.U = True, None, None      # U: GPM basis of earlier segments' inputs (in x r)

    def forward(self, x):
        if self.rec is not None:
            self.rec(x)
        return F.linear(x, self.W0 + self.dW if self.on else self.W0, self.b0)


class SegModel(nn.Module):
    def __init__(self, lm, adapt):
        super().__init__()
        self.lm, self.adapt = lm, adapt
        L = len(lm.layers)
        self.layer_ids = list(range(L - N_TRAIN_LAYERS, L))
        self.mm, self.al = {}, []
        for li in self.layer_ids:
            lm.layers[li].mlp = MaskedMLP(lm.layers[li].mlp).to(device)
            self.mm[li] = lm.layers[li].mlp
            if adapt:
                att = lm.layers[li].self_attn
                for n in ADAPT_NAMES:
                    setattr(att, n, AdaptLinear(getattr(att, n)).to(device))
                    self.al.append(getattr(att, n))
        self.H = lm.config.hidden_size
        self.heads = nn.ModuleDict()
        self.seg_classes, self.masks = {}, {}

    def set_mask(self, masks):
        for li in self.layer_ids:
            self.mm[li].unit_mask = masks[li]

    def set_adapt(self, on):
        for a in self.al:
            a.on = on

    def zero_mask(self):
        return {li: torch.zeros(self.mm[li].Wg.shape[0], device=device) for li in self.layer_ids}

    def encode(self, ids, mask):
        with autocast():
            h = self.lm(input_ids=ids, attention_mask=mask).last_hidden_state
        h, m = h.float(), mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        last = h[torch.arange(h.size(0), device=h.device), (mask.sum(1) - 1).clamp(min=0)]
        return torch.cat([mean, last], -1)

    def seg_logits(self, ids, mask, s):
        self.set_adapt(True); self.set_mask(self.masks[s])
        return self.heads[str(s)](self.encode(ids, mask))

    @torch.no_grad()
    def frozen(self, ids, mask):
        """ORIGINAL backbone features (no unit changes, adaptation off): routing and shift detection."""
        self.set_adapt(False); self.set_mask(self.zero_mask())
        f = self.encode(ids, mask).cpu()
        self.set_adapt(True)
        return f


@torch.no_grad()
def frozen_feats(model, ids_list):
    model.eval()
    return torch.cat([model.frozen(*collate(ids_list[i:i + EVAL_BATCH], PAD_ID)) for i in range(0, len(ids_list), EVAL_BATCH)])


@torch.no_grad()
def seg_acc(model, ids_list, ys, s):
    """Accuracy of segment s's head with its units (task ID given), labels global."""
    model.eval()
    cl = torch.tensor(model.seg_classes[s])
    p = torch.cat([cl[model.seg_logits(*collate(ids_list[i:i + EVAL_BATCH], PAD_ID), s).argmax(1).cpu()]
                   for i in range(0, len(ys), EVAL_BATCH)])
    return float((p.numpy() == np.array(ys)).mean())


# ============================================================================
# UNIT OWNERSHIP (gov_mask), RELEASE (gap 2), GPM (gap 3)
# ============================================================================
class Owner:
    def __init__(self, model):
        self.model = model
        I = model.mm[model.layer_ids[0]].Wg.shape[0]
        self.I = I
        self.owner = {li: torch.full((I,), -1, dtype=torch.long, device=device) for li in model.layer_ids}
        self.k_hist, self.released = [], []

    def owned(self, li):
        return self.owner[li] >= 0

    def base(self):
        return {li: self.owned(li).float() for li in self.model.layer_ids}

    def n_owned(self):
        return int(sum(int(self.owned(li).sum()) for li in self.model.layer_ids) / len(self.model.layer_ids))

    @torch.no_grad()
    def utility(self, ids_list, masks):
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
        self.model.set_adapt(True); self.model.set_mask(masks)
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
            Wd = mm.Wd + mm.dd * masks[li][None, :]
            u[li] = st[li]["abs"] / max(st[li]["n"], 1.0) * Wd.abs().sum(0).float()
        return u

    @torch.no_grad()
    def reset_free(self):
        for li, mm in self.model.mm.items():
            free = ~self.owned(li)
            mm.dg[free] = 0.0; mm.du[free] = 0.0; mm.dd[:, free] = 0.0

    def _train(self, s, d, rng):
        """Train free units in s's mask + head s (+ shared dW, projected); early stopping on s's val."""
        model, head = self.model, model_head(self.model, s)
        cl = model.seg_classes[s]
        (tr_ids, tr_y), (va_ids, va_y) = d["train"], d["val"]
        tr_l = torch.tensor([cl.index(y) for y in tr_y], device=device)
        D = [p for mm in model.mm.values() for p in (mm.dg, mm.du, mm.dd)]
        opt = torch.optim.AdamW([{"params": D, "lr": LR_MASK, "weight_decay": 0.0},
                                 {"params": list(head.parameters()), "lr": LR_HEAD, "weight_decay": 0.0}])
        S = [a.dW for a in model.al]
        opt_s = torch.optim.SGD(S, lr=LR_SHARED, momentum=MOMENTUM_SHARED) if S else None
        best, wait, state = -1, 0, None
        for ep in range(MAX_EPOCHS):
            model.train()
            perm = rng.permutation(len(tr_y))
            for b in range(0, len(perm), BATCH):
                k = perm[b:b + BATCH]
                loss = F.cross_entropy(model.seg_logits(*collate([tr_ids[j] for j in k], PAD_ID), s), tr_l[k])
                opt.zero_grad(set_to_none=True)
                if opt_s:
                    opt_s.zero_grad(set_to_none=True)
                loss.backward()
                for li, mm in model.mm.items():         # owned units never change
                    own = self.owned(li)
                    if own.any():
                        mm.dg.grad[own] = 0; mm.du.grad[own] = 0; mm.dd.grad[:, own] = 0
                for a in model.al:                      # GPM: no change along earlier segments' inputs
                    if a.dW.grad is not None and a.U is not None:
                        g = a.dW.grad
                        a.dW.grad = g - (g @ a.U) @ a.U.T
                torch.nn.utils.clip_grad_norm_(D + list(head.parameters()) + S, 1.0)
                opt.step()
                if opt_s:
                    opt_s.step()
            v = seg_acc(model, va_ids, va_y, s)
            if v > best:
                best, wait = v, 0
                state = ([p.detach().clone() for p in D], copy.deepcopy(head.state_dict()), [p.detach().clone() for p in S])
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        with torch.no_grad():
            for p, q in zip(D + S, state[0] + state[2]):
                p.copy_(q)
        head.load_state_dict(state[1])
        return best

    def learn(self, s, d, rng):
        """gov_mask with the 'smallest' budget policy (a stream learner does not know how many tasks come)."""
        model = self.model
        n_free = min(int((~self.owned(li)).sum()) for li in model.layer_ids)
        k_max = max(1, n_free - AUTO_K_RESERVE)
        u = self.utility(d["train"][0], self.base())
        order = {}
        for li in model.layer_ids:
            v = u[li].clone(); v[self.owned(li)] = -float("inf")
            order[li] = torch.argsort(v, descending=True)
        head0 = copy.deepcopy(model_head(model, s).state_dict())
        dW0 = [a.dW.detach().clone() for a in model.al]
        grid, k = [], AUTO_K0
        while k < k_max:
            grid.append(k); k *= AUTO_K_STEP
        grid.append(k_max)
        n_val, cands, trials, chosen = len(d["val"][1]), [], [], None
        for k in grid:
            self.reset_free()
            model_head(model, s).load_state_dict(head0)
            with torch.no_grad():
                for a, w in zip(model.al, dW0):
                    a.dW.copy_(w)
            m = {}
            for li in model.layer_ids:
                mk = self.owned(li).clone(); mk[order[li][:k]] = True; m[li] = mk.float()
            model.masks[s] = m
            v = self._train(s, d, rng)
            trials.append((int(k), round(v * 100, 2)))
            cands.append((k, v, ({li: (mm.dg[order[li][:k]].detach().clone(), mm.du[order[li][:k]].detach().clone(),
                                       mm.dd[:, order[li][:k]].detach().clone()) for li, mm in model.mm.items()},
                                 copy.deepcopy(model_head(model, s).state_dict()), [a.dW.detach().clone() for a in model.al])))
            if len(cands) >= 2:
                best_v = cands[-1][1]
                tol = max(AUTO_TOL_MIN, AUTO_Z * np.sqrt(max(best_v * (1 - best_v), 1e-4) / n_val))
                if cands[-2][1] >= best_v - tol:
                    chosen = cands[-2]; break
        chosen = chosen or cands[-1]
        k, v, (deltas, hs, dWs) = chosen
        with torch.no_grad():
            self.reset_free()
            for li, mm in model.mm.items():
                idx = order[li][:k]
                mm.dg[idx], mm.du[idx], mm.dd[:, idx] = deltas[li]
                self.owner[li][idx] = s
            for a, w in zip(model.al, dWs):
                a.dW.copy_(w)
        model.masks[s] = self.base()
        model_head(model, s).load_state_dict(hs)
        self.k_hist.append(int(k))
        return v, trials

    @torch.no_grad()
    def release(self, s, d, v_trained):
        """Gap 2: release s's lowest-utility units while s's val acc stays within RELEASE_TOL (binary search)."""
        model = self.model
        mine = {li: (self.owner[li] == s).nonzero().flatten() for li in model.layer_ids}
        k = min(len(x) for x in mine.values())
        if k <= 1:
            self.released.append(0); return 0, v_trained
        u = self.utility(d["train"][0], model.masks[s])
        low = {li: mine[li][torch.argsort(u[li][mine[li]])] for li in model.layer_ids}   # ascending utility

        def acc_without(r):
            m = {li: model.masks[s][li].clone() for li in model.layer_ids}
            for li in model.layer_ids:
                m[li][low[li][:r]] = 0.0
            saved = model.masks[s]
            model.masks[s] = m
            a = seg_acc(model, *d["val"], s)
            model.masks[s] = saved
            return a
        lo, hi, best_a = 0, k - 1, v_trained            # largest r with acc >= v_trained - tol
        while lo < hi:
            mid = (lo + hi + 1) // 2
            a = acc_without(mid)
            if a >= v_trained - RELEASE_TOL:
                lo, best_a = mid, a
            else:
                hi = mid - 1
        r = lo
        for li, mm in model.mm.items():
            idx = low[li][:r]
            mm.dg[idx] = 0.0; mm.du[idx] = 0.0; mm.dd[:, idx] = 0.0
            self.owner[li][idx] = -1
        for t in list(model.masks):                      # every segment sees the owned set as it is now
            model.masks[t] = {li: (self.owner[li] >= 0).float() * (self.owner[li] <= t).float() for li in model.layer_ids}
        self.released.append(int(r))
        return int(r), (best_a if r else v_trained)


def model_head(model, s):
    return model.heads[str(s)]


@torch.no_grad()
def gpm_update(model, s, ids_list):
    """Gap 3: add to each adapted projection's basis the input directions of segment s (Saha et al. 2021)."""
    if not model.al:
        return []
    cur, X = {}, {id(a): [] for a in model.al}

    def rec_for(a):
        def rec(x):
            xs = x.float()[cur["mask"].bool()]
            X[id(a)].append(xs.cpu())
        return rec
    for a in model.al:
        a.rec = rec_for(a)
    model.eval(); model.set_adapt(True); model.set_mask(model.masks[s])
    try:
        sample = ids_list[:UTIL_SAMPLE]
        for i in range(0, len(sample), EVAL_BATCH):
            ids, mask = collate(sample[i:i + EVAL_BATCH], PAD_ID)
            cur["mask"] = mask
            model.encode(ids, mask)
    finally:
        for a in model.al:
            a.rec = None
    g = torch.Generator().manual_seed(SEED + s)
    ranks = []
    for a in model.al:
        Xa = torch.cat(X[id(a)])
        if Xa.shape[0] > GPM_TOKENS:
            Xa = Xa[torch.randperm(Xa.shape[0], generator=g)[:GPM_TOKENS]]
        R = Xa.T.double()                                         # in x N
        total = float((R ** 2).sum())
        if a.U is None:
            Uf, Sv, _ = torch.linalg.svd(R, full_matrices=False)
            frac = torch.cumsum(Sv ** 2, 0) / total
            r = int((frac < GPM_THRESH).sum()) + 1
            U = Uf[:, :r]
        else:
            U0 = a.U.double().cpu()
            Rp = R - U0 @ (U0.T @ R)
            Uf, Sv, _ = torch.linalg.svd(Rp, full_matrices=False)
            acc, r = (total - float((Rp ** 2).sum())) / total, 0
            for sv in (Sv ** 2).tolist():
                if acc >= GPM_THRESH:
                    break
                acc += sv / total; r += 1
            U = torch.cat([U0, Uf[:, :r]], 1)
            U, _ = torch.linalg.qr(U)
        U = U[:, :R.shape[0]]
        a.U = U.float().to(device)
        ranks.append(int(U.shape[1]))
    return ranks


# ============================================================================
# FROZEN STATISTICS AND ROUTING (as gov_mask_tf5's frozen-feature rules)
# ============================================================================
def _min_maha(z, st):
    d = [((z - mu) @ st["P"] * (z - mu)).sum(1) for mu in st["mu"]]
    return torch.stack(d, 1).min(1).values.clamp(min=0).sqrt()


@torch.no_grad()
def seg_stats(model, d, s):
    """Summary statistics of segment s's own texts in the ORIGINAL feature space; then its texts are dropped."""
    from sklearn.covariance import LedoitWolf
    from sklearn.cluster import KMeans
    cl = model.seg_classes[s]
    Fb = frozen_feats(model, d["train"][0])
    y = np.array(d["train"][1])
    mu = [Fb[torch.from_numpy(y == c)].mean(0) for c in cl]
    Xc = torch.cat([Fb[torch.from_numpy(y == c)] - m for c, m in zip(cl, mu)]).double().numpy()
    st = {"F": {"mu": mu, "P": torch.from_numpy(LedoitWolf().fit(Xc).precision_).float()}}
    cen, res = [], []
    for c in cl:
        Xk = Fb[torch.from_numpy(y == c)].double().numpy()
        km = KMeans(n_clusters=min(K_PROTO, len(Xk)), n_init=4, random_state=0).fit(Xk)
        cen += [torch.from_numpy(cc).float() for cc in km.cluster_centers_]
        res.append(Xk - km.cluster_centers_[km.labels_])
    st["FP"] = {"mu": cen, "P": torch.from_numpy(LedoitWolf().fit(np.concatenate(res)).precision_).float()}
    Vb = frozen_feats(model, d["val"][0])
    raw = _raw(Vb, st)
    st["cal"] = {k: (float(v.mean()), float(v.std().clamp(min=1e-6))) for k, v in raw.items()}
    return st


def _raw(fb, st):
    return {"fmaha": _min_maha(fb, st["F"]), "fproto": _min_maha(fb, st["FP"])}


def familiarity(fb, st):
    """Per rule, higher = more familiar: minus the score z-scored by the segment's own validation (Worsley)."""
    raw = _raw(fb, st)
    z = {k: (v - st["cal"][k][0]) / st["cal"][k][1] for k, v in raw.items()}
    return {"fmaha_cal": -z["fmaha"], "fproto_cal": -z["fproto"]}


@torch.no_grad()
def predict(model, ids_list, segs, stats, rules):
    """NO task ID. {rule: (global predictions, chosen segment)}; segs empty -> -1 (nothing learned yet)."""
    n = len(ids_list)
    if not segs:
        return {r: (np.full(n, -1), np.full(n, -1)) for r in rules}
    model.eval()
    out = {r: ([], []) for r in rules}
    for i in range(0, n, EVAL_BATCH):
        ids, mask = collate(ids_list[i:i + EVAL_BATCH], PAD_ID)
        fb = model.frozen(ids, mask)
        fam = [familiarity(fb, stats[s]) for s in segs]
        lab = torch.stack([torch.tensor(model.seg_classes[s])[model.seg_logits(ids, mask, s).argmax(1).cpu()] for s in segs], 1)
        for r in rules:
            j = torch.stack([f[r] for f in fam], 1).argmax(1)
            out[r][0].append(lab[torch.arange(len(j)), j]); out[r][1].append(torch.tensor(segs)[j])
    return {r: (torch.cat(p).numpy(), torch.cat(c).numpy()) for r, (p, c) in out.items()}


# ============================================================================
# GAP 1: SHIFT DETECTOR ON FROZEN FEATURES
# ============================================================================
class Detector:
    def __init__(self, z):
        self.z = z
        self.reset()

    def reset(self):
        self.feats, self.n_pending, self.mu, self.since = [], 0, None, 0

    def _fit(self):
        from sklearn.covariance import LedoitWolf
        fit = torch.cat(self.feats[0::2]).double().numpy()        # fit on even batches,
        lw = LedoitWolf().fit(fit)
        mu, P = torch.from_numpy(lw.location_).float(), torch.from_numpy(lw.precision_).float()
        # v2: calibrate on the held-out (odd) batches TEXT BY TEXT (~half the warm-up texts), not on a handful
        # of batch means; a batch's score is then the z of its mean distance, standard error sd / sqrt(n)
        cal = self._dists(torch.cat(self.feats[1::2]), mu, P)
        m = float(cal.mean())
        self.cal = (m, max(float(cal.std(unbiased=True)), 0.02 * m, 1e-6))
        lw = LedoitWolf().fit(torch.cat(self.feats).double().numpy())   # then refit on all
        self.mu, self.P = torch.from_numpy(lw.location_).float(), torch.from_numpy(lw.precision_).float()
        self.since = 0

    @staticmethod
    def _dists(b, mu, P):
        x = b - mu
        return ((x @ P) * x).sum(1).clamp(min=0).sqrt()

    def score(self, fb):
        return (float(self._dists(fb, self.mu, self.P).mean()) - self.cal[0]) / (self.cal[1] / np.sqrt(fb.shape[0]))

    def update(self, fb):
        """'append' | 'hold' (suspected shift) | ('rejoin', n) | 'shift'."""
        if self.mu is None:
            self.feats.append(fb)
            if len(self.feats) >= DETECT_WARMUP:
                self._fit()
            return "append"
        zb = self.score(fb)
        if zb > self.z:
            self.n_pending += 1
            self.pend_feats = getattr(self, "pend_feats", []) + [fb]
            return "shift" if self.n_pending >= DETECT_CONSEC else "hold"
        ev = "append"
        if self.n_pending:
            self.feats += self.pend_feats
            ev = ("rejoin", self.n_pending)
        self.n_pending, self.pend_feats = 0, []
        self.feats.append(fb); self.since += 1
        if self.since >= DETECT_REFIT:
            self._fit()
        return ev

    def take_pending(self):
        p = getattr(self, "pend_feats", [])
        self.pend_feats, self.n_pending = [], 0
        return p


@torch.no_grad()
def simulate_detection(model, stream, z):
    """Detector only (no training): segment starts found on a stream, for choosing DETECT_Z on validation."""
    det, starts = Detector(z), [0]
    feats = [model.frozen(*collate(ids, PAD_ID)) for ids, _, _ in stream]
    for i, fb in enumerate(feats):
        ev = det.update(fb)
        if ev == "shift":
            pend = det.take_pending()
            starts.append(i - len(pend) + 1)
            det.reset()
            for f in pend:
                det.update(f)
    return starts


# ============================================================================
# ONE RUN OF ONE VARIANT
# ============================================================================
def run_variant(run_id, variant, z, rules, split="test", verbose=True):
    detect, release, adapt = VARIANTS[variant]
    set_seed(SEED + run_id)
    rng = np.random.RandomState(SEED + run_id)
    lm = copy.deepcopy(BASE_LM).to(device)
    lm.requires_grad_(False)
    model = SegModel(lm, adapt)
    own = Owner(model)
    stream, ends = make_stream(run_id, split)
    order = [t for t, _, _ in TASKS]
    nT = len(order)
    R = {r: np.zeros((nT, nT)) for r in rules}
    R_tid = np.zeros((nT, nT))
    stats, segs, seg_true, log = {}, [], {}, {"segments": []}
    buf, pend, det = {"ids": [], "ys": [], "true": []}, [], Detector(z)
    state = {"recurring": None, "next_s": 0}
    eval_at = {e + EVAL_LAG: k for k, e in enumerate(ends[:-1])}

    def consolidate():
        if not buf["ys"]:
            return
        if state["recurring"] is not None:            # familiar data: nothing to learn, nothing allocated
            log["segments"].append({"recurrence_of": state["recurring"], "batches": len(buf["true"])})
            return
        s = state["next_s"]; state["next_s"] += 1
        ids, ys = buf["ids"], buf["ys"]
        perm = rng.permutation(len(ys))
        nv = max(1, int(SEG_VAL_FRACTION * len(ys)))
        d = {"train": ([ids[i] for i in perm[nv:]], [ys[i] for i in perm[nv:]]),
             "val": ([ids[i] for i in perm[:nv]], [ys[i] for i in perm[:nv]])}
        model.seg_classes[s] = sorted(set(ys))
        model.heads[str(s)] = nn.Linear(2 * model.H, len(model.seg_classes[s])).to(device)
        t0 = time.time()
        v, trials = own.learn(s, d, rng)
        r_rel, v_rel = own.release(s, d, v) if release else (0, v)
        ranks = gpm_update(model, s, d["train"][0])
        stats[s] = seg_stats(model, d, s)
        segs.append(s)
        tc = {t: buf["true"].count(t) for t in order if buf["true"].count(t)}
        seg_true[s] = max(tc, key=tc.get)
        log["segments"].append({"segment": s, "classes": model.seg_classes[s], "true_batches": tc, "units": own.k_hist[-1],
                                "released": r_rel, "val_trained": v * 100, "val_final": v_rel * 100, "trials": trials,
                                "gpm_rank": ranks, "seconds": round(time.time() - t0)})
        if verbose:
            print(f"      segment {s} (true batches {tc}, classes {model.seg_classes[s]}): units {own.k_hist[-1]}/layer"
                  + (f", released {r_rel} → kept {own.k_hist[-1] - r_rel}" if release else "")
                  + f" | val {v * 100:.2f}%" + (f" → {v_rel * 100:.2f}%" if release else "")
                  + (f" | GPM rank {min(ranks)}-{max(ranks)}" if ranks else "") + f" | trials {trials} | {time.time() - t0:.0f}s")

    def open_segment(new_batches):
        """Recurrence test: are the new batches familiar to an earlier segment?"""
        state["recurring"] = None
        if segs and new_batches:                         # same scale as the detector: z of a MEAN over n texts
            fb, key = torch.cat(new_batches), rules[0].replace("_cal", "")
            zs = {}
            for s in segs:
                m, sd_ = stats[s]["cal"][key]
                zs[s] = (float(_raw(fb, stats[s])[key].mean()) - m) / (sd_ / np.sqrt(fb.shape[0]))
            best = min(zs, key=zs.get)
            if zs[best] <= REC_Z:
                state["recurring"] = best

    def evaluate_row(k):
        seen = order[:k + 1]
        for j, u in enumerate(seen):
            ids, ys = DATA[u][split]
            for r, (p, _) in predict(model, ids, segs, stats, rules).items():
                R[r][k, j] = (p == np.array(ys)).mean()
            sm = [s for s in segs if seg_true.get(s) == u]
            R_tid[k, j] = seg_acc(model, ids, ys, sm[0]) if sm else 0.0
        if verbose:
            r0 = rules[0]
            print(f"      after {order[k]}: test acc (no task ID, {r0}) "
                  + "  ".join(f"{u}={R[r0][k, j] * 100:5.2f}%" for j, u in enumerate(seen))
                  + f" | units owned {own.n_owned()}/layer")

    det_events, i_shift = [], []
    for i, (ids, ys, t_true) in enumerate(stream):
        if not detect:                                   # oracle: boundary given
            if i > 0 and stream[i - 1][2] != t_true:
                consolidate(); buf = {"ids": [], "ys": [], "true": []}
            buf["ids"] += ids; buf["ys"] += ys; buf["true"] += [t_true]
        else:
            fb = model.frozen(*collate(ids, PAD_ID))
            ev = det.update(fb)
            if ev == "hold":
                pend.append((ids, ys, t_true))
            elif ev == "shift":
                pend.append((ids, ys, t_true))
                pf = det.take_pending()
                consolidate()
                i_shift.append(i - len(pend) + 1)
                buf = {"ids": [], "ys": [], "true": []}
                open_segment(pf)
                det.reset()
                for (pi, py, pt), f in zip(pend, pf):
                    det.update(f)
                    buf["ids"] += pi; buf["ys"] += py; buf["true"] += [pt]
                pend = []
            else:
                if isinstance(ev, tuple):                # false alarm: held batches rejoin the segment
                    det_events.append(("false_trigger", i))
                    for (pi, py, pt) in pend:
                        buf["ids"] += pi; buf["ys"] += py; buf["true"] += [pt]
                    pend = []
                buf["ids"] += ids; buf["ys"] += ys; buf["true"] += [t_true]
        if i in eval_at:
            evaluate_row(eval_at[i])
    for (pi, py, pt) in pend:                            # stream end: held batches join, last segment closes
        buf["ids"] += pi; buf["ys"] += py; buf["true"] += [pt]
    consolidate()
    evaluate_row(nT - 1)
    true_starts = [0] + [e + 1 for e in ends[:-1]]
    found = [0] + i_shift if detect else true_starts
    delays = [min((f - ts for f in found if f >= ts), default=None) for ts in true_starts[1:]]
    out = {"run_id": run_id, "variant": variant, "split": split, "rules": {}}
    for r in rules:
        M = R[r]
        fgt = [max(M[:nT - 1, j]) - M[nT - 1, j] for j in range(nT - 1)]
        out["rules"][r] = {"avg_acc": M[-1].mean() * 100, "plasticity": np.diag(M).mean() * 100,
                           "avg_forgetting": np.mean(fgt) * 100, "last": M[-1, -1] * 100, "acc_matrix": M.tolist()}
    fgt_tid = [max(R_tid[:nT - 1, j]) - R_tid[nT - 1, j] for j in range(nT - 1)]
    out.update({"acc_with_task_id": R_tid[-1].mean() * 100, "forgetting_with_task_id": float(np.mean(fgt_tid) * 100),
                "units_owned": own.n_owned(), "units_chosen": own.k_hist, "units_released": own.released,
                "n_segments": len(segs), "segment_starts": found, "true_starts": true_starts,
                "detection_delay": delays, "false_triggers": len(det_events),
                "false_alarms": max(0, len(found) - len(true_starts)), "log": log})
    del model, lm
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ============================================================================
# MAIN
# ============================================================================
def certified(r, rule):
    x = r["rules"][rule]
    return x["last"] >= CERT_ACC and x["avg_forgetting"] <= CERT_FGT


def holm(ps):
    o, n, adj, run = np.argsort(ps), len(ps), np.empty(len(ps)), 0.0
    for rank, j in enumerate(o):
        run = max(run, min(1.0, (n - rank) * ps[j])); adj[j] = run
    return adj


def main():
    global DATA, BASE_LM, PAD_ID
    from scipy.stats import ttest_1samp
    lm, tok = load_lm()
    PAD_ID = 0 if tok is None else tok.pad_token_id
    DATA = split_tasks(load_tasks(tok))
    BASE_LM = lm.to(device)
    for t, d in DATA.items():
        print(f"   {t}: {d['name']:22} train {len(d['train'][1])} / val {len(d['val'][1])} / test {len(d['test'][1])}")
    os.makedirs(SAVE_DIR, exist_ok=True)
    state = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {"choice": {}, "table": {}, "results": []}
    if state.get("test_stream") != "train+val":          # test runs from the 1,200-text stream are dropped;
        if state["results"]:                             # validation choices (train stream, val scoring) are kept
            print(f"   dropping {len(state['results'])} test runs made with the 1,200-text stream (choices kept)")
        state["results"], state["test_stream"] = [], "train+val"

    def save():
        json.dump(state, open(RES_PATH, "w"), indent=1, default=float)

    # ---- VALIDATION (seed offset 999): detector threshold, then routing rule
    if "detect_z" not in state["choice"]:
        print("\n🎛️  shift detector on the VALIDATION stream (no training; true boundaries only to score):")
        probe = SegModel(copy.deepcopy(BASE_LM).to(device), False)
        vstream, vends = make_stream(999)
        true_starts = [0] + [e + 1 for e in vends[:-1]]
        tab = {}
        for z in DETECT_Z_GRID:
            st_ = simulate_detection(probe, vstream, z)
            ok = len(st_) == len(true_starts) and all(a >= b for a, b in zip(st_, true_starts))
            delay = [s - b for s, b in zip(st_[1:], true_starts[1:])] if ok else None
            tab[str(z)] = {"starts": st_, "ok": ok, "delay": delay}
            print(f"   z={z:5.1f}: segment starts {st_} (true {true_starts})" + (f" ✅ delay {delay} batches" if ok else " ❌"))
        good = [z for z in DETECT_Z_GRID if tab[str(z)]["ok"]]
        # v2: the MIDDLE of the exact range (upper median), not its low edge: a false alarm costs a task's data
        state["choice"]["detect_z"] = good[len(good) // 2] if good else max(DETECT_Z_GRID)
        state["table"]["detect"] = tab
        print(f"   → DETECT_Z = {state['choice']['detect_z']}" + ("" if good else " (no value was exact: the largest)"))
        del probe
        save()
    z = state["choice"]["detect_z"]
    if "rule" not in state["choice"]:
        print(f"\n🎛️  routing rule on VALIDATION (variant 'stream', DETECT_Z {z}):")
        rv = run_variant(999, "stream", z, RULES, split="val")
        state["table"]["rule_val"] = {r: rv["rules"][r]["avg_acc"] for r in RULES}
        state["choice"]["rule"] = max(RULES, key=lambda r: rv["rules"][r]["avg_acc"])
        for r in RULES:
            print(f"   {r:11} val ACC {rv['rules'][r]['avg_acc']:6.2f}% | val FGT {rv['rules'][r]['avg_forgetting']:5.2f}%")
        print(f"   → rule {state['choice']['rule']}")
        save()
    rule = state["choice"]["rule"]
    print(f"\n   choices (validation): DETECT_Z {z} | rule {rule}")

    # ---- TEST: every variant, every seed
    for rid in range(N_RUNS):
        for v in VARIANTS:
            r = next((x for x in state["results"] if x["run_id"] == rid and x["variant"] == v), None)
            flags = "/".join(n for n, f in zip(("detect", "release", "adapt"), VARIANTS[v]) if f) or "boundaries given"
            print(f"\n▶ seed {SEED + rid} | {v} ({flags})" + (" (saved)" if r else ""))
            if r is None:
                t0 = time.time()
                r = run_variant(rid, v, z, [rule])
                r["seconds"] = round(time.time() - t0)
                state["results"].append(r)
                save()
            x = r["rules"][rule]
            print(f"   ACC {x['avg_acc']:.2f}% | PLAST {x['plasticity']:.2f}% | FGT {x['avg_forgetting']:.2f}% | last {x['last']:.2f}%"
                  f" | ACC w/ task ID {r['acc_with_task_id']:.2f}% (FGT {r['forgetting_with_task_id']:.2f}%)"
                  f" | units {r['units_owned']}/layer | segments {r['n_segments']} (delay {r['detection_delay']})")
            print(f"   TOPO-2026: last task {x['last']:.2f}% (>= {CERT_ACC:g}) | FGT {x['avg_forgetting']:.2f}% (<= {CERT_FGT:g}) "
                  + ("✅ CERTIFIED" if certified(r, rule) else "❌ NOT CERTIFIED"))

    # ---- SUMMARY
    res = state["results"]
    by = {v: sorted([r for r in res if r["variant"] == v and r["split"] == "test"], key=lambda r: r["run_id"]) for v in VARIANTS}
    g = lambda r, k: r["rules"][rule][k] if k in r["rules"][rule] else r[k]
    keys = [("avg_acc", "ACC"), ("plasticity", "PLAST"), ("avg_forgetting", "FGT"), ("last", "last"),
            ("acc_with_task_id", "ACC w/ID"), ("forgetting_with_task_id", "FGT w/ID"), ("units_owned", "units")]
    sd = lambda a: np.std(a, ddof=1) if len(a) > 1 else 0.0
    print("\n" + "=" * 80 + f"\n📊 2-TASK AG NEWS, TEST, no task ID (mean ± sd over seeds) | rule {rule} | DETECT_Z {z}\n" + "=" * 80)
    print("   variant        " + "".join(f"{lab:>15}" for _, lab in keys) + "  TOPO-2026 seeds")
    for v, rs in by.items():
        if rs:
            cells = "".join(f"{np.mean([g(r, k) for r in rs]):8.2f} ± {sd([g(r, k) for r in rs]):4.2f}" for k, _ in keys)
            print(f"   {v:15}{cells}  {sum(certified(r, rule) for r in rs)}/{len(rs)}    {len(rs)}")
    print(f"   reference, not paired: {PAPER_REF}")
    print("\n" + "=" * 80 + "\n📋 EVERY VARIANT, EVERY SEED\n" + "=" * 80)
    print("   seed variant           ACC     FGT    last  ACC w/ID  FGT w/ID  units  segs  delay  TOPO-2026")
    for rid in range(N_RUNS):
        for v, rs in by.items():
            r = next((x for x in rs if x["run_id"] == rid), None)
            if r:
                print(f"   {SEED + rid} {v:15} {g(r, 'avg_acc'):7.2f} {g(r, 'avg_forgetting'):7.2f} {g(r, 'last'):7.2f}"
                      f"  {r['acc_with_task_id']:8.2f}  {r['forgetting_with_task_id']:8.2f}  {r['units_owned']:5d}"
                      f"  {r['n_segments']:4d}  {str(r['detection_delay']):6} {'✅' if certified(r, rule) else '❌'}")
        print()
    base = by["oracle"]
    if len(base) >= 2:
        print("   paired t-tests (same seeds): variant − oracle | Holm over the variants, per metric")
        for k, lab in (("avg_acc", "ACC"), ("avg_forgetting", "FGT"), ("last", "last"), ("units_owned", "units")):
            rows, ps = [], []
            for v in [x for x in VARIANTS if x != "oracle"]:
                pr = [(a, b) for a in by[v] for b in base if a["run_id"] == b["run_id"]]
                if len(pr) < 2:
                    continue
                d = np.array([g(a, k) - g(b, k) for a, b in pr])
                p = float(ttest_1samp(d, 0).pvalue) if d.std() > 0 else (1.0 if d.mean() == 0 else 0.0)
                rows.append((v, d.mean(), int((d > 0).sum()), len(d), p)); ps.append(p)
            for (v, m, npos, n, p), h in zip(rows, holm(np.array(ps)) if ps else []):
                print(f"     {lab:5} {v:15}: mean {m:+7.2f} | > 0 in {npos}/{n} seeds | p = {p:.1e} | Holm p = {h:.1e}")
    print(f"\n   💾 {RES_PATH}")


if __name__ == "__main__":
    main()