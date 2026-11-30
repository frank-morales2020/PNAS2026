# ============================================================================
# TOPO-2026: SUTTON'S CONTINUAL LEARNING TEST, SCORED ON BOTH SIDES (text, long stream of binary tasks)
#   Dohare, Sutton et al. (2024) test PLASTICITY: on a long sequence of binary tasks, does accuracy on each
#   NEW task hold up? They do not test old tasks. This script scores both sides on the same stream:
#     plasticity  accuracy on the task just learned, against its position in the stream
#     stability   accuracy on all earlier tasks, at every position (with task ID; without it for our methods)
#     TOPO-2026   at each position: new-task accuracy >= 85 AND forgetting so far <= 10
#
#   STREAM: N_TASKS binary tasks, each a pair of classes from ONE dataset of the 126-class text pool
#   (the 13-task cache, text_cache/text_tasks_p4000_t1000.json), like Continual ImageNet's class pairs.
#   Datasets are visited in a shuffled cycle; a multi-class dataset gives a new pair each visit, a binary
#   dataset appears once. Classes need >= N_PER_CLASS pool texts and >= N_TEST_MIN test texts (Banking77
#   classes are too small and drop out). Each task: N_PER_CLASS texts per class (80 % train / 20 % val,
#   fixed) and up to N_TEST_PER_CLASS test texts per class. The task sequence changes with the seed;
#   every method of one seed sees the same sequence (paired).
#
#   METHODS (one head per task, all on the same frozen Qwen2.5-0.5B with per-unit MLP changes, last 4 blocks):
#     bp        plain backprop: every task trains ALL units' changes; nothing protected (Sutton's baseline)
#     cbp       continual backprop (Dohare et al. 2024): bp + each step a fraction CBP_RATE of mature units
#               with the lowest running contribution utility is reset to the pretrained unit (change -> 0)
#     gov_mask  ours, task boundaries given: each task owns fresh units chosen by CBP utility, then frozen
#     full      ours with Section 6.5's three parts: boundaries DETECTED from frozen features, unneeded units
#               released at storage, attention layers adapting under Gradient Projection Memory
#   Validation choices reused from the 2-task study (DETECT_Z re-chosen here on a validation stream, since
#   task lengths differ): routing rule fmaha_cal, release tolerance, GPM threshold, budget policy.
#
#   Output: per method, mean ± SD over seeds of final ACC/FGT with task ID, the plasticity curve (new-task
#   accuracy by position) and its slope, the stability curve, positions certified, units owned, GPM rank,
#   detection; task-free ACC/FGT for gov_mask and full at checkpoints; paired tests (Holm) of ours vs bp/cbp;
#   a two-panel figure (plasticity, stability). Resumable; finished runs print "(saved)".
#   HF token: Colab Secrets (HF_TOKEN) or the HF_TOKEN environment variable; never written in code.
#   Smoke test (CPU, tiny random model, synthetic data): TOPO_SMOKE=1 python topo_text_longstream.py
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
METHODS = ["bp", "cbp", "gov_mask", "full"]
if os.environ.get("TOPO_METHODS"):
    METHODS = [m.strip() for m in os.environ["TOPO_METHODS"].split(",") if m.strip()]
SEED, N_RUNS = 123, 5
N_TASKS = 30
N_PER_CLASS, N_TEST_PER_CLASS, N_TEST_MIN, VAL_FRACTION = 200, 100, 40, 0.2
SEG_VAL_FRACTION = 0.2
MAX_LEN, BATCH, EVAL_BATCH, STREAM_BATCH = 128, 16, 64, 16
MAX_EPOCHS, PATIENCE = 5, 2
LR_HEAD, LR_MASK = 1e-3, 1e-4
LR_SHARED, MOMENTUM_SHARED = 1e-3, 0.9
N_TRAIN_LAYERS = 4
UTIL_SAMPLE = 256
AUTO_K0, AUTO_K_STEP, AUTO_TOL_MIN, AUTO_Z, AUTO_K_RESERVE = 16, 4, 0.002, 1.0, 64
K_PROTO = 4
CBP_RATE, CBP_MATURITY, CBP_DECAY = 1e-4, 100, 0.99          # Dohare et al. (2024) defaults
DETECT_WARMUP, DETECT_CONSEC, DETECT_REFIT = 10, 2, 8         # a task is ~25 batches of 16
DETECT_REFIT_MAX = 24                                         # v3: the reference stops growing after ~1 task
DETECT_NULL_DRAWS = 200                                       # v3: random held-out batches for the null
DETECT_VERSION = 4                                            # results of other versions are dropped for "full"
SCORE_VERSION = 2       # v2: each task is scored by the segment that learned most of its batches (v1: a segment
                        # counted only for its majority task, so the minority task of a merged segment scored 0)
                                                              # v4: a recurrence must also carry the old labels
DETECT_Z_GRID = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0, 50.0, 100.0]
DETECT_TOL = 4                                                # a start found within 4 batches counts as a hit
REC_Z = 3.0
EVAL_LAG = 4
RELEASE_TOL = 0.005
GPM_THRESH, GPM_TOKENS = 0.97, 4096
ADAPT_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")
RULE = "fmaha_cal"                                            # 2-task validation choice, reused
TF_EVERY = 10                                                 # task-free evaluation every 10 tasks and at the end
CERT_ACC, CERT_FGT = 85.0, 10.0

try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")
SAVE_DIR, CACHE_DIR = "./topo_text_longstream", "./text_cache"
try:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE_DIR = "/content/drive/MyDrive/TOPO2026/topo_text_longstream"
    CACHE_DIR = "/content/drive/MyDrive/TOPO2026/text_cache"
except Exception:
    pass
if SMOKE:
    N_RUNS, N_TASKS, MAX_EPOCHS, N_PER_CLASS, N_TEST_PER_CLASS, N_TEST_MIN = 2, 8, 2, 120, 40, 20
    AUTO_K0, AUTO_K_RESERVE, UTIL_SAMPLE, GPM_TOKENS, TF_EVERY = 4, 4, 64, 512, 4
    DETECT_WARMUP = 4
    CBP_RATE, CBP_MATURITY = 1e-2, 5                          # smoke runs are too short for the real values
    SAVE_DIR = "./smoke_longstream"
RES_PATH = os.path.join(SAVE_DIR, "results.json")
CACHE_FILE = os.path.join(CACHE_DIR, "text_tasks_p4000_t1000.json")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
print("=" * 80)
print(f"🔬 SUTTON'S CONTINUAL LEARNING TEST, BOTH SIDES | {N_TASKS} binary text tasks | methods {', '.join(METHODS)}")
print(f"   device {device} | AMP {AMP} | model {MODEL_NAME if not SMOKE else 'SMOKE tiny'} | results {RES_PATH}")
print("=" * 80)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def autocast():
    return torch.autocast(device.type, dtype=AMP) if AMP else torch.autocast("cpu", enabled=False)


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
        self.after_step = None                      # CBP hook: called after every optimizer step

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
                if self.after_step:
                    self.after_step(opt)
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
        # v3: the statistic is the Mahalanobis length of the BATCH MEAN, T = n (xbar - mu)' P (xbar - mu),
        # not the mean of per-text distances. Averaging the vectors first removes per-text noise in every
        # direction, so a shift of the same size gives a ~4x larger z (v2 missed most of the 29 boundaries
        # in the 30-task stream and then absorbed every later task into one segment).
        # Null: T of random batches drawn from the held-out (odd) warm-up texts; z = (T - mean) / sd.
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(torch.cat(self.feats[0::2]).double().numpy())          # fit on even batches
        mu, P = torch.from_numpy(lw.location_).float(), torch.from_numpy(lw.precision_).float()
        held = torch.cat(self.feats[1::2])
        n = min(STREAM_BATCH, max(2, held.shape[0] // 2))
        g = torch.Generator().manual_seed(len(self.feats))
        null = torch.tensor([self._T(held[torch.randperm(held.shape[0], generator=g)[:n]], mu, P)
                             for _ in range(DETECT_NULL_DRAWS)])
        m = float(null.mean())
        self.cal = (m, max(float(null.std(unbiased=True)), 0.02 * m, 1e-6))
        lw = LedoitWolf().fit(torch.cat(self.feats).double().numpy())                # then refit on all
        self.mu, self.P = torch.from_numpy(lw.location_).float(), torch.from_numpy(lw.precision_).float()
        self.since = 0

    @staticmethod
    def _T(b, mu, P):
        x = b.mean(0) - mu
        return float(b.shape[0] * (x @ P @ x))

    def score(self, fb):
        return (self._T(fb, self.mu, self.P) - self.cal[0]) / self.cal[1]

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
        if self.since >= DETECT_REFIT and len(self.feats) <= DETECT_REFIT_MAX:   # v3: no endless widening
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
# DATA: class pools from the 13-task cache, a stream of binary tasks per seed
# ============================================================================
def load_pool(tok):
    """{dataset: {"name", "classes": [global ids], "train"/"val"/"test": {global id: token-id lists}}}."""
    rng0 = np.random.RandomState(SEED)
    if SMOKE:                                  # 5 synthetic datasets, each its own token range, a cue per class
        raw, out, off = [(2, "syn-bin-1"), (2, "syn-bin-2"), (4, "syn-4a"), (4, "syn-4b"), (3, "syn-3")], {}, 0
        for di, (k, name) in enumerate(raw):
            lo = 20 + di * 95
            cues = rng0.choice(np.arange(lo, lo + 95), size=k, replace=False)
            gen = lambda c, n: [(rng0.randint(lo, lo + 95, size=rng0.randint(8, 24)).tolist() + [int(cues[c])] * 3)
                                for _ in range(n)]
            d = {"name": name, "classes": [], "train": {}, "val": {}, "test": {}}
            for c in range(k):
                g, pool = off + c, gen(c, N_PER_CLASS)
                nv = int(VAL_FRACTION * len(pool))
                d["classes"].append(g); d["train"][g], d["val"][g] = pool[nv:], pool[:nv]
                d["test"][g] = gen(c, N_TEST_PER_CLASS)
            out[f"D{di}"], off = d, off + k
        return out
    raw = json.load(open(CACHE_FILE))
    out, off = {}, 0
    enc = lambda texts: tok(texts, truncation=True, max_length=MAX_LEN, add_special_tokens=False)["input_ids"]
    for t, d in raw.items():
        k = int(d["n_classes"])
        (ptx, py), (ttx, ty) = d["pool"], d["test"]
        e = {"name": d["name"], "classes": [], "train": {}, "val": {}, "test": {}}
        for c in range(k):
            pi = [i for i, y in enumerate(py) if y == c]
            ti = [i for i, y in enumerate(ty) if y == c]
            if len(pi) < N_PER_CLASS or len(ti) < N_TEST_MIN:
                continue
            pi = [pi[i] for i in np.random.RandomState(SEED + 7 * off + c).permutation(len(pi))[:N_PER_CLASS]]
            ti = ti[:N_TEST_PER_CLASS]
            ids = enc([ptx[i] for i in pi])
            nv = int(VAL_FRACTION * len(ids))
            g = off + c
            e["classes"].append(g); e["train"][g], e["val"][g] = ids[nv:], ids[:nv]
            e["test"][g] = enc([ttx[i] for i in ti])
        off += k
        if len(e["classes"]) >= 2:
            out[t] = e
    return out


def make_sequence(run_id):
    """N_TASKS (dataset, class pair) tasks: datasets in a shuffled cycle, never the same dataset twice in a row."""
    rng = np.random.RandomState(SEED + run_id + 31)
    pairs = {}
    for t, d in POOL.items():
        cl = d["classes"]
        pr = [(a, b) for i, a in enumerate(cl) for b in cl[i + 1:]]
        pairs[t] = [pr[i] for i in rng.permutation(len(pr))]
    seq, last = [], None
    while len(seq) < N_TASKS and any(pairs.values()):
        order = [t for t in rng.permutation(sorted(pairs)) if pairs[t]]
        if order and order[0] == last and len(order) > 1:
            order = order[1:] + order[:1]
        for t in order:
            if len(seq) >= N_TASKS:
                break
            if t == last and len(order) > 1:
                continue
            seq.append((t, pairs[t].pop(0))); last = t
    return seq


def task_data(seq):
    out = []
    for t, (a, b) in seq:
        d = POOL[t]
        part = lambda key: ([x for c in (a, b) for x in d[key][c]], [c for c in (a, b) for _ in d[key][c]])
        out.append({"name": f"{d['name'][:22]} {a}/{b}", "dataset": t, "classes": [a, b],
                    "train": part("train"), "val": part("val"), "test": part("test")})
    return out


def make_stream(tasks, run_id, split):
    """One stream of labelled batches; the true task index is kept ONLY for evaluation bookkeeping.
    Test runs stream train + val texts of each task (the learner splits its own segment 80/20);
    validation runs stream the train texts and are scored on the val texts."""
    rng = np.random.RandomState(SEED + run_id + 77)
    stream, ends = [], []
    for k, d in enumerate(tasks):
        ids, ys = d["train"]
        if split == "test":
            ids, ys = ids + d["val"][0], ys + d["val"][1]
        perm = rng.permutation(len(ys))
        for b in range(0, len(perm), STREAM_BATCH):
            j = perm[b:b + STREAM_BATCH]
            stream.append(([ids[i] for i in j], [ys[i] for i in j], k))
        ends.append(len(stream) - 1)
    return stream, ends


# ============================================================================
# CONTINUAL BACKPROP (Dohare et al. 2024) on the per-unit changes
# ============================================================================
class CBP:
    """Running contribution utility u = decay*u + (1-decay)*|h|*sum|w_out|; each step, CBP_RATE of the mature
    units (age > CBP_MATURITY steps) with the lowest u are reset to the pretrained unit (change -> 0, Adam
    state of those entries -> 0, age and utility -> 0). |h| is averaged over all token positions."""
    def __init__(self, model):
        self.model = model
        I = model.mm[model.layer_ids[0]].Wg.shape[0]
        self.u = {li: torch.zeros(I, device=device) for li in model.layer_ids}
        self.age = {li: torch.zeros(I, device=device) for li in model.layer_ids}
        self.acc = {li: 0.0 for li in model.layer_ids}
        self.h, self.replaced = {}, 0
        for li, mm in model.mm.items():
            mm.rec = self._rec(li)

    def _rec(self, li):
        def rec(h):
            if torch.is_grad_enabled():
                self.h[li] = h.detach().float().abs().mean(dim=tuple(range(h.dim() - 1)))
        return rec

    @torch.no_grad()
    def step(self, opt):
        for li, mm in self.model.mm.items():
            if li not in self.h:
                continue
            Wd = mm.Wd + mm.dd
            self.u[li] = CBP_DECAY * self.u[li] + (1 - CBP_DECAY) * self.h[li] * Wd.abs().sum(0).float()
            self.age[li] += 1
            elig = (self.age[li] > CBP_MATURITY).nonzero().flatten()
            self.acc[li] += CBP_RATE * len(elig)
            n = min(int(self.acc[li]), len(elig))
            if n <= 0:
                continue
            self.acc[li] -= n
            idx = elig[torch.argsort(self.u[li][elig])[:n]]
            mm.dg[idx] = 0.0; mm.du[idx] = 0.0; mm.dd[:, idx] = 0.0
            for p, rows in ((mm.dg, True), (mm.du, True), (mm.dd, False)):
                st = opt.state.get(p, {})
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in st:
                        if rows:
                            st[key][idx] = 0.0
                        else:
                            st[key][:, idx] = 0.0
            self.u[li][idx] = 0.0; self.age[li][idx] = 0.0
            self.replaced += n
        self.h = {}


# ============================================================================
# ONE RUN OF ONE METHOD ON ONE STREAM
# ============================================================================
def curves(R):
    """Per position k: new-task accuracy, stability (mean on earlier tasks), forgetting so far, certified."""
    n = R.shape[0]
    diag = [R[k, k] * 100 for k in range(n)]
    stab = [float(np.mean(R[k, :k]) * 100) if k else None for k in range(n)]
    fgt = [float(np.mean([R[j:k + 1, j].max() - R[k, j] for j in range(k)]) * 100) if k else 0.0 for k in range(n)]
    cert = [diag[k] >= CERT_ACC and fgt[k] <= CERT_FGT for k in range(n)]
    return diag, stab, fgt, cert


def run_method(run_id, method, z, split="test", verbose=True):
    gov, detect = method in ("gov_mask", "full"), method == "full"
    release = adapt = method == "full"
    set_seed(SEED + run_id)
    rng = np.random.RandomState(SEED + run_id)
    seq = make_sequence(run_id)
    tasks = task_data(seq)
    nT = len(tasks)
    lm = copy.deepcopy(BASE_LM).to(device)
    lm.requires_grad_(False)
    model = SegModel(lm, adapt)
    own = Owner(model)
    cbp = CBP(model) if method == "cbp" else None
    if cbp:
        own.after_step = cbp.step
    ones = {li: torch.ones(model.mm[li].Wg.shape[0], device=device) for li in model.layer_ids}
    stream, ends = make_stream(tasks, run_id, split)
    R_tid, R_tf, tf_rows = np.zeros((nT, nT)), np.zeros((nT, nT)), []
    stats, segs, seg_tc, log = {}, [], {}, {"segments": []}
    buf, pend, det = {"ids": [], "ys": [], "true": []}, [], Detector(z)
    state = {"recurring": None, "next_s": 0}
    lag = EVAL_LAG if detect else 0
    eval_at = {e + lag: k for k, e in enumerate(ends[:-1])}
    units_at, gpm_at, t_run = [], [], time.time()

    def consolidate():
        if not buf["ys"]:
            return
        tc = {t: buf["true"].count(t) for t in sorted(set(buf["true"]))}
        if state["recurring"] is not None:
            log["segments"].append({"recurrence_of": state["recurring"], "true_batches": tc})
            for t, c in tc.items():                      # the old segment answers for these batches
                seg_tc[state["recurring"]][t] = seg_tc[state["recurring"]].get(t, 0) + c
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
        if gov:
            v, trials = own.learn(s, d, rng)
            r_rel, v_rel = own.release(s, d, v) if release else (0, v)
            ranks = gpm_update(model, s, d["train"][0])
            stats[s] = seg_stats(model, d, s)
            rec = {"units": own.k_hist[-1], "released": r_rel, "val": v_rel * 100, "trials": trials, "gpm_rank": ranks}
        else:
            model.masks[s] = ones
            v = own._train(s, d, rng)
            rec = {"val": v * 100, "replaced_total": cbp.replaced if cbp else 0}
        segs.append(s)
        seg_tc[s] = dict(tc)
        rec.update({"segment": s, "true_batches": tc, "seconds": round(time.time() - t0)})
        log["segments"].append(rec)

    def open_segment(new_batches, new_labels):
        # v4: a returning task must look like an old segment AND carry that segment's labels. Inputs alone
        # are not enough: a new class pair from a dataset already seen (or a similar domain, e.g. Subjectivity
        # after IMDB) has familiar inputs but new labels, and v3 merged such tasks into the old segment
        # without learning them (new-task accuracy 0 at ~half the positions).
        state["recurring"] = None
        labs = set(new_labels)
        if segs and new_batches:
            fb, key = torch.cat(new_batches), RULE.replace("_cal", "")
            zs = {}
            for s in segs:
                if not labs <= set(model.seg_classes[s]):
                    continue
                m, sd_ = stats[s]["cal"][key]
                zs[s] = (float(_raw(fb, stats[s])[key].mean()) - m) / (sd_ / np.sqrt(fb.shape[0]))
            best = min(zs, key=zs.get) if zs else None
            if best is not None and zs[best] <= REC_Z:
                state["recurring"] = best

    def evaluate_row(k):
        for j in range(k + 1):
            ids, ys = tasks[j][split]
            sm = [s for s in segs if seg_tc[s].get(j, 0) > 0]   # task ID j -> the segment holding most of j's batches
            R_tid[k, j] = seg_acc(model, ids, ys, max(sm, key=lambda s: seg_tc[s][j])) if sm else 0.0
        if gov and ((k + 1) % TF_EVERY == 0 or k == nT - 1):
            for j in range(k + 1):
                ids, ys = tasks[j][split]
                p, _ = predict(model, ids, segs, stats, [RULE])[RULE]
                R_tf[k, j] = (p == np.array(ys)).mean()
            tf_rows.append(k)
        units_at.append(own.n_owned() if gov else None)
        ranks = [int(a.U.shape[1]) for a in model.al if a.U is not None]
        gpm_at.append(float(np.mean(ranks)) if ranks else None)
        if verbose:
            stab = np.mean(R_tid[k, :k]) * 100 if k else float("nan")
            print(f"      task {k + 1:2d}/{nT} {tasks[k]['name']:30} new {R_tid[k, k] * 100:6.2f}% | earlier {stab:6.2f}%"
                  + (f" | no task ID {R_tf[k, :k + 1].mean() * 100:6.2f}%" if tf_rows and tf_rows[-1] == k else "")
                  + (f" | units {units_at[-1]}/layer" if gov else f" | replaced {cbp.replaced}" if cbp else "")
                  + (f" | GPM {gpm_at[-1]:.0f}" if gpm_at[-1] else "") + f" | {time.time() - t_run:.0f}s")

    i_shift, false_trig = [], 0
    end_set = set(ends)
    for i, (ids, ys, t_true) in enumerate(stream):
        if not detect:                                   # boundaries given: the task is learned at its end
            buf["ids"] += ids; buf["ys"] += ys; buf["true"] += [t_true]
            if i in end_set:
                consolidate(); buf = {"ids": [], "ys": [], "true": []}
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
                open_segment(pf, [y for (_, py, _) in pend for y in py])
                det.reset()
                for (pi, py, pt), f in zip(pend, pf):
                    det.update(f)
                    buf["ids"] += pi; buf["ys"] += py; buf["true"] += [pt]
                pend = []
            else:
                if isinstance(ev, tuple):
                    false_trig += 1
                    for (pi, py, pt) in pend:
                        buf["ids"] += pi; buf["ys"] += py; buf["true"] += [pt]
                    pend = []
                buf["ids"] += ids; buf["ys"] += ys; buf["true"] += [t_true]
        if i in eval_at:
            evaluate_row(eval_at[i])
    for (pi, py, pt) in pend:
        buf["ids"] += pi; buf["ys"] += py; buf["true"] += [pt]
    consolidate()
    evaluate_row(nT - 1)

    diag, stab, fgt, cert = curves(R_tid)
    true_starts = [0] + [e + 1 for e in ends[:-1]]
    found = [0] + i_shift if detect else true_starts
    hits = sum(any(0 <= f - ts <= DETECT_TOL for f in found) for ts in true_starts[1:])
    out = {"run_id": run_id, "method": method, "split": split, "sequence": [[t, list(p)] for t, p in seq],
           "task_names": [d["name"] for d in tasks],
           "acc_tid": R_tid[-1].mean() * 100, "fgt_tid": fgt[-1], "new_task": diag, "earlier": stab,
           "fgt_curve": fgt, "certified": cert, "n_certified": int(sum(cert)),
           "plast_first10": float(np.mean(diag[:10])), "plast_last10": float(np.mean(diag[-10:])),
           "plast_slope10": float(np.polyfit(np.arange(nT), diag, 1)[0] * 10), "acc_matrix_tid": R_tid.tolist(),
           "units_curve": units_at, "gpm_curve": gpm_at, "units_owned": own.n_owned() if gov else None,
           "cbp_replaced": cbp.replaced if cbp else None, "n_segments": len(segs),
           "boundaries_hit": hits, "boundaries_true": len(true_starts) - 1,
           "false_alarms": max(0, len(found) - 1 - hits), "false_triggers": false_trig, "log": log,
           "seconds": round(time.time() - t_run)}
    if gov:
        last = tf_rows[-1]
        out.update({"acc_tf": R_tf[last, :last + 1].mean() * 100, "tf_rows": tf_rows, "acc_matrix_tf": R_tf.tolist(),
                    "fgt_tf": float(np.mean([max(R_tf[i, j] for i in tf_rows if i >= j) - R_tf[last, j]
                                             for j in range(last)]) * 100)})
    del model, lm
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def choose_z():
    """DETECT_Z on a VALIDATION stream (seed offset 999, train texts): boundaries hit minus false alarms;
    the middle of the best values."""
    probe = SegModel(copy.deepcopy(BASE_LM).to(device), False)
    tasks = task_data(make_sequence(999))
    stream, ends = make_stream(tasks, 999, "test")     # same batches per task as the test stream (pool texts only)
    true_starts = [0] + [e + 1 for e in ends[:-1]]
    tab = {}
    for z in DETECT_Z_GRID:
        st_ = simulate_detection(probe, stream, z)
        hits = sum(any(0 <= f - ts <= DETECT_TOL for f in st_) for ts in true_starts[1:])
        fa = len(st_) - 1 - hits
        tab[str(z)] = {"hits": hits, "false_alarms": fa, "score": hits - fa}
        print(f"   z={z:5.1f}: boundaries found {hits}/{len(true_starts) - 1} | false alarms {fa}")
    best = max(v["score"] for v in tab.values())
    good = [z for z in DETECT_Z_GRID if tab[str(z)]["score"] == best]
    if len(good) == 1:
        print(f"   ⚠️  only z = {good[0]} reaches the best score; the choice has no margin")
    del probe
    return good[len(good) // 2], tab


# ============================================================================
# MAIN
# ============================================================================
def holm(ps):
    o, n, adj, run = np.argsort(ps), len(ps), np.empty(len(ps)), 0.0
    for rank, j in enumerate(o):
        run = max(run, min(1.0, (n - rank) * ps[j])); adj[j] = run
    return adj


def plot(by, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    col = {"bp": "#E69F00", "cbp": "#56B4E9", "gov_mask": "#009E73", "full": "#CC79A7"}   # Okabe-Ito
    lab = {"bp": "plain backprop", "cbp": "CBP", "gov_mask": "gov_mask (ours)", "full": "full (ours)"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for m, rs in by.items():
        if not rs:
            continue
        n = len(rs[0]["new_task"])
        x = np.arange(1, n + 1)
        a = np.array([r["new_task"] for r in rs])
        b = np.array([[np.nan if v is None else v for v in r["earlier"]] for r in rs])
        for axi, arr in ((ax[0], a), (ax[1], b)):
            mu = np.nanmean(arr, 0)
            axi.plot(x, mu, color=col.get(m), lw=2, label=lab.get(m, m))
            if len(rs) > 1:
                sd = np.nanstd(arr, 0, ddof=1)
                axi.fill_between(x, mu - sd, mu + sd, color=col.get(m), alpha=0.15, lw=0)
    ax[0].set_title("Plasticity: accuracy on the task just learned")
    ax[1].set_title("Stability: mean accuracy on earlier tasks (task ID)")
    for axi in ax:
        axi.set_xlabel("task position in the stream"); axi.grid(alpha=0.3); axi.axhline(CERT_ACC, color="0.5", lw=1, ls="--")
    ax[0].set_ylabel("balanced accuracy (%)"); ax[1].legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def main():
    global POOL, BASE_LM, PAD_ID
    from scipy.stats import ttest_1samp
    lm, tok = load_lm()
    PAD_ID = 0 if tok is None else tok.pad_token_id
    POOL = load_pool(tok)
    BASE_LM = lm.to(device)
    n_cls = sum(len(d["classes"]) for d in POOL.values())
    print(f"   pool: {len(POOL)} datasets, {n_cls} classes with >= {N_PER_CLASS} pool / {N_TEST_MIN} test texts")
    for t, d in POOL.items():
        print(f"     {t}: {d['name'][:32]:32} {len(d['classes']):3d} classes")
    os.makedirs(SAVE_DIR, exist_ok=True)
    state = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {"choice": {}, "table": {}, "results": []}

    def save():
        json.dump(state, open(RES_PATH, "w"), default=float)

    if state["choice"].get("detector") != DETECT_VERSION:          # new detector version: re-choose z, rerun "full"
        n_old = sum(r["method"] == "full" for r in state["results"])
        state["choice"].pop("detect_z", None)
        state["results"] = [r for r in state["results"] if r["method"] != "full"]
        state["choice"]["detector"] = DETECT_VERSION
        if n_old:
            print(f"   dropped {n_old} 'full' run(s) from an older detector")
        save()
    if state["choice"].get("score") != SCORE_VERSION:              # new scoring: rerun "full" only (z is kept)
        n_old = sum(r["method"] == "full" for r in state["results"])
        state["results"] = [r for r in state["results"] if r["method"] != "full"]
        state["choice"]["score"] = SCORE_VERSION
        if n_old:
            print(f"   dropped {n_old} 'full' run(s) scored the old way (DETECT_Z {state['choice'].get('detect_z')} kept)")
        save()
    if "full" in METHODS and "detect_z" not in state["choice"]:
        print("\n🎛️  shift detector on a VALIDATION stream (seed offset 999; no training):")
        state["choice"]["detect_z"], state["table"]["detect"] = choose_z()
        print(f"   → DETECT_Z = {state['choice']['detect_z']}")
        save()
    z = state["choice"].get("detect_z", 6.0)
    print(f"\n   choices: DETECT_Z {z} | rule {RULE} (2-task validation) | CBP rate {CBP_RATE:g}, maturity {CBP_MATURITY}")

    for rid in range(N_RUNS):
        seq = make_sequence(rid)
        print(f"\n▶ seed {SEED + rid} | {len(seq)} tasks: " + ", ".join(f"{t}:{a}/{b}" for t, (a, b) in seq))
        for m in METHODS:
            r = next((x for x in state["results"] if x["run_id"] == rid and x["method"] == m), None)
            print(f"\n   {m}" + (" (saved)" if r else ""))
            if r is None:
                r = run_method(rid, m, z)
                state["results"].append(r)
                save()
            print(f"   → ACC w/ task ID {r['acc_tid']:.2f}% | FGT w/ task ID {r['fgt_tid']:.2f}% | new task: first 10 "
                  f"{r['plast_first10']:.2f}%, last 10 {r['plast_last10']:.2f}% (slope {r['plast_slope10']:+.2f}/10 tasks)"
                  f" | certified at {r['n_certified']}/{len(r['certified'])} positions"
                  + (f" | no task ID: ACC {r['acc_tf']:.2f}% FGT {r['fgt_tf']:.2f}%" if "acc_tf" in r else "")
                  + (f" | units {r['units_owned']}/layer" if r["units_owned"] is not None else "")
                  + (f" | boundaries {r['boundaries_hit']}/{r['boundaries_true']}, false alarms {r['false_alarms']}"
                     if m == "full" else "") + f" | {r['seconds']}s")

    by = {m: sorted([r for r in state["results"] if r["method"] == m], key=lambda r: r["run_id"]) for m in METHODS}
    sd = lambda a: np.std(a, ddof=1) if len(a) > 1 else 0.0
    ms = lambda rs, k: (f"{np.mean([r[k] for r in rs]):7.2f} ± {sd([r[k] for r in rs]):5.2f}"
                        if rs and all(r.get(k) is not None for r in rs) else f"{'—':>15}")
    print("\n" + "=" * 80 + f"\n📊 BOTH SIDES, {N_TASKS} TASKS (test, mean ± sd over seeds)\n" + "=" * 80)
    keys = [("acc_tid", "ACC w/ID"), ("fgt_tid", "FGT w/ID"), ("plast_first10", "new 1-10"), ("plast_last10", "new last10"),
            ("plast_slope10", "slope/10"), ("n_certified", "cert pos"), ("acc_tf", "ACC no ID"), ("fgt_tf", "FGT no ID"),
            ("units_owned", "units")]
    print("   method   " + "".join(f"{lab:>17}" for _, lab in keys) + "  seeds")
    for m, rs in by.items():
        print(f"   {m:9}" + "".join(f"{ms(rs, k):>17}" for k, _ in keys) + f"  {len(rs)}")
    print("\n   curves (mean over seeds): new-task accuracy | mean accuracy on earlier tasks, by position")
    n = N_TASKS
    pos = sorted(set([0] + list(range(4, n, 5)) + [n - 1]))
    print("   position " + "".join(f"{p + 1:>14}" for p in pos))
    for m, rs in by.items():
        if rs and all(len(r["new_task"]) == n for r in rs):
            print(f"   {m:9}" + "".join(f"{np.mean([r['new_task'][p] for r in rs]):6.1f} | "
                                     + (f"{np.mean([r['earlier'][p] for r in rs]):5.1f}" if p else "   — ") for p in pos))
    ours = [m for m in ("gov_mask", "full") if by.get(m)]
    base = [m for m in ("bp", "cbp") if by.get(m)]
    if ours and base:
        print("\n   paired t-tests (same seeds, same streams): ours − baseline | Holm per metric")
        for k, lab in (("acc_tid", "ACC w/ID"), ("fgt_tid", "FGT w/ID"), ("plast_last10", "new last10"),
                       ("n_certified", "cert pos")):
            rows, ps = [], []
            for a in ours:
                for b in base:
                    pr = [(x, y) for x in by[a] for y in by[b] if x["run_id"] == y["run_id"]]
                    if len(pr) < 2:
                        continue
                    d = np.array([x[k] - y[k] for x, y in pr], dtype=float)
                    p = float(ttest_1samp(d, 0).pvalue) if d.std() > 0 else (1.0 if d.mean() == 0 else 0.0)
                    rows.append((f"{a} − {b}", d.mean(), int((d > 0).sum()), len(d), p)); ps.append(p)
            for (nm, mu, npos, nn, p), h in zip(rows, holm(np.array(ps)) if ps else []):
                print(f"     {lab:10} {nm:16}: mean {mu:+7.2f} | > 0 in {npos}/{nn} seeds | p = {p:.1e} | Holm p = {h:.1e}")
    fig = plot(by, os.path.join(SAVE_DIR, "plasticity_stability.png"))
    if fig:
        print(f"\n   📈 {fig}")
    print(f"   💾 {RES_PATH}")


if __name__ == "__main__":
    main()
