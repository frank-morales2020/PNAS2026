# ============================================================================
# TOPO-2026: SPLIT CIFAR-100, TASK-FREE (class-incremental, NO task ID at test time)
#   Frozen Gemma-4-E4B features (frankmorales2020/gemma-4-e4b-unesco-optimized, hidden state 24,
#   prompt "Describe this image.", mean-pooled; the SAME feature cache as topo_stl10_packnet_clnp.py:
#   feature_cache/cifar100_{train,test}_hs24.pt). 100 classes shuffled with seed 123 -> 10 tasks x 10 classes,
#   learned one after another. Global labels 0..99; at test time every image is classified among ALL classes
#   seen so far, with no task ID. Training split: 80 % train / 20 % validation per class (stratified).
#
#   Every method: frozen features -> residual adapter x + up(GELU(down(LN x))) of ADAPTER_DIM units -> head.
#     bp        plain fine-tuning, one shared 100-way head (unseen classes masked)
#     ewc       Elastic Weight Consolidation (online, diagonal Fisher)          λ on validation
#     si        Synaptic Intelligence                                            λ on validation
#     replay    REPLAY_PER_TASK stored features per finished task, one softmax over all seen classes
#     hope_cms  HOPE-like Continuum Memory System (after Behrouz et al. 2025): the adapter is a chain of
#               CMS_LEVELS MLP blocks (same total width); block l updated every C^l steps with accumulated
#               gradients; C on validation. NOT the full HOPE architecture (no official code exists).
#     fecam     FeCAM (Goswami et al., NeurIPS 2023): no training; per class the prototype (mean) and covariance
#               of the frozen features, shrunk (γ1, γ2) and normalized to unit diagonal; prediction = smallest
#               Mahalanobis distance over all seen classes. Tukey's power transform is off: the Gemma features are
#               mean-pooled hidden states (negative values), standardized like every other method's input.
#     gov_mask_tf5  each task owns adapter units chosen by CBP contribution utility (Dohare et al. 2024),
#               budget = best validation accuracy, at most an equal share of the free units; owned units frozen
#               (forgetting with task ID = 0); a 10-way head per task. No task ID at test: each task keeps only
#               summary statistics of its own training features (class means / k-means prototypes + Ledoit-Wolf
#               shrunk covariance, in its own and in the frozen feature space; no images); scores z-scored by each
#               task's validation statistics (fmristat lineage: Worsley et al. 2002); routing rule chosen on
#               validation; the chosen task's head gives the class.
#   bp/ewc/si use the labels trick (loss over the current task's classes; the STL-10/CIFAR validation choice);
#   replay does not (standard experience replay).
#
#   VALIDATION (seed offset 999, never test): EWC/SI λ, CMS C, gov_mask_tf5 budgets and routing rule.
#   Metrics (test, all seen classes): ACC = mean final acc over tasks | PLAST = acc right after learning |
#   FGT = mean over tasks 1..9 of (max earlier - final) | ACC with task ID = reference | last = last task acc.
#   TOPO-2026 certification per seed: last task's accuracy >= 85 % AND FGT <= 10 %.
#   Summary: mean ± sd over 5 seeds (123-127), every method every seed, paired t-tests + Holm, routing confusions.
#   Routing v3 (ROUTING_VERSION 3), on top of v2, all chosen on VALIDATION:
#     * FeCAM shrinkage γ (γ1 = γ2) from a grid, chosen by FeCAM's validation accuracy; the FeCAM baseline AND
#       gov_mask_tf5's per-class distance (ffecam) use the same γ (fair: same distance for both).
#     * decision after routing: the K most familiar tasks (K = 1, 2, 3) stay candidates; each of their classes is
#       scored  −FeCAM distance²/2 + w · log p(class | its task's head);  w = "head": the head alone (v2: K = 1).
#       K = 10, w = 0 would be FeCAM itself. Rule, K and w are chosen together on validation.
#   Routing v2 (ROUTING_VERSION 2): per-class distances on the frozen features join the candidate rules (FeCAM-style
#   per-class covariance, per-class Gaussian likelihood, probabilistic PCA, soft log-sum-exp, L2-normalized); the
#   rule is still chosen on validation. A results.json from v1 keeps every other method; gov_mask_tf5 is redone.
#   HF: the gov_mask_tf5 model of seed 123 is exported (model.safetensors + loader + model card), reloaded from raw
#   features with the shipped loader and checked against the run, then uploaded (public) to HF_REPO_ID; the model
#   card gets the 5-seed table at the end of every run. Seed 123 already saved without export -> retrained once.
#   FEATURE VIEWS (higher ACC for every method needs better frozen features; the routing is already near FeCAM):
#     step 1  TOPO_EXTRACT=1 python topo_cifar100_taskfree_v3.py   one Gemma pass caches every view (all-token,
#             image-token, last-token pooling of layers 0/12/18/24/30/last, vision-encoder output), then FeCAM
#             (no training) on each view, γ chosen on validation; table + best view printed; exits.
#     step 2  TOPO_VIEW=<best> python topo_cifar100_taskfree_v3.py   full run (all methods, 5 seeds) on that view:
#             own results folder topo_cifar100_taskfree_<view> and HF repo ...-10tasks-<view>. Default hs24 = the
#             runs so far (same folder, same repo). Mid-layer view for "mmaha" rules: TOPO_MID (default hs12img
#             for image-token views, else hs12), used if cached.
#   Resumable (results.json). Colab: Drive. Lambda: ./TOPO2026 (copy feature_cache/cifar100_*_hs24.pt there),
#   or set TOPO_DIR. HF token (only if the features must be extracted): Colab Secrets HF_TOKEN, or
#   `export HF_TOKEN=...` in the terminal.
# ============================================================================
import os, json, copy, time, random, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("TOPO_SMOKE") == "1"   # synthetic features: code test only
METHODS = ["bp", "ewc", "si", "replay", "hope_cms", "fecam", "gov_mask_tf5"]
FECAM_GAMMA = (1.0, 1.0)                      # FeCAM covariance shrinkage (γ1 diagonal, γ2 off-diagonal; paper default)
SEED, N_RUNS, N_TASKS = 123, 5, 10
user_or_name = "frankmorales2020"
MODEL_NAME = f"{user_or_name}/gemma-4-e4b-unesco-optimized"
FEATURE_VIEW = os.environ.get("TOPO_VIEW", "hs24")       # hs24 = the earlier runs (mean over all tokens); see VIEW_SRC
MID_VIEW = os.environ.get("TOPO_MID") or ("hs12" if FEATURE_VIEW == "hs24" else
                                          "hs12img" if "img" in FEATURE_VIEW else "hs12")
EXTRACT_MID = False                           # True = also extract MID_VIEW if missing (GPU time); False = use it
                                              # for the "mmaha" routing rules only if already cached
EXTRACT_MODE = os.environ.get("TOPO_EXTRACT") == "1"     # cache every view in one Gemma pass + FeCAM probe, then exit
EXTRACT_VIEWS = os.environ.get("TOPO_VIEWS", "hs12,hs24,hsL,hs12img,hs18img,hs24img,hs30img,hsLimg,hs0img,"
                               "hs24last,hsLlast,vis").split(",")
PROBE_EXTRA = [v for v in os.environ.get("TOPO_PROBE_EXTRA", "").split(",") if v]   # e.g. "hs24img+vis"
PROBE_GAMMAS = [0.5, 1.0, 2.0, 4.0]
PROMPT, EXTRACT_BATCH = "Describe this image.", 16
VAL_FRACTION = 0.2
ADAPTER_DIM = 2048                            # same width for every method
TRAIN_BATCH, EVAL_BATCH, MAX_EPOCHS, PATIENCE = 64, 4096, 20, 3
LR_ADAPTER, LR_HEAD, WEIGHT_DECAY = 1e-3, 1e-3, 1e-4
LABELS_TRICK = True
LAMBDA_GRID = [0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]    # EWC, SI (STL-10 grid)
CMS_PERIODS, CMS_LEVELS = [2, 4, 8], 4                  # HOPE-like C; 4 levels: every 1, C, C², C³ steps
FIXED_CHOICES = {}                            # e.g. {"ewc": 100.0} to skip a grid
EWC_FISHER_SAMPLES, SI_XI, REPLAY_PER_TASK = 1024, 0.1, 200
AUTO_K0, AUTO_K_STEP, AUTO_K_RESERVE = 16, 4, 16        # budgets 16, 64, 256, ... up to an equal share
K_PROTO = 4
TF5_RULES = ["maha_cal", "rmaha_cal", "maha_cal+msp", "rmaha_cal+msp", "fmaha", "fmaha_cal", "fmaha_cal+maha_cal",
             "fproto", "fproto_cal", "fproto_cal+fmaha_cal", "fproto_cal+maha_cal"]
# Routing v2 (CIFAR-100): distances that model each CLASS, not only each task, on the frozen features
#   ffecam  per-class shrunk + normalized covariance (FeCAM distance), nearest class of the task
#   fqda    per-class Ledoit-Wolf Gaussian: Mahalanobis² + log-determinant (likelihood), nearest class
#   fppca   probabilistic PCA (PPCA_DIM components of the task's within-class scatter + isotropic residual)
#   flse    soft: −log Σ_c exp(−d_c²/2) over the task's classes (shared covariance), not only the nearest
#   fcos    L2-normalized features (direction only), shared covariance, nearest class
ROUTING_VERSION = 3
FECAM_GAMMA_GRID = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]          # γ1 = γ2 = γ
TOPK_GRID = [1, 2, 3]
FUSE_W_GRID = ["head", 0.0, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0]
PPCA_DIM = 256
TF5_RULES += ["ffecam", "ffecam_cal", "ffecam_cal+maha_cal", "ffecam_cal+fproto_cal", "fqda", "fqda_cal",
              "fqda_cal+maha_cal", "fppca", "fppca_cal", "fppca_cal+maha_cal", "flse_cal", "flse_cal+maha_cal",
              "fcos_cal", "fcos_cal+maha_cal"]
MID_RULES = ["mmaha", "mmaha_cal", "mmaha_cal+fmaha_cal", "mmaha_cal+maha_cal"]     # added if mid features exist
CERT_ACC, CERT_FGT = 85.0, 10.0

try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")
ROOT = os.environ.get("TOPO_DIR", "./TOPO2026")
try:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive/TOPO2026"
except Exception:
    pass
CACHE_DIR = os.path.join(ROOT, "feature_cache")
SAVE_DIR = os.path.join(ROOT, "topo_cifar100_taskfree" + ("" if FEATURE_VIEW == "hs24" else f"_{FEATURE_VIEW.replace('+', '_')}"))
if SMOKE:
    N_RUNS, MAX_EPOCHS, ADAPTER_DIM, AUTO_K0, AUTO_K_RESERVE, REPLAY_PER_TASK = 2, 2, 64, 4, 2, 20
    LAMBDA_GRID, CMS_PERIODS, EWC_FISHER_SAMPLES = [1.0, 100.0], [2], 64
    SAVE_DIR = "./smoke_cifar100_taskfree"
RES_PATH = os.path.join(SAVE_DIR, "results.json")
# Hugging Face export of the gov_mask_tf5 model of one seed (owned units, heads, routing statistics, feature
# standardization, loader, README); reloaded and checked against the run before upload; README refreshed with
# the 5-seed table at the end of every run.
EXPORT, EXPORT_RUN, HF_PRIVATE = True, 0, False          # EXPORT_RUN 0 = seed 123
HF_REPO_ID = None if SMOKE else f"{user_or_name}/TOPO2026-gov_mask_tf5-taskfree-CIFAR100-10tasks" + (
    "" if FEATURE_VIEW == "hs24" else f"-{FEATURE_VIEW.replace('+', '-')}")
EXPORT_DIR = os.path.join(SAVE_DIR, "gov_mask_tf5_export")
EXPORT_TOL_PTS = 0.5                                     # max per-task test difference (points), reload vs run
NORM = {}                                                # feature standardization (training split), for the export

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 80)
print(f"🔬 SPLIT CIFAR-100 TASK-FREE (no task ID, all seen classes) | {', '.join(METHODS)}")
print(f"   device {device} | features {MODEL_NAME if not SMOKE else 'SMOKE synthetic'} view {FEATURE_VIEW} "
      f"| adapter {ADAPTER_DIM} | results {RES_PATH}")
print("=" * 80)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ============================================================================ features (frozen Gemma, cached)
def load_vlm():
    if not HF_TOKEN:
        raise RuntimeError("Features not cached and HF_TOKEN is empty: add it to Colab Secrets, or "
                           "`export HF_TOKEN=...` in the terminal (Lambda).")
    try:
        from unsloth import FastVisionModel
        model, processor = FastVisionModel.from_pretrained(MODEL_NAME, load_in_4bit=True, token=HF_TOKEN)
        FastVisionModel.for_inference(model)
        print("✅ Gemma loaded (Unsloth, 4-bit)")
    except Exception as e:
        print(f"⚠️ Unsloth load failed: {e!r}; trying transformers")
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto", token=HF_TOKEN,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))
        processor = AutoProcessor.from_pretrained(MODEL_NAME, token=HF_TOKEN)
        print("✅ Gemma loaded (transformers, 4-bit)")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, processor


# Feature views (one Gemma pass caches every view; the loader uses the SAME code: VIEW_SRC is embedded in it)
#   hs{i}      hidden state i, mean over all tokens (hs24 = the earlier runs)      hsL = last hidden state
#   hs{i}img   hidden state i, mean over the IMAGE tokens only                       hs0img = projected image embeddings
#   hs{i}last  hidden state i at the last token (the position that would generate the answer)
#   vis        vision-encoder output (before the projector), pooled over tokens / spatial positions
#   a+b        concatenation (e.g. hs24img+vis)
VIEW_SRC = r"""
import re as _re
_VRE = _re.compile(r"^hs(\d+|L)(img|last)?$")
_VIS_NAMES = ("vision_tower", "vision_model", "visual", "vision_encoder")
_IMG_TOKENS = ("<image_soft_token>", "<image>", "<|image|>", "<img>", "<|image_pad|>")


def view_parts(view):
    return [v for v in view.split("+") if v]


def image_token_id(model, proc):
    cfgs = [getattr(model, "config", None)]
    cfgs += [getattr(cfgs[0], "text_config", None)] if cfgs[0] is not None else []
    for obj in cfgs + [proc, getattr(proc, "tokenizer", None)]:
        for a in ("image_token_id", "image_token_index"):
            v = getattr(obj, a, None) if obj is not None else None
            if isinstance(v, int):
                return v
    tok = getattr(proc, "tokenizer", None)
    for s in _IMG_TOKENS:
        try:
            i = tok.convert_tokens_to_ids(s)
            if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
                return i
        except Exception:
            pass
    return None


def _first_tensor(o):
    if torch.is_tensor(o):
        return o
    t = getattr(o, "last_hidden_state", None)
    if torch.is_tensor(t):
        return t
    if isinstance(o, dict):
        o = list(o.values())
    if isinstance(o, (tuple, list)):
        for v in o:
            t = _first_tensor(v)
            if t is not None:
                return t
    return None


def _pool_any(t, B):
    t = t.float()
    if t.dim() == 4:                                  # (B, C, H, W) or (B, H, W, C)
        t = t.mean((2, 3)) if t.shape[1] > t.shape[-1] else t.mean((1, 2))
    elif t.dim() == 3:                                # (B, N, D)
        t = t.mean(1)
    elif t.dim() != 2:
        return None
    if t.shape[0] != B:
        if t.shape[0] % B:
            return None
        t = t.reshape(B, -1, t.shape[-1]).mean(1)
    return t


class ViewCtx:
    # image-token id + a forward hook on the vision encoder (only if a view needs it)
    def __init__(self, model, proc, views):
        parts = {p for v in views for p in view_parts(v)}
        self.img_id = image_token_id(model, proc) if any(p.endswith("img") for p in parts) else None
        self.vis, self.hook, self.vis_name = None, None, None
        if "vis" in parts:
            best = None
            for name, mod in model.named_modules():
                if name.split(".")[-1] in _VIS_NAMES and (best is None or len(name) < len(best[0])):
                    best = (name, mod)
            if best is not None:
                self.vis_name = best[0]
                self.hook = best[1].register_forward_hook(lambda m, i, o: setattr(self, "vis", _first_tensor(o)))

    def close(self):
        if self.hook is not None:
            self.hook.remove()


def forward_views(model, proc, prompt, ims, views, ctx):
    # one forward pass for a batch of PIL images -> {part: (B, d) float16 cpu}; a part that cannot be computed
    # (no image token id, no vision encoder found, layer index out of range) is left out
    inp = proc(text=[prompt] * len(ims), images=[[im] for im in ims], return_tensors="pt",
               padding=True, add_special_tokens=False)
    inp = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
    if "pixel_values" in inp:
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
    ctx.vis = None
    try:
        out = model(**inp, output_hidden_states=True, logits_to_keep=1)
    except TypeError:
        out = model(**inp, output_hidden_states=True)
    hs, B = out.hidden_states, len(ims)
    att = inp["attention_mask"]
    m_all = att.unsqueeze(-1).float()
    m_img = None
    if ctx.img_id is not None:
        m_img = (inp["input_ids"] == ctx.img_id).unsqueeze(-1).float()
        if (m_img.sum(1) == 0).any():
            m_img = None
    last = att.long().cumsum(1).argmax(1)             # last real token (left or right padding)
    res = {}
    for p in {q for v in views for q in view_parts(v)}:
        if p == "vis":
            t = None if ctx.vis is None else _pool_any(ctx.vis, B)
            if t is not None:
                res[p] = t
            continue
        g = _VRE.match(p)
        if g is None:
            raise ValueError(f"unknown feature view {p!r}")
        i = len(hs) - 1 if g.group(1) == "L" else int(g.group(1))
        if i >= len(hs):
            continue
        h = hs[i].float()
        if g.group(2) is None:
            res[p] = (h * m_all).sum(1) / m_all.sum(1).clamp(min=1.0)
        elif g.group(2) == "img":
            if m_img is not None:
                res[p] = (h * m_img).sum(1) / m_img.sum(1)
        else:
            res[p] = h[torch.arange(B, device=h.device), last]
    return {k: v.cpu().half() for k, v in res.items()}, len(hs) - 1
"""
exec(VIEW_SRC)


def _cache(split, view):
    view = f"hs{view}" if isinstance(view, int) else view
    return os.path.join(CACHE_DIR, f"cifar100_{split}_{view}.pt")


def _have(split, view):
    return all(os.path.exists(_cache(split, p)) for p in view_parts(view))


def load_view(split, view):
    """(features float, labels) of a view; '+' views are concatenated."""
    d = [torch.load(_cache(split, p)) for p in view_parts(view)]
    return torch.cat([x["feats"].float() for x in d], 1), d[0]["labels"].long()


@torch.inference_mode()
def extract(model, processor, dataset, split, parts):
    """One Gemma pass over the split; caches every feature view in parts (fail-soft per view)."""
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    labels = torch.as_tensor(np.asarray(dataset.targets), dtype=torch.long)
    ctx = ViewCtx(model, processor, parts)
    if any(p.endswith("img") for p in parts):
        print(f"   image token id: {ctx.img_id}" + ("" if ctx.img_id is not None else " (not found: *img views skipped)"))
    if "vis" in parts:
        print(f"   vision encoder: {ctx.vis_name or 'not found (vis skipped)'}")
    feats, n_last = {p: [] for p in parts}, None
    from tqdm import tqdm
    for s in tqdm(range(0, len(dataset), EXTRACT_BATCH), desc=f"   extracting {split} {parts}"):
        ims = [dataset[i][0].convert("RGB") for i in range(s, min(s + EXTRACT_BATCH, len(dataset)))]
        r, n_last = forward_views(model, processor, prompt, ims, parts, ctx)
        for p in parts:
            feats[p].append(r.get(p))
    ctx.close()
    os.makedirs(CACHE_DIR, exist_ok=True)
    for p in parts:
        if any(f is None for f in feats[p]):
            print(f"   ⚠️ {p}: not available for this model (skipped)")
            continue
        torch.save({"feats": torch.cat(feats[p]), "labels": labels, "last_hidden_index": n_last}, _cache(split, p))
        print(f"   💾 cached {_cache(split, p)}  {tuple(torch.cat(feats[p]).shape)}")


def extract_missing(parts):
    need = {s: [p for p in parts if not os.path.exists(_cache(s, p))] for s in ("train", "test")}
    if not any(need.values()):
        return
    import torchvision
    print(f"\n👁️ extracting features (not cached): {need}")
    model, processor = load_vlm()
    for s, ps in need.items():
        if ps:
            ds = torchvision.datasets.CIFAR100(root="./data", train=(s == "train"), download=True)
            extract(model, processor, ds, s, ps)
    del model, processor
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def get_features():
    """Returns {split: (X view, X mid view or None, y)} for split in train/test."""
    extract_missing(view_parts(FEATURE_VIEW) + (view_parts(MID_VIEW) if EXTRACT_MID else []))
    if not _have("train", FEATURE_VIEW):
        raise RuntimeError(f"feature view {FEATURE_VIEW} could not be extracted for this model")
    out = {}
    for s in ("train", "test"):
        X, y = load_view(s, FEATURE_VIEW)
        mid = load_view(s, MID_VIEW)[0] if MID_VIEW and _have(s, MID_VIEW) else None
        out[s] = (X, mid, y)
        print(f"   📦 {s}: {FEATURE_VIEW} {tuple(X.shape)}" + (f" + mid {MID_VIEW} {tuple(mid.shape)}" if mid is not None else ""))
    return out


def probe_views():
    """TOPO_EXTRACT=1: cache every view in one Gemma pass, then FeCAM (no training) on each view; the view is chosen
    by VALIDATION accuracy (test shown for information). Resumable: feature_cache/view_probe.json."""
    global DATA, TASKS, FECAM_GAMMA
    extract_missing(EXTRACT_VIEWS)
    TASKS = make_cifar_tasks(N_TASKS, SEED)
    path = os.path.join(CACHE_DIR, "view_probe.json")
    tab = json.load(open(path)) if os.path.exists(path) else {}
    views = [v for v in EXTRACT_VIEWS + PROBE_EXTRA if _have("train", v) and _have("test", v)]
    print(f"\n🔎 FeCAM probe per feature view (γ {PROBE_GAMMAS}, chosen on validation) | {len(views)} views")
    for v in views:
        if v in tab:
            continue
        t0 = time.time()
        feats = {}
        for s in ("train", "test"):
            X, y = load_view(s, v)
            feats[s] = (X, None, y)
        DATA = build_data(feats)
        rows = {}
        for g in PROBE_GAMMAS:
            FECAM_GAMMA = (g, g)
            r = run_fecam(999, verbose=False)
            rows[str(g)] = [r["avg_val_acc"], r["avg_test_acc"], r["avg_forgetting"], r["final_acc_task"][-1]]
        gb = max(rows, key=lambda k: rows[k][0])
        tab[v] = {"dim": int(feats["train"][0].shape[1]), "gamma": float(gb), "val": rows[gb][0], "test": rows[gb][1],
                  "fgt": rows[gb][2], "last": rows[gb][3], "grid": rows}
        print(f"   {v:>10}: dim {tab[v]['dim']:5d} | γ {gb:>4} | val ACC {rows[gb][0]:6.2f} | test ACC {rows[gb][1]:6.2f} "
              f"| FGT {rows[gb][2]:5.2f} | last {rows[gb][3]:5.1f} | {time.time() - t0:.0f}s")
        json.dump(tab, open(path, "w"), indent=1)
        del DATA
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"\n{'view':>12} {'dim':>5} {'γ':>5} {'val ACC':>8} {'test ACC':>9} {'FGT':>6} {'last':>6}")
    for v in sorted(tab, key=lambda k: -tab[k]["val"]):
        e = tab[v]
        print(f"{v:>12} {e['dim']:5d} {e['gamma']:5g} {e['val']:8.2f} {e['test']:9.2f} {e['fgt']:6.2f} {e['last']:6.1f}")
    best = max(tab, key=lambda k: tab[k]["val"])
    print(f"\n→ best view on validation: {best} (FeCAM val ACC {tab[best]['val']:.2f}; hs24 "
          f"{tab['hs24']['val']:.2f})" if "hs24" in tab else f"\n→ best view on validation: {best}")
    print(f"   next: TOPO_VIEW={best} python {os.path.basename(__file__) if '__file__' in globals() else 'this script'}")


def smoke_features():
    g = torch.Generator().manual_seed(0)
    d, C = 48, 100
    mu, mu2 = torch.randn(C, d, generator=g) * 0.6, torch.randn(C, 24, generator=g) * 0.6
    out = {}
    for s, n in (("train", 50), ("test", 20)):
        y = torch.arange(C).repeat_interleave(n)
        out[s] = (mu[y] + torch.randn(len(y), d, generator=g), mu2[y] + torch.randn(len(y), 24, generator=g), y)
    return out


def make_cifar_tasks(n_tasks, seed):
    order = np.random.RandomState(seed).permutation(100).tolist()
    k = 100 // n_tasks
    return [(f"T{i:02d}", order[i * k:(i + 1) * k]) for i in range(n_tasks)]


def stratified_split(labels, val_fraction, seed):
    rng, labels, tr, va = np.random.RandomState(seed), labels.numpy(), [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n = int(len(idx) * val_fraction)
        va.extend(idx[:n]); tr.extend(idx[n:])
    return torch.as_tensor(sorted(tr)), torch.as_tensor(sorted(va))


def build_data(feats):
    """DATA[t][split] = (X, X_mid or None, y global). Features standardized with training-split statistics."""
    Xtr_all, Mtr_all, ytr_all = feats["train"]
    Xte, Mte, yte = feats["test"]
    tr, va = stratified_split(ytr_all, VAL_FRACTION, SEED)
    mu, sd = Xtr_all[tr].mean(0), Xtr_all[tr].std(0).clamp(min=1e-6)
    NORM.update(mu=mu, sd=sd)
    norm = lambda X: ((X - mu) / sd).to(device)
    if Mtr_all is not None:
        mm, ms = Mtr_all[tr].mean(0), Mtr_all[tr].std(0).clamp(min=1e-6)
        NORM.update(mid_mu=mm, mid_sd=ms)
        normm = lambda X: ((X - mm) / ms).to(device)
    splits = {"train": (Xtr_all[tr], None if Mtr_all is None else Mtr_all[tr], ytr_all[tr]),
              "val": (Xtr_all[va], None if Mtr_all is None else Mtr_all[va], ytr_all[va]),
              "test": (Xte, Mte, yte)}
    data = {}
    for t, cls in TASKS:
        data[t] = {}
        for s, (X, M, y) in splits.items():
            m = torch.isin(y, torch.as_tensor(cls))
            data[t][s] = (norm(X[m]), None if M is None else normm(M[m]), y[m].to(device))
    return data


# ============================================================================ baselines: shared adapter + 100-way head
class Adapter(nn.Module):
    def __init__(self, d, r):
        super().__init__()
        self.norm, self.down, self.up = nn.LayerNorm(d), nn.Linear(d, r), nn.Linear(r, d)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)        # starts as identity

    def forward(self, x, unit_mask=None):
        h = F.gelu(self.down(self.norm(x)))
        return x + self.up(h if unit_mask is None else h * unit_mask)


class CMSStack(nn.Module):
    """HOPE-like CMS: CMS_LEVELS residual MLP blocks (total width ADAPTER_DIM). blocks[l] = level l (period C^l);
    the slowest level sees the input first, level 0 (every step) sits next to the head."""
    def __init__(self, d, r):
        super().__init__()
        self.blocks = nn.ModuleList([Adapter(d, max(1, r // CMS_LEVELS)) for _ in range(CMS_LEVELS)])

    def forward(self, x):
        for b in reversed(self.blocks):
            x = b(x)
        return x


class Net(nn.Module):
    def __init__(self, d, cms=False):
        super().__init__()
        self.adapter = CMSStack(d, ADAPTER_DIM) if cms else Adapter(d, ADAPTER_DIM)
        self.head = nn.Linear(d, 100)
        self.register_buffer("seen", torch.zeros(100, dtype=torch.bool))

    def forward(self, x):
        return self.head(self.adapter(x)).masked_fill(~self.seen, -1e9)


@torch.no_grad()
def predict(model, X, task_classes=None):
    model.eval()
    out = []
    for i in range(0, len(X), EVAL_BATCH):
        lo = model(X[i:i + EVAL_BATCH])
        if task_classes is not None:
            lo = lo[:, task_classes]
        p = lo.argmax(1)
        out.append(task_classes[p] if task_classes is not None else p)
    return torch.cat(out)


def acc(model, X, y, task_classes=None):
    tc = None if task_classes is None else torch.as_tensor(task_classes, device=device)
    return float((predict(model, X, tc) == y).float().mean())


class Reg:
    """EWC (Fisher) / SI (path integral) on the adapter: λ · Σ Ω (θ − θ*)² / n, Ω online, mean 1."""
    def __init__(self, kind, model, lam):
        self.kind, self.lam, self.P = kind, lam, dict(model.adapter.named_parameters())
        self.O = {k: torch.zeros_like(p) for k, p in self.P.items()}
        self.star, self.n = None, sum(p.numel() for p in self.P.values())
        if kind == "si":
            self.w = {k: torch.zeros_like(p) for k, p in self.P.items()}
            self.start = {k: p.detach().clone() for k, p in self.P.items()}

    def penalty(self):
        if self.star is None:
            return 0.0
        return self.lam * sum((self.O[k] * (p - self.star[k]) ** 2).sum() for k, p in self.P.items()) / self.n

    def before_step(self):
        if self.kind == "si":
            self.prev = {k: p.detach().clone() for k, p in self.P.items()}
            self.g = {k: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for k, p in self.P.items()}

    @torch.no_grad()
    def after_step(self):
        if self.kind == "si":
            for k, p in self.P.items():
                self.w[k] -= self.g[k] * (p - self.prev[k])

    def consolidate(self, model, X, y, cls):
        if self.kind == "ewc":
            new = {k: torch.zeros_like(p) for k, p in self.P.items()}
            idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))[:EWC_FISHER_SAMPLES].to(device)
            model.eval(); nb = 0
            for i in range(0, len(idx), 16):
                b = idx[i:i + 16]
                lo, yy = _task_view(model(X[b]), y[b], cls)
                model.zero_grad(set_to_none=True)
                F.cross_entropy(lo, yy).backward()
                for k, p in self.P.items():
                    if p.grad is not None:
                        new[k] += p.grad.detach() ** 2
                nb += 1
            new = {k: v / max(nb, 1) for k, v in new.items()}
            model.zero_grad(set_to_none=True)
        else:
            with torch.no_grad():
                new = {k: (self.w[k] / ((p - self.start[k]) ** 2 + SI_XI)).clamp(min=0) for k, p in self.P.items()}
                for k, p in self.P.items():
                    self.w[k].zero_(); self.start[k] = p.detach().clone()
        with torch.no_grad():
            s = self.n / sum(v.sum() for v in new.values()).clamp(min=1e-12)
            for k in self.O:
                self.O[k] += new[k] * s
            m = sum(v.sum() for v in self.O.values()) / self.n
            for k in self.O:
                self.O[k] /= m.clamp(min=1e-12)
            self.star = {k: p.detach().clone() for k, p in self.P.items()}


def _task_view(logits, y, cls):
    """Labels trick: logits of the task's own classes, local labels."""
    c = torch.as_tensor(cls, device=device)
    remap = torch.full((100,), -1, dtype=torch.long, device=device)
    remap[c] = torch.arange(len(c), device=device)
    return logits[:, c], remap[y]


class CMSOptimizer:
    """Level l (blocks[l]) updated every C^l steps with the gradient averaged over those steps; head at level 0."""
    def __init__(self, model, C):
        self.groups = []
        for l, b in enumerate(model.adapter.blocks):
            ps = list(b.parameters()) + (list(model.head.parameters()) if l == 0 else [])
            pg = [{"params": list(b.parameters()), "lr": LR_ADAPTER}]
            if l == 0:
                pg.append({"params": list(model.head.parameters()), "lr": LR_HEAD})
            self.groups.append({"level": l, "period": C ** l, "params": ps, "count": 0,
                                "opt": torch.optim.AdamW(pg, weight_decay=WEIGHT_DECAY)})
        self.step_n = 0

    def step(self, force=False):
        self.step_n += 1
        for g in self.groups:
            g["count"] += 1
            if force or self.step_n % g["period"] == 0:
                for p in g["params"]:
                    if p.grad is not None:
                        p.grad /= g["count"]
                torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
                g["opt"].step()
                for p in g["params"]:
                    p.grad = None
                g["count"] = 0

    def describe(self):
        return " | ".join(f"level {g['level']}: every {g['period']} steps" for g in self.groups)


def run_sequence(run_id, method, lam=None, C=None, verbose=True):
    set_seed(SEED + run_id)
    gen = torch.Generator().manual_seed(SEED + run_id)
    d = DATA[TASKS[0][0]]["train"][0].shape[1]
    model = Net(d, cms=method == "hope_cms").to(device)
    reg = Reg(method, model, lam) if method in ("ewc", "si") else None
    trick = LABELS_TRICK and method != "replay"
    rep_X, rep_y = [], []
    if method == "hope_cms" and verbose and run_id == 0:
        print("      CMS levels: " + CMSOptimizer(model, C).describe())
    order = [t for t, _ in TASKS]
    cls = dict(TASKS)
    n = len(order)
    R, Rv, R_tid = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for i, t in enumerate(order):
        X, _, y = DATA[t]["train"]
        Xv, _, yv = DATA[t]["val"]
        model.seen[torch.as_tensor(cls[t], device=device)] = True
        params = list(model.parameters())
        opt = CMSOptimizer(model, C) if method == "hope_cms" else torch.optim.AdamW(
            [{"params": list(model.adapter.parameters()), "lr": LR_ADAPTER},
             {"params": list(model.head.parameters()), "lr": LR_HEAD}], weight_decay=WEIGHT_DECAY)
        RX = torch.cat(rep_X) if rep_X else None
        RY = torch.cat(rep_y) if rep_y else None
        best, wait, state = -1.0, 0, None
        for ep in range(MAX_EPOCHS):
            model.train()
            perm = torch.randperm(len(y), generator=gen).to(device)
            for b in range(0, len(perm), TRAIN_BATCH):
                k = perm[b:b + TRAIN_BATCH]
                lo = model(X[k])
                loss = F.cross_entropy(*_task_view(lo, y[k], cls[t])) if trick else F.cross_entropy(lo, y[k])
                if RX is not None:
                    j = torch.randint(len(RY), (len(k),), generator=gen).to(device)
                    loss = loss + F.cross_entropy(model(RX[j]), RY[j])
                if reg is not None:
                    loss = loss + reg.penalty()
                if method == "hope_cms":
                    loss.backward(); opt.step()          # grads ACCUMULATE between level updates
                else:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if reg is not None:
                        reg.before_step()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    if reg is not None:
                        reg.after_step()
            if method == "hope_cms":
                opt.step(force=True)
            v = acc(model, Xv, yv)
            if v > best:
                best, wait, state = v, 0, copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        model.load_state_dict(state)
        if reg is not None:
            reg.consolidate(model, X, y, cls[t])
        if method == "replay":
            idx = torch.randperm(len(y), generator=gen)[:REPLAY_PER_TASK].to(device)
            rep_X.append(X[idx]); rep_y.append(y[idx])
        for j, u in enumerate(order[:i + 1]):
            R[i, j] = acc(model, DATA[u]["test"][0], DATA[u]["test"][2])
            Rv[i, j] = acc(model, DATA[u]["val"][0], DATA[u]["val"][2])
            R_tid[i, j] = acc(model, DATA[u]["test"][0], DATA[u]["test"][2], cls[u])
        if verbose:
            print(f"      after {t}: ACC so far {R[i, :i + 1].mean() * 100:5.2f}% | "
                  + " ".join(f"{u}={R[i, j] * 100:.0f}" for j, u in enumerate(order[:i + 1])))
    fgt = [max(R[:n - 1, j]) - R[n - 1, j] for j in range(n - 1)]
    fgt_v = [max(Rv[:n - 1, j]) - Rv[n - 1, j] for j in range(n - 1)]
    return {"run_id": run_id, "method": method, "lam": lam, "C": C,
            "avg_test_acc": R[-1].mean() * 100, "plasticity": np.diag(R).mean() * 100,
            "avg_forgetting": np.mean(fgt) * 100, "avg_val_acc": Rv[-1].mean() * 100,
            "val_forgetting": np.mean(fgt_v) * 100, "acc_with_task_id": R_tid[-1].mean() * 100,
            "acc_matrix_test": R.tolist(), "final_acc_task": (R[-1] * 100).tolist()}


# ============================================================================ FeCAM (frozen features, no training)
@torch.no_grad()
def run_fecam(run_id, verbose=True):
    """Per-class prototype + shrunk, normalized covariance; distances to all 100 classes computed once per split,
    then each step of the sequence restricts the argmin to the classes seen so far (statistics never change)."""
    g1, g2 = FECAM_GAMMA
    order, cls = [t for t, _ in TASKS], dict(TASKS)
    mus, Ws = {}, {}
    for t in order:
        X, _, y = DATA[t]["train"]
        for c in cls[t]:
            A = X[y == c].double()
            mu = A.mean(0)
            S = torch.cov((A - mu).T)
            d = S.shape[0]
            v1 = torch.diagonal(S).mean()
            off = ~torch.eye(d, dtype=torch.bool, device=S.device)
            v2 = S[off].mean()
            S = S + g1 * v1 * torch.eye(d, dtype=S.dtype, device=S.device) + g2 * v2 * off.double()
            sd = torch.diagonal(S).sqrt()
            S = S / torch.outer(sd, sd)                           # normalized covariance (FeCAM)
            P = torch.linalg.inv(S)
            P = (P + P.T) / 2
            Ws[c] = torch.linalg.cholesky(P).float()              # P = W Wᵀ: distance = |(x − μ) W|
            mus[c] = mu.float()

    def dist(X):
        D = torch.full((len(X), 100), float("inf"), device=device)
        for c in mus:
            for i in range(0, len(X), EVAL_BATCH):
                D[i:i + EVAL_BATCH, c] = ((X[i:i + EVAL_BATCH] - mus[c]) @ Ws[c]).pow(2).sum(1)
        return D
    Dte = {t: dist(DATA[t]["test"][0]) for t in order}
    Dva = {t: dist(DATA[t]["val"][0]) for t in order}
    n = len(order)
    R, Rv, R_tid = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    seen = torch.zeros(100, dtype=torch.bool, device=device)
    for i, t in enumerate(order):
        seen[torch.as_tensor(cls[t], device=device)] = True
        for j, u in enumerate(order[:i + 1]):
            y, yv = DATA[u]["test"][2], DATA[u]["val"][2]
            R[i, j] = float((Dte[u].masked_fill(~seen, float("inf")).argmin(1) == y).float().mean())
            Rv[i, j] = float((Dva[u].masked_fill(~seen, float("inf")).argmin(1) == yv).float().mean())
            tc = torch.as_tensor(cls[u], device=device)
            R_tid[i, j] = float((tc[Dte[u][:, tc].argmin(1)] == y).float().mean())
        if verbose:
            print(f"      after {t}: ACC so far {R[i, :i + 1].mean() * 100:5.2f}% | "
                  + " ".join(f"{u}={R[i, j] * 100:.0f}" for j, u in enumerate(order[:i + 1])))
    del Ws, mus
    fgt = [max(R[:n - 1, j]) - R[n - 1, j] for j in range(n - 1)]
    fgt_v = [max(Rv[:n - 1, j]) - Rv[n - 1, j] for j in range(n - 1)]
    return {"run_id": run_id, "method": "fecam", "lam": None, "C": None, "gamma": list(FECAM_GAMMA),
            "avg_test_acc": R[-1].mean() * 100, "plasticity": np.diag(R).mean() * 100,
            "avg_forgetting": np.mean(fgt) * 100, "avg_val_acc": Rv[-1].mean() * 100,
            "val_forgetting": np.mean(fgt_v) * 100, "acc_with_task_id": R_tid[-1].mean() * 100,
            "acc_matrix_test": R.tolist(), "final_acc_task": (R[-1] * 100).tolist()}


# ============================================================================ gov_mask_tf5
def local(cls, y):
    """Global class ids -> index in the task's class list."""
    remap = torch.full((100,), -1, dtype=torch.long, device=device)
    remap[torch.as_tensor(cls, device=device)] = torch.arange(len(cls), device=device)
    return remap[y]


class GovNet(nn.Module):
    """One adapter (units owned per task, owned units frozen), one 10-way head per task. LayerNorm and the
    output bias stay at their initial values (identity / zero), so a task's function depends only on its units."""
    def __init__(self, d):
        super().__init__()
        self.adapter = Adapter(d, ADAPTER_DIM)
        for p in (self.adapter.norm.weight, self.adapter.norm.bias, self.adapter.up.bias):
            p.requires_grad_(False)
        self.heads = nn.ModuleDict({t: nn.Linear(d, len(c)) for t, c in TASKS})
        self.masks = {}

    def encode(self, X, t=None, mask=None):
        return self.adapter(X, self.masks[t] if mask is None else mask)

    def logits(self, X, t, mask=None):
        return self.heads[t](self.encode(X, t, mask))


class GovMaskTF:
    def __init__(self, model, gen):
        self.m, self.a, self.gen = model, model.adapter, gen
        self.owner = torch.full((ADAPTER_DIM,), -1, dtype=torch.long, device=device)
        self.t, self.k_hist = 0, []

    def owned(self):
        return self.owner >= 0

    @torch.no_grad()
    def _reinit_free(self):
        """CBP principle: free units get fresh random input weights and no output."""
        a, free = self.a, ~self.owned()
        bound = 1.0 / np.sqrt(a.down.in_features)
        nf = int(free.sum())
        a.down.weight[free] = ((torch.rand(nf, a.down.in_features, generator=self.gen) * 2 - 1) * bound).to(device)
        a.down.bias[free] = ((torch.rand(nf, generator=self.gen) * 2 - 1) * bound).to(device)
        a.up.weight[:, free] = 0.0

    @torch.no_grad()
    def utility(self, X):
        """CBP contribution utility (Dohare et al. 2024): mean |h − mean h| × Σ|outgoing weights|; free units
        have no outgoing weights yet, so their utility is the activation term."""
        h = torch.cat([F.gelu(self.a.down(self.a.norm(X[i:i + EVAL_BATCH]))) for i in range(0, len(X), EVAL_BATCH)])
        u = (h - h.mean(0)).abs().mean(0)
        out = self.a.up.weight.abs().sum(0)
        return torch.where(out > 0, u * out, u)

    def _train(self, t, d, mask):
        cls = dict(TASKS)[t]
        X, _, y = d["train"]; Xv, _, yv = d["val"]
        yl, yvl = local(cls, y), local(cls, yv)                 # local labels in the task's class order
        a, head = self.a, self.m.heads[t]
        W = [a.down.weight, a.down.bias, a.up.weight]
        opt = torch.optim.AdamW([{"params": W, "lr": LR_ADAPTER, "weight_decay": 0.0},
                                 {"params": list(head.parameters()), "lr": LR_HEAD, "weight_decay": 0.0}])
        own = self.owned()
        best, wait, state = -1.0, 0, None
        for ep in range(MAX_EPOCHS):
            self.m.train()
            perm = torch.randperm(len(y), generator=self.gen).to(device)
            for b in range(0, len(perm), TRAIN_BATCH):
                k = perm[b:b + TRAIN_BATCH]
                loss = F.cross_entropy(self.m.logits(X[k], t, mask), yl[k])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if own.any():                                     # owned units never change
                    a.down.weight.grad[own] = 0; a.down.bias.grad[own] = 0; a.up.weight.grad[:, own] = 0
                torch.nn.utils.clip_grad_norm_(W + list(head.parameters()), 1.0)
                opt.step()
            v = self._task_acc(t, Xv, yvl, mask)
            if v > best:
                best, wait = v, 0
                state = ([p.detach().clone() for p in W], copy.deepcopy(head.state_dict()))
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        return best, state

    @torch.no_grad()
    def _task_acc(self, t, X, yl, mask=None):
        self.m.eval()
        p = torch.cat([self.m.logits(X[i:i + EVAL_BATCH], t, mask).argmax(1) for i in range(0, len(X), EVAL_BATCH)])
        return float((p == yl).float().mean())

    def learn_task(self, t, d, k_fixed=None):
        """Budget = the size with the best validation accuracy (task ID), at most an equal share of the free units."""
        n_left = N_TASKS - self.t - 1
        own = self.owned()
        n_free = int((~own).sum())
        k_max = max(1, min(n_free - AUTO_K_RESERVE * n_left, n_free // (n_left + 1)))
        self._reinit_free()
        init = (self.a.down.weight.detach().clone(), self.a.down.bias.detach().clone())
        u = self.utility(d["train"][0]); u[own] = -float("inf")
        order = torch.argsort(u, descending=True)                  # free units by utility
        head0 = copy.deepcopy(self.m.heads[t].state_dict())
        if k_fixed is not None:
            grid = [min(int(k_fixed), k_max)]
        else:
            grid, k = [], AUTO_K0
            while k < k_max:
                grid.append(k); k *= AUTO_K_STEP
            grid.append(k_max)
        cands, trials = [], []
        for k in grid:
            with torch.no_grad():
                self.a.down.weight.copy_(init[0]); self.a.down.bias.copy_(init[1]); self.a.up.weight[:, ~own] = 0.0
            self.m.heads[t].load_state_dict(head0)
            mk = own.clone(); mk[order[:k]] = True
            v, state = self._train(t, d, mk.float())
            trials.append((int(k), round(v * 100, 2)))
            cands.append((k, v, state))
        k, v, state = max(cands, key=lambda c: c[1])               # ties: the smaller budget
        with torch.no_grad():
            for p, q in zip([self.a.down.weight, self.a.down.bias, self.a.up.weight], state[0]):
                p.copy_(q)
            self.owner[order[:k]] = self.t
            self._reinit_free()                                    # unchosen units: fresh, no output
        self.m.heads[t].load_state_dict(state[1])
        self.m.masks[t] = self.owned().float()                     # task t: its own and earlier tasks' units
        self.k_hist.append(int(k)); self.t += 1
        return v, trials


def _gstat(mu, P):
    """Class means + shrunk precision, whitened (P = W Wᵀ): Mahalanobis = Euclidean after one matmul."""
    W = torch.linalg.cholesky(P.double()).float().to(device)
    M = torch.stack(mu) if isinstance(mu, (list, tuple)) else mu.unsqueeze(0)
    return {"W": W, "muW": M.to(device) @ W}


def _min_maha(z, st):
    return torch.cdist(z @ st["W"], st["muW"]).min(1).values


def _lw(Xc):
    from sklearn.covariance import LedoitWolf
    return torch.from_numpy(LedoitWolf().fit(Xc).precision_).float()


@torch.no_grad()
def _own(model, t, X):
    """Task t's own features (its units), and its head's max softmax prob + predicted global class."""
    model.eval()
    Z = torch.cat([model.encode(X[i:i + EVAL_BATCH], t) for i in range(0, len(X), EVAL_BATCH)])
    p = F.softmax(model.heads[t](Z), -1)
    c, k = p.max(1)
    return Z, c, torch.as_tensor(dict(TASKS)[t], device=device)[k]


def _percls(X, st):
    """Per-class whitened distances² (+ per-class constant, e.g. log-det): (n, classes)."""
    D = torch.stack([((X - st["mu"][c]) @ st["W"][c]).pow(2).sum(1) for c in range(len(st["mu"]))], 1)
    return D + st["add"] if "add" in st else D


def _l2n(X):
    return X / X.norm(dim=1, keepdim=True).clamp(min=1e-6)


ALL_KEYS = ["maha", "rmaha", "msp", "fmaha", "fproto", "mmaha", "ffecam", "fqda", "fppca", "flse", "fcos"]


def _raw(model, t, st, X, M, keys=None):
    """Raw scores, LOWER = more familiar (keys=None: every score available)."""
    keys = set(ALL_KEYS if keys is None else keys)
    Z, c, lab = _own(model, t, X)
    out = {}
    if keys & {"maha", "rmaha"}:
        d = _min_maha(Z, st["L"])
        out["maha"] = d
        if "rmaha" in keys:
            out["rmaha"] = d ** 2 - _min_maha(Z, st["G0"]) ** 2
    if "fmaha" in keys:
        out["fmaha"] = _min_maha(X, st["F"])
    if "fproto" in keys:
        out["fproto"] = _min_maha(X, st["FP"])
    if "mmaha" in keys and M is not None and "M" in st:
        out["mmaha"] = _min_maha(M, st["M"])
    if "ffecam" in keys and "FC" in st:
        out["ffecam"] = _percls(X, st["FC"]).min(1).values
    if "fqda" in keys and "Q" in st:
        out["fqda"] = _percls(X, st["Q"]).min(1).values
    if "fppca" in keys and "PP" in st:
        P = st["PP"]
        R = X[:, None, :] - P["mu"][None]                                   # (n, classes, d)
        proj = R @ P["U"]                                                   # (n, classes, k)
        r2 = R.pow(2).sum(-1) - proj.pow(2).sum(-1)
        out["fppca"] = ((proj.pow(2) / P["lam"]).sum(-1) + r2.clamp(min=0) / P["sigma2"]).min(1).values
    if "flse" in keys:
        D2 = torch.cdist(X @ st["F"]["W"], st["F"]["muW"]).pow(2)
        out["flse"] = -torch.logsumexp(-D2 / 2, 1)
    if "fcos" in keys and "FN" in st:
        out["fcos"] = _min_maha(_l2n(X), st["FN"])
    if "msp" in keys:
        c = c.clamp(1e-6, 1 - 1e-6)
        out["msp"] = -(torch.log(c) - torch.log1p(-c))
    return out, lab


def _fecam_W(A):
    """FeCAM: covariance shrunk (γ1 diagonal, γ2 off-diagonal), normalized to unit diagonal; whitening of its inverse."""
    g1, g2 = FECAM_GAMMA
    S = torch.cov((A - A.mean(0)).T)
    d = S.shape[0]
    eye = torch.eye(d, dtype=S.dtype, device=S.device)
    off = 1 - eye
    S = S + g1 * torch.diagonal(S).mean() * eye + g2 * (S * off).sum() / off.sum() * off
    sd = torch.diagonal(S).sqrt()
    P = torch.linalg.inv(S / torch.outer(sd, sd))
    return torch.linalg.cholesky((P + P.T) / 2).float()


def _qda_W(A):
    """Ledoit-Wolf covariance of one class: whitening of its inverse and log-determinant."""
    from sklearn.covariance import ledoit_wolf_shrinkage
    s = float(ledoit_wolf_shrinkage(A.cpu().numpy()))
    S = torch.cov((A - A.mean(0)).T)
    d = S.shape[0]
    S = (1 - s) * S + s * torch.trace(S) / d * torch.eye(d, dtype=S.dtype, device=S.device)
    L = torch.linalg.cholesky(S)
    Li = torch.linalg.solve_triangular(L, torch.eye(d, dtype=S.dtype, device=S.device), upper=False)
    return Li.T.float(), float(2 * torch.log(torch.diagonal(L)).sum())   # Σ⁻¹ = Liᵀ Li -> W = Liᵀ


@torch.no_grad()
def task_stats(model, d, t):
    """Summary statistics of task t's OWN training features (no images kept) + validation mean/sd of each score."""
    from sklearn.cluster import KMeans
    cls = dict(TASKS)[t]
    X, M, y = d["train"]
    Z, _, _ = _own(model, t, X)

    def gauss(A):
        A = A.cpu()
        mu = [A[(y == c).cpu()].mean(0) for c in cls]
        Xc = torch.cat([A[(y == c).cpu()] - m for c, m in zip(cls, mu)]).double().numpy()
        return _gstat(mu, _lw(Xc))
    st = {"L": gauss(Z), "F": gauss(X)}
    Zc = Z.cpu(); m0 = Zc.mean(0)
    st["G0"] = _gstat(m0, _lw((Zc - m0).double().numpy()))
    if M is not None:
        st["M"] = gauss(M)
    cen, res = [], []
    Xc = X.cpu()
    for c in cls:
        A = Xc[(y == c).cpu()].double().numpy()
        km = KMeans(n_clusters=min(K_PROTO, len(A)), n_init=4, random_state=0).fit(A)
        cen += [torch.from_numpy(cc).float() for cc in km.cluster_centers_]
        res.append(A - km.cluster_centers_[km.labels_])
    st["FP"] = _gstat(cen, _lw(np.concatenate(res)))
    # routing v2: per-class distances on the frozen features
    Xd, mus, Wf, Wq, ld, Rc = X.double(), [], [], [], [], []
    for c in cls:
        A = Xd[y == c]
        mus.append(A.mean(0).float())
        Wf.append(_fecam_W(A))
        w, l = _qda_W(A); Wq.append(w); ld.append(l)
        Rc.append(A - A.mean(0))
    mu = torch.stack(mus)
    st["FC"] = {"mu": mu, "W": torch.stack(Wf)}
    st["Q"] = {"mu": mu, "W": torch.stack(Wq), "add": torch.tensor(ld, device=device).float()}
    ev, U = torch.linalg.eigh(torch.cov(torch.cat(Rc).T))                 # pooled within-class scatter
    k = min(PPCA_DIM, len(ev) - 1)
    lam, U = ev.flip(0)[:k], U.flip(1)[:, :k]
    st["PP"] = {"mu": mu, "U": U.float(), "lam": lam.clamp(min=1e-6).float(),
                "sigma2": ev.flip(0)[k:].mean().clamp(min=1e-6).float()}
    st["FN"] = gauss(_l2n(X))
    Xv, Mv, _ = d["val"]
    raw, _ = _raw(model, t, st, Xv, Mv)
    st["cal"] = {k: (float(v.mean()), float(v.std().clamp(min=1e-6))) for k, v in raw.items()}
    return st


PART_KEY = {"maha_cal": "maha", "rmaha_cal": "rmaha", "msp": "msp", "fmaha_cal": "fmaha", "fmaha": "fmaha",
            "mmaha_cal": "mmaha", "mmaha": "mmaha", "fproto_cal": "fproto", "fproto": "fproto"}
PLAIN = ("fmaha", "mmaha", "fproto", "ffecam", "fqda", "fppca", "flse", "fcos")
for _k in PLAIN[3:]:
    PART_KEY[_k] = PART_KEY[_k + "_cal"] = _k


def _rule_score(rule, z, raw):
    """Familiarity (higher = more familiar). Plain "fmaha"/"mmaha"/"fproto": −raw distance (same frozen space for
    all tasks); otherwise −sum of the parts' calibrated (z-scored) scores."""
    if rule in PLAIN:
        return -raw[rule]
    return sum(-z[PART_KEY[p]] for p in rule.split("+"))


def decide(S, LP, D, CLS, K, w):
    """S (n,T) task familiarity; LP, D (n,T,c) head log-probs and FeCAM distances²; CLS (T,c) global class ids.
    The K most familiar tasks stay candidates; class score = −D/2 + w·LP (w = "head": LP only, i.e. each task's head).
    Returns (predicted global class, chosen task index)."""
    n, T = S.shape
    K = min(K, T)
    keep = torch.zeros_like(S, dtype=torch.bool).scatter_(1, S.topk(K, 1).indices, True)
    if K == 1 and w == "head":
        j = S.argmax(1)
        k = LP[torch.arange(n, device=S.device), j].argmax(1)
        return CLS[j, k], j
    sc = LP.clone() if w == "head" else (-D / 2 + (w * LP if w else 0.0))
    sc = sc.masked_fill(~keep[:, :, None], -float("inf")).reshape(n, -1)
    idx = sc.argmax(1)
    c = CLS.shape[1]
    return CLS.reshape(-1)[idx], idx // c


@torch.no_grad()
def route_components(model, X, M, seen, stats, rules, vote=None, need_d=True):
    """NO task ID. Per rule the (n, T) task familiarity; per task the head log-probs and FeCAM distances²."""
    rules = [r for r in rules if r != "vote"] + [r for r in (vote or []) if r not in rules]
    keys = {PART_KEY[p] for r in rules for p in r.split("+")}
    S, LP, D = {r: [] for r in rules}, [], []
    for i in range(0, len(X), EVAL_BATCH):
        Xb, Mb = X[i:i + EVAL_BATCH], (None if M is None else M[i:i + EVAL_BATCH])
        sc, lp, dd = {r: [] for r in rules}, [], []
        for t in seen:
            raw, _ = _raw(model, t, stats[t], Xb, Mb, keys)
            z = {k: (v - stats[t]["cal"][k][0]) / stats[t]["cal"][k][1] for k, v in raw.items()}
            for r in rules:
                sc[r].append(_rule_score(r, z, raw))
            model.eval()
            lp.append(F.log_softmax(model.heads[t](model.encode(Xb, t)), -1))
            dd.append(_percls(Xb, stats[t]["FC"]) if need_d else torch.zeros_like(lp[-1]))
        for r in rules:
            S[r].append(torch.stack(sc[r], 1))
        LP.append(torch.stack(lp, 1)); D.append(torch.stack(dd, 1))
    S = {r: torch.cat(v) for r, v in S.items()}
    if vote:                                                 # majority; ties -> the first component
        J = torch.stack([S[r].argmax(1) for r in vote], 1)
        cnt = F.one_hot(J, len(seen)).sum(1).float()
        S["vote"] = cnt + 0.5 * F.one_hot(J[:, 0], len(seen)).float()
    CLS = torch.as_tensor([dict(TASKS)[t] for t in seen], device=device)
    return S, torch.cat(LP), torch.cat(D), CLS


def predict_taskfree(model, X, M, seen, stats, rule, vote=None, decision=(1, "head")):
    S, LP, D, CLS = route_components(model, X, M, seen, stats, [rule], vote if rule == "vote" else None,
                                     need_d=decision[1] != "head")
    p, j = decide(S[rule], LP, D, CLS, *decision)
    return p, j.cpu().numpy()


def run_gov_mask_tf5(run_id, budgets, rule=None, rules_list=None, vote_comps=None, verbose=True, keep=False,
                     decision=(1, "head")):
    """rule=None: VALIDATION mode (budgets None = choose them) -> val ACC of every rule on the final model."""
    set_seed(SEED + run_id)
    gen = torch.Generator().manual_seed(SEED + run_id)
    d0 = DATA[TASKS[0][0]]["train"][0].shape[1]
    model = GovNet(d0).to(device)
    gov = GovMaskTF(model, gen)
    order, cls = [t for t, _ in TASKS], dict(TASKS)
    n = len(order)
    R, Rv, R_tid = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    stats, tinf, conf, trials_all = {}, {}, {}, {}
    for i, t in enumerate(order):
        _, trials_all[t] = gov.learn_task(t, DATA[t], None if budgets is None else budgets[t])
        if budgets is None and verbose:
            print(f"      {t}: budget trials (units, val acc with task ID) {trials_all[t]} → {gov.k_hist[-1]}")
        stats[t] = task_stats(model, DATA[t], t)
        if rule is None:
            continue
        seen = order[:i + 1]
        for j, u in enumerate(seen):
            X, M, y = DATA[u]["test"]
            p, ch = predict_taskfree(model, X, M, seen, stats, rule, vote_comps, decision)
            R[i, j] = float((p == y).float().mean())
            R_tid[i, j] = gov._task_acc(u, X, local(cls[u], y))
            if i == n - 1:
                tinf[u] = float((ch == j).mean() * 100)
                conf[u] = np.bincount(ch, minlength=n).tolist()
                Xv, Mv, yv = DATA[u]["val"]
                pv = predict_taskfree(model, Xv, Mv, seen, stats, rule, vote_comps, decision)[0]
                Rv[i, j] = float((pv == yv).float().mean())
        if verbose:
            print(f"      after {t} (k={gov.k_hist[-1]}): ACC so far {R[i, :i + 1].mean() * 100:5.2f}% | "
                  + " ".join(f"{u}={R[i, j] * 100:.0f}" for j, u in enumerate(seen)))
    split = "val" if rule is None else "test"
    plain = [r for r in rules_list if r != "vote"]

    def score(ev_rules, vote, decisions):
        """{(rule, K, w): {"final_acc", "acc_task", "task_inference_acc"}} on the final model, split `split`."""
        res = {}
        for j, u in enumerate(order):
            X, M, y = DATA[u][split]
            S, LP, D, CLS = route_components(model, X, M, order, stats, ev_rules, vote)
            for r in S:
                for K, w in decisions:
                    p, ch = decide(S[r], LP, D, CLS, K, w)
                    o = res.setdefault((r, K, w), {"acc": {}, "ti": {}})
                    o["acc"][u] = float((p == y).float().mean() * 100); o["ti"][u] = float((ch == j).float().mean() * 100)
        return {k: {"final_acc": float(np.mean(list(v["acc"].values()))), "acc_task": v["acc"],
                    "task_inference_acc": v["ti"]} for k, v in res.items()}
    DEC = [(K, w) for K in TOPK_GRID for w in FUSE_W_GRID]
    if rule is None:                                         # validation: every rule x every decision
        res = score(plain, None, DEC)
        top1 = {r: res[(r, 1, "head")] for r in plain}
        comps = sorted(plain, key=lambda r: -top1[r]["final_acc"])[:3]
        res.update(score(comps, comps, DEC))
        res = {k: v for k, v in res.items() if k[0] in plain or k[0] == "vote"}
        rules = {r: res[(r, 1, "head")] for r in plain + ["vote"]}
        rules["vote"] = dict(rules["vote"], components=comps)
        best = None
        for k in sorted(res, key=lambda k: (rules_list.index(k[0]) if k[0] in rules_list else 99, k[1],
                                            -1 if k[2] == "head" else k[2])):
            if best is None or res[k]["final_acc"] > res[best]["final_acc"]:
                best = k
    else:
        res = score([rule] if rule != "vote" else [], vote_comps if rule == "vote" else None,
                    [(1, "head"), tuple(decision)])
        rules = {f"{r} | K={K} w={w}": v for (r, K, w), v in res.items()}
    if verbose:
        if rule is None:
            print(f"      rules on the same final model ({split}), v2 decision (best task, its head):")
            for r, v in rules.items():
                print(f"         {r:22} ACC {v['final_acc']:6.2f}% | task inference mean "
                      f"{np.mean(list(v['task_inference_acc'].values())):5.1f}%")
            print(f"      best decisions (rule | K candidate tasks | w head weight; w=head: head only):")
            for k in sorted(res, key=lambda k: -res[k]["final_acc"])[:12]:
                print(f"         {k[0]:22} K={k[1]} w={k[2]!s:6} ACC {res[k]['final_acc']:6.2f}%")
        else:
            for r, v in rules.items():
                print(f"         {r:34} ACC {v['final_acc']:6.2f}%")
    if rule is None:
        return rules, dict(zip(order, gov.k_hist)), trials_all, {"rule": best[0], "K": best[1], "w": best[2],
                                                                "val_acc": res[best]["final_acc"]}
    fgt = [max(R[:n - 1, j]) - R[n - 1, j] for j in range(n - 1)]
    fgt_tid = [max(R_tid[:n - 1, j]) - R_tid[n - 1, j] for j in range(n - 1)]
    rec = {"run_id": run_id, "method": "gov_mask_tf5", "rule": rule, "decision": list(decision),
           "rules_test": rules, "lam": None, "C": None,
            "avg_test_acc": R[-1].mean() * 100, "plasticity": np.diag(R).mean() * 100,
            "avg_forgetting": np.mean(fgt) * 100, "avg_val_acc": Rv[-1].mean() * 100, "val_forgetting": None,
            "routing_confusion": conf, "final_acc_task": (R[-1] * 100).tolist(),
            "acc_with_task_id": R_tid[-1].mean() * 100, "forgetting_with_task_id": np.mean(fgt_tid) * 100,
            "task_inference_acc": tinf, "units_per_task": dict(zip(order, gov.k_hist)), "acc_matrix_test": R.tolist()}
    return (rec, (model, stats, gov)) if keep else rec


# ============================================================================ Hugging Face export (gov_mask_tf5)
CIFAR100_NAMES = (
    "apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus butterfly camel can castle "
    "caterpillar cattle chair chimpanzee clock cloud cockroach couch crab crocodile cup dinosaur dolphin elephant "
    "flatfish forest fox girl hamster house kangaroo keyboard lamp lawn_mower leopard lion lizard lobster man "
    "maple_tree motorcycle mountain mouse mushroom oak_tree orange orchid otter palm_tree pear pickup_truck pine_tree "
    "plain plate poppy porcupine possum rabbit raccoon ray road rocket rose sea seal shark shrew skunk skyscraper snail "
    "snake spider squirrel streetcar sunflower sweet_pepper table tank telephone television tiger tractor train trout "
    "tulip turtle wardrobe whale willow_tree wolf woman worm").split()
assert len(CIFAR100_NAMES) == 100
STAT_KEYS = {"maha": ["L"], "rmaha": ["L", "G0"], "fmaha": ["F"], "fproto": ["FP"], "mmaha": ["M"], "msp": [],
             "ffecam": ["FC"], "fqda": ["Q"], "fppca": ["PP"], "flse": ["F"], "fcos": ["FN"]}


def _raw_keys(rule, vote):
    comps = (vote or []) if rule == "vote" else [rule]
    return sorted({PART_KEY[p] for r in comps for p in r.split("+")})


LOADER_SRC = r'''"""gov_mask_tf5 (TOPO-2026): task-free continual image classifier, Split CIFAR-100 (10 tasks x 10 classes),
frozen Gemma-4-E4B features, NO task ID at test time. SOMALA - https://sovereign-machine-lab.ai/

    from load_gov_mask_tf5 import GovMaskTF5CIFAR
    m = GovMaskTF5CIFAR.from_dir("frankmorales2020/TOPO2026-gov_mask_tf5-taskfree-CIFAR100-10tasks")
    names = m.predict([pil_image, ...])          # runs Gemma once per image (HF_TOKEN in the environment)
    ids, task = m.predict_features(X)            # X: cached Gemma features of the view in the config (cfg["view"])

Routing: each task scores the image with its own summary statistics (class means / prototypes + shrunk
covariance; z-scored with its validation statistics); the most familiar task wins; its head gives the class.
When the rule uses frozen features only, an image needs the frozen features + ONE adapter pass (chosen task).
"""
import os, json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
#<VIEW_SRC>

PART_KEY = {"maha_cal": "maha", "rmaha_cal": "rmaha", "msp": "msp", "fmaha_cal": "fmaha", "fmaha": "fmaha",
            "mmaha_cal": "mmaha", "mmaha": "mmaha", "fproto_cal": "fproto", "fproto": "fproto"}
PLAIN = ("fmaha", "mmaha", "fproto", "ffecam", "fqda", "fppca", "flse", "fcos")
for _k in PLAIN[3:]:
    PART_KEY[_k] = PART_KEY[_k + "_cal"] = _k
OWN = {"maha", "rmaha", "msp"}                 # scores that need each task's own adapter pass


class GovMaskTF5CIFAR:
    def __init__(self, cfg, T, device=None):
        self.cfg = cfg
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.T = {k: (v.to(self.dev) if k == "owner" else v.float().to(self.dev)) for k, v in T.items()}
        self.tasks = [(t, c) for t, c in cfg["tasks"]]
        self.names = cfg["class_names"]
        self.rule, self.vote = cfg["rule"], cfg.get("vote")
        self.comps = self.vote if self.rule == "vote" else [self.rule]
        self.keys = sorted({PART_KEY[p] for r in self.comps for p in r.split("+")})
        own = self.T["owner"]
        self.masks = [((own >= 0) & (own <= i)).float() for i in range(len(self.tasks))]
        self.vlm = None

    @classmethod
    def from_dir(cls, path, device=None):
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download
            path = snapshot_download(path, token=os.environ.get("HF_TOKEN"))
        cfg = json.load(open(os.path.join(path, "gov_mask_config.json")))
        return cls(cfg, load_file(os.path.join(path, "model.safetensors")), device)

    def _enc(self, X, i):
        T, d = self.T, X.shape[1]
        h = F.gelu(F.linear(F.layer_norm(X, (d,), T["adapter.norm.weight"], T["adapter.norm.bias"]),
                            T["adapter.down.weight"], T["adapter.down.bias"])) * self.masks[i]
        return X + F.linear(h, T["adapter.up.weight"], T["adapter.up.bias"])

    def _head(self, Z, t):
        return F.linear(Z, self.T[f"heads.{t}.weight"], self.T[f"heads.{t}.bias"])

    def _maha(self, z, t, key):
        return torch.cdist(z @ self.T[f"stats.{t}.{key}.W"], self.T[f"stats.{t}.{key}.muW"]).min(1).values

    def _raw(self, i, X, M):
        t, cls = self.tasks[i]
        raw, lab = {}, None
        if OWN & set(self.keys):
            Z = self._enc(X, i)
            c, k = F.softmax(self._head(Z, t), -1).max(1)
            lab = torch.as_tensor(cls, device=self.dev)[k]
            if "maha" in self.keys or "rmaha" in self.keys:
                d = self._maha(Z, t, "L")
                raw["maha"] = d
                if "rmaha" in self.keys:
                    raw["rmaha"] = d ** 2 - self._maha(Z, t, "G0") ** 2
            if "msp" in self.keys:
                c = c.clamp(1e-6, 1 - 1e-6)
                raw["msp"] = -(torch.log(c) - torch.log1p(-c))
        if "fmaha" in self.keys:
            raw["fmaha"] = self._maha(X, t, "F")
        if "fproto" in self.keys:
            raw["fproto"] = self._maha(X, t, "FP")
        if "mmaha" in self.keys:
            raw["mmaha"] = self._maha(M, t, "M")
        T = self.T
        for k, s in (("ffecam", "FC"), ("fqda", "Q")):
            if k in self.keys:
                mu, W = T[f"stats.{t}.{s}.mu"], T[f"stats.{t}.{s}.W"]
                D = torch.stack([((X - mu[c]) @ W[c]).pow(2).sum(1) for c in range(len(mu))], 1)
                if f"stats.{t}.{s}.add" in T:
                    D = D + T[f"stats.{t}.{s}.add"]
                raw[k] = D.min(1).values
        if "fppca" in self.keys:
            g = lambda n: T[f"stats.{t}.PP.{n}"]
            R = X[:, None, :] - g("mu")[None]
            proj = R @ g("U")
            r2 = R.pow(2).sum(-1) - proj.pow(2).sum(-1)
            raw["fppca"] = ((proj.pow(2) / g("lam")).sum(-1) + r2.clamp(min=0) / g("sigma2")).min(1).values
        if "flse" in self.keys:
            D2 = torch.cdist(X @ T[f"stats.{t}.F.W"], T[f"stats.{t}.F.muW"]).pow(2)
            raw["flse"] = -torch.logsumexp(-D2 / 2, 1)
        if "fcos" in self.keys:
            raw["fcos"] = self._maha(X / X.norm(dim=1, keepdim=True).clamp(min=1e-6), t, "FN")
        return raw, lab

    @staticmethod
    def _score(rule, z, raw):
        if rule in PLAIN:
            return -raw[rule]
        return sum(-z[PART_KEY[p]] for p in rule.split("+"))

    @torch.no_grad()
    def predict_features(self, X, M=None, standardized=False, batch=4096):
        """X: (n, d) Gemma hidden-state-24 features (M: hidden state 12, only for "mmaha" rules).
        Returns (global CIFAR-100 class ids, chosen task index), numpy."""
        X = torch.as_tensor(X).float().to(self.dev)
        M = None if M is None else torch.as_tensor(M).float().to(self.dev)
        if not standardized:
            X = (X - self.T["feat_mu"]) / self.T["feat_sd"]
            if M is not None and "mmaha" in self.keys:
                M = (M - self.T["mid_mu"]) / self.T["mid_sd"]
        if "mmaha" in self.keys and M is None:
            raise ValueError("this rule needs middle-layer features M (view %s)" % self.cfg.get("mid_view", "hs12"))
        P, C = [], []
        n = len(self.tasks)
        K, w = self.cfg.get("decision", [1, "head"])
        CLS = torch.as_tensor([c for _, c in self.tasks], device=self.dev)
        for s in range(0, len(X), batch):
            Xb, Mb = X[s:s + batch], (None if M is None else M[s:s + batch])
            sc = {r: [] for r in self.comps}
            for i, (t, _) in enumerate(self.tasks):
                raw, _ = self._raw(i, Xb, Mb)
                cal = self.cfg["cal"][t]
                z = {k: (raw[k] - cal[k][0]) / cal[k][1] for k in self.keys}
                for r in self.comps:
                    sc[r].append(self._score(r, z, raw))
            S = {r: torch.stack(v, 1) for r, v in sc.items()}
            if self.rule == "vote":
                J = torch.stack([S[r].argmax(1) for r in self.comps], 1)
                S = F.one_hot(J, n).sum(1).float() + 0.5 * F.one_hot(J[:, 0], n).float()
            else:
                S = S[self.rule]
            nb = len(Xb)
            if K == 1 and w == "head":                     # fast path: one adapter pass, the chosen task only
                j = S.argmax(1)
                pred = torch.empty(nb, dtype=torch.long, device=self.dev)
                for u in j.unique().tolist():
                    sel = (j == u).nonzero().squeeze(1)
                    t, cls = self.tasks[u]
                    k = self._head(self._enc(Xb[sel], u), t).argmax(1)
                    pred[sel] = torch.as_tensor(cls, device=self.dev)[k]
            else:                                          # K candidate tasks: −FeCAM d²/2 + w·log p(class | head)
                keep = torch.zeros_like(S, dtype=torch.bool).scatter_(1, S.topk(min(K, n), 1).indices, True)
                tot = []
                for i, (t, _) in enumerate(self.tasks):
                    lp = F.log_softmax(self._head(self._enc(Xb, i), t), -1)
                    if w == "head":
                        tot.append(lp)
                    else:
                        mu, W = self.T[f"stats.{t}.FC.mu"], self.T[f"stats.{t}.FC.W"]
                        D = torch.stack([((Xb - mu[c]) @ W[c]).pow(2).sum(1) for c in range(len(mu))], 1)
                        tot.append(-D / 2 + (w * lp if w else 0.0))
                tot = torch.stack(tot, 1).masked_fill(~keep[:, :, None], -float("inf")).reshape(nb, -1)
                idx = tot.argmax(1)
                pred, j = CLS.reshape(-1)[idx], idx // CLS.shape[1]
            P.append(pred.cpu()); C.append(j.cpu())
        return torch.cat(P).numpy(), torch.cat(C).numpy()

    # ---- raw images -> Gemma features (same model, prompt, layer and pooling as training)
    def _load_vlm(self):
        name, tok = self.cfg["feature_model"], os.environ.get("HF_TOKEN")
        try:
            from unsloth import FastVisionModel
            model, proc = FastVisionModel.from_pretrained(name, load_in_4bit=True, token=tok)
            FastVisionModel.for_inference(model)
        except Exception:
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
            model = AutoModelForImageTextToText.from_pretrained(
                name, torch_dtype=torch.bfloat16, device_map="auto", token=tok,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))
            proc = AutoProcessor.from_pretrained(name, token=tok)
        model.eval()
        self.vlm = (model, proc)

    @torch.inference_mode()
    def features(self, images, batch=16):
        if self.vlm is None:
            self._load_vlm()
        model, proc = self.vlm
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.cfg["prompt"]}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        view = self.cfg.get("view", "hs%d" % self.cfg.get("hidden_state_index", 24))
        views = [view] + ([self.cfg.get("mid_view", "hs12")] if "mmaha" in self.keys else [])
        ctx, out = ViewCtx(model, proc, views), []
        for s in range(0, len(images), batch):
            r, _ = forward_views(model, proc, prompt, [im.convert("RGB") for im in images[s:s + batch]], views, ctx)
            out.append([torch.cat([r[p].float() for p in view_parts(v)], 1) for v in views])     # as cached
        ctx.close()
        X = torch.cat([o[0] for o in out])
        return X, (torch.cat([o[1] for o in out]) if len(views) > 1 else None)

    def predict(self, images):
        """PIL images -> CIFAR-100 class names (no task ID)."""
        X, M = self.features(list(images))
        ids, _ = self.predict_features(X, M)
        return [self.names[i] for i in ids]
'''


LOADER_SRC = LOADER_SRC.replace("#<VIEW_SRC>", VIEW_SRC)


def _pooling_text(v):
    out = []
    for p in view_parts(v):
        if p == "vis":
            out.append("vision-encoder output, mean-pooled")
            continue
        g = _VRE.match(p)
        layer = "last hidden state" if g.group(1) == "L" else f"hidden state {g.group(1)}"
        out.append(layer + {None: ", mean over all tokens", "img": ", mean over image tokens",
                            "last": ", last token"}[g.group(2)])
    return " + ".join(out)


VIEW_POOLING = {FEATURE_VIEW: _pooling_text(FEATURE_VIEW)}


def export_gov_mask_tf5(model, stats, gov, rec, choice, out):
    from safetensors.torch import save_file
    os.makedirs(out, exist_ok=True)
    rule, vote = choice["rule"], choice.get("vote")
    dec = list(choice.get("decision", [1, "head"]))
    keys = _raw_keys(rule, vote)
    a, own = model.adapter, gov.owned().float()
    T = {"adapter.norm.weight": a.norm.weight, "adapter.norm.bias": a.norm.bias,
         "adapter.down.weight": a.down.weight * own[:, None], "adapter.down.bias": a.down.bias * own,
         "adapter.up.weight": a.up.weight * own[None, :], "adapter.up.bias": a.up.bias, "owner": gov.owner,
         "feat_mu": NORM["mu"], "feat_sd": NORM["sd"]}
    if "mmaha" in keys:
        T["mid_mu"], T["mid_sd"] = NORM["mid_mu"], NORM["mid_sd"]
    sk = sorted({s for k in keys for s in STAT_KEYS[k]} | ({"FC"} if dec[1] != "head" else set()))
    for t, _ in TASKS:
        T[f"heads.{t}.weight"], T[f"heads.{t}.bias"] = model.heads[t].weight, model.heads[t].bias
        for s in sk:
            for name, v in stats[t][s].items():
                T[f"stats.{t}.{s}.{name}"] = v
    save_file({k: v.detach().contiguous().cpu() for k, v in T.items()}, os.path.join(out, "model.safetensors"))
    cfg = {"name": "gov_mask_tf5", "benchmark": "Split CIFAR-100, 10 tasks x 10 classes, task-free (no task ID)",
           "feature_model": MODEL_NAME, "view": FEATURE_VIEW, "mid_view": MID_VIEW, "prompt": PROMPT,
           "pooling": VIEW_POOLING.get(FEATURE_VIEW, "see VIEW_SRC in the loader"),
           "adapter_dim": ADAPTER_DIM, "tasks": [[t, c] for t, c in TASKS], "class_names": CIFAR100_NAMES,
           "rule": rule, "vote": vote, "decision": dec, "fecam_gamma": FECAM_GAMMA[0], "score_keys": keys, "stat_keys": sk,
           "cal": {t: {k: stats[t]["cal"][k] for k in keys} for t, _ in TASKS},
           "units_per_task": rec["units_per_task"], "seed": SEED + rec["run_id"],
           "run": {k: rec[k] for k in ("avg_test_acc", "plasticity", "avg_forgetting", "acc_with_task_id",
                                       "final_acc_task", "task_inference_acc")}}
    json.dump(cfg, open(os.path.join(out, "gov_mask_config.json"), "w"), indent=1)
    open(os.path.join(out, "load_gov_mask_tf5.py"), "w").write(LOADER_SRC)
    write_readme(out, cfg)
    mb = os.path.getsize(os.path.join(out, "model.safetensors")) / 2 ** 20
    print(f"   📦 exported to {out} (model.safetensors {mb:.0f} MB, rule {rule}, statistics {sk})")
    return cfg


def verify_export(out, rec):
    """Reload with the shipped loader from RAW features (as a user would) and compare with the run, task by task."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("load_gov_mask_tf5", os.path.join(out, "load_gov_mask_tf5.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    t0 = time.time()
    m = mod.GovMaskTF5CIFAR.from_dir(out)
    diffs = []
    for j, (t, _) in enumerate(TASKS):
        X, Mx, y = DATA[t]["test"]
        Xr = X * NORM["sd"].to(device) + NORM["mu"].to(device)
        Mr = None if Mx is None or "mmaha" not in m.keys else Mx * NORM["mid_sd"].to(device) + NORM["mid_mu"].to(device)
        p, _ = m.predict_features(Xr, Mr)
        diffs.append(abs(float((torch.as_tensor(p, device=device) == y).float().mean() * 100) - rec["final_acc_task"][j]))
    ok = max(diffs) <= EXPORT_TOL_PTS
    fast = not (mod.OWN & set(m.keys)) and list(m.cfg.get("decision", [1, "head"])) == [1, "head"]
    print(f"   🔁 reload check: max per-task difference {max(diffs):.2f} points (limit {EXPORT_TOL_PTS}) "
          f"{'✅' if ok else '❌'} | {time.time() - t0:.1f}s for {sum(len(DATA[t]['test'][2]) for t, _ in TASKS)} images"
          + (" | fast routing (frozen features + one adapter pass)" if fast else ""))
    return ok, max(diffs)


def summary_rows(state):
    rows = []
    for m in METHODS:
        rs = [r for r in state["results"] if r["method"] == m]
        if rs:
            f = lambda xs: f"{np.mean(xs):.2f} ± {np.std(xs, ddof=1) if len(xs) > 1 else 0:.2f}"
            rows.append((m, f([r["avg_test_acc"] for r in rs]), f([r["avg_forgetting"] for r in rs]),
                         f([b_final(r) for r in rs]), f"{sum(map(certified, rs))}/{len(rs)}", len(rs)))
    return rows


def write_readme(out, cfg, rows=None):
    run = cfg["run"]
    label = {"hope_cms": "HOPE-like (CMS, after Behrouz et al. 2025)", "ewc": "EWC", "si": "SI", "bp": "bp", "fecam": "FeCAM",
             "replay": "replay", "gov_mask_tf5": "**gov_mask_tf5**"}
    tab = ""
    if rows:
        tab = ("\n## Benchmark (test, no task ID, mean ± sd over seeds)\n\n| Method | ACC | FGT | Last task | "
               "TOPO-2026 | Seeds |\n|---|---|---|---|---|---|\n"
               + "\n".join(f"| {label.get(m, m)} | {a} | {f} | {l} | {c} | {n} |" for m, a, f, l, c, n in rows)
               + "\n\nAll methods: same frozen features, same adapter width, same seeds (123-127). "
                 "TOPO-2026 certification: last task ≥ 85 % and FGT ≤ 10 %.\n")
    txt = f"""---
license: apache-2.0
tags: [continual-learning, catastrophic-forgetting, task-free, class-incremental, cifar-100, topo-2026]
---
# TOPO-2026 gov_mask_tf5: task-free Split CIFAR-100 (10 tasks)

SOMALA - https://sovereign-machine-lab.ai/ (Frank Morales Aguilera)

A continual image classifier that learned the 100 CIFAR-100 classes as 10 tasks of 10 classes, one after another,
and classifies **without a task ID** among all 100 classes.

* Features: frozen `{cfg['feature_model']}`, feature view `{cfg['view']}` ({cfg['pooling']}), prompt "{cfg['prompt']}".
* Adapter: x + up(GELU(down(LN x))), {cfg['adapter_dim']} units. Each task owns units chosen by CBP contribution
  utility (Dohare et al. 2024), frozen after its task (forgetting with task ID = 0); one 10-way head per task.
  Units per task: {cfg['units_per_task']}.
* Task-free routing: every task keeps only summary statistics of its own training features (no images): class means /
  k-means prototypes + Ledoit-Wolf shrunk covariance, scores z-scored by the task's validation statistics. Rule
  (chosen on validation): `{cfg['rule']}`{' (components ' + str(cfg['vote']) + ')' if cfg['rule'] == 'vote' else ''};
  decision: the {cfg.get('decision', [1, 'head'])[0]} most familiar task(s) stay candidates, class score
  {'= the task head' if cfg.get('decision', [1, 'head'])[1] == 'head' else '= −FeCAM distance²/2 + ' + str(cfg['decision'][1]) + ' · log p(class | task head)'}
  (FeCAM shrinkage γ = {cfg.get('fecam_gamma', 1.0):g}, chosen on validation).

## This model (seed {cfg['seed']}, test)
ACC {run['avg_test_acc']:.2f} % | PLAST {run['plasticity']:.2f} % | FGT {run['avg_forgetting']:.2f} % |
ACC with task ID {run['acc_with_task_id']:.2f} % | last task {run['final_acc_task'][-1]:.2f} %
{tab}
## Use
```python
from huggingface_hub import snapshot_download
import sys; p = snapshot_download("{HF_REPO_ID}"); sys.path.insert(0, p)
from load_gov_mask_tf5 import GovMaskTF5CIFAR
m = GovMaskTF5CIFAR.from_dir(p)
print(m.predict([pil_image]))        # loads Gemma once (gated: HF_TOKEN in the environment)
```
`predict_features(X)` takes cached Gemma features directly.
"""
    open(os.path.join(out, "README.md"), "w").write(txt)


def hf_upload(out, files=None):
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    api.create_repo(HF_REPO_ID, private=HF_PRIVATE, exist_ok=True)
    if files:
        for f in files:
            api.upload_file(path_or_fileobj=os.path.join(out, f), path_in_repo=f, repo_id=HF_REPO_ID)
    else:
        api.upload_folder(folder_path=out, repo_id=HF_REPO_ID, ignore_patterns=["__pycache__/*", "*.pyc"])
    print(f"   ☁️  uploaded {files or 'model'} → https://huggingface.co/{HF_REPO_ID}")


def do_export(state, rec, kept, save):
    model, stats, gov = kept
    export_gov_mask_tf5(model, stats, gov, rec, state["choice"]["gov_mask_tf5"], EXPORT_DIR)
    ok, diff = verify_export(EXPORT_DIR, rec)
    state["export"] = {"run_id": rec["run_id"], "dir": EXPORT_DIR, "verified": ok, "max_diff": diff,
                       "repo": HF_REPO_ID, "uploaded": False}
    save()
    if not ok:
        print("   ⚠️ reload check failed: not uploaded")
    elif HF_REPO_ID and HF_TOKEN:
        hf_upload(EXPORT_DIR)
        state["export"]["uploaded"] = True
        save()
    elif HF_REPO_ID:
        print("   (HF_TOKEN not set: saved locally only; set it and rerun to upload)")


# ============================================================================ main
def b_final(r):
    return np.array(r["acc_matrix_test"])[-1, -1] * 100


def certified(r):
    return b_final(r) >= CERT_ACC and r["avg_forgetting"] <= CERT_FGT


def holm(ps):
    """Holm-Bonferroni adjusted p-values (same order as ps)."""
    m, idx = len(ps), np.argsort(ps)
    adj, run = np.empty(m), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    global DATA, TASKS, FECAM_GAMMA
    if EXTRACT_MODE:
        probe_views()
        return
    os.makedirs(SAVE_DIR, exist_ok=True)
    TASKS = make_cifar_tasks(N_TASKS, SEED)
    feats = smoke_features() if SMOKE else get_features()
    DATA = build_data(feats)
    has_mid = DATA[TASKS[0][0]]["train"][1] is not None
    rules_list = TF5_RULES + (MID_RULES if has_mid else []) + ["vote"]
    t0_ = TASKS[0][0]
    print(f"\n📌 Split CIFAR-100: {N_TASKS} tasks × {100 // N_TASKS} classes (class order: seed {SEED}) | each task: "
          f"train {len(DATA[t0_]['train'][2])} / val {len(DATA[t0_]['val'][2])} / test {len(DATA[t0_]['test'][2])} | "
          f"feature dim {DATA[t0_]['train'][0].shape[1]} | mid-layer features: {'yes' if has_mid else 'no'}")
    for t, c in TASKS:
        print(f"   {t}: classes {c}")
    state = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {"choice": {}, "table": {}, "results": [],
                                                                        "routing_version": ROUTING_VERSION}
    if state.get("routing_version", 1) != ROUTING_VERSION:      # new routing: redo gov_mask_tf5 (and FeCAM: γ grid)
        redo = ["gov_mask_tf5"] + (["fecam"] if ROUTING_VERSION >= 3 else [])
        old = [r for r in state["results"] if r["method"] in redo]
        state.setdefault("previous_routing", []).append({"version": state.get("routing_version", 1),
                                                         "choice": {m: state["choice"].pop(m, None) for m in redo},
                                                         "table": {m: state["table"].pop(m, None) for m in redo},
                                                         "results": old, "export": state.pop("export", None)})
        state["results"] = [r for r in state["results"] if r["method"] not in redo]
        state["routing_version"] = ROUTING_VERSION
        print(f"\n🔄 routing v{ROUTING_VERSION}: {', '.join(redo)} re-chosen on validation and rerun "
              f"({len(old)} earlier result(s) kept under 'previous_routing'); other methods stay saved")

    def save():
        json.dump(state, open(RES_PATH, "w"), indent=1)

    # ---- choices on VALIDATION (seed offset 999)
    for m, v in FIXED_CHOICES.items():
        state["choice"].setdefault(m, v)
    grids = {"ewc": ("lam", LAMBDA_GRID), "si": ("lam", LAMBDA_GRID), "hope_cms": ("C", CMS_PERIODS)}
    for m, (key, grid) in grids.items():
        if m not in METHODS or m in state["choice"]:
            continue
        tab = state["table"].setdefault(m, {})
        print(f"\n🎛️  {m}: {key} on VALIDATION (final mean val acc, all seen classes)")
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
    if ("fecam" in METHODS or "gov_mask_tf5" in METHODS) and "fecam" not in state["choice"]:
        tab = state["table"].setdefault("fecam", {})
        print("\n🎛️  FeCAM shrinkage γ (γ1 = γ2) on VALIDATION (final mean val acc); gov_mask_tf5's ffecam uses the same γ")
        for g in FECAM_GAMMA_GRID:
            if str(g) in tab:
                continue
            FECAM_GAMMA = (g, g)
            t0 = time.time()
            r = run_fecam(999, verbose=False)
            tab[str(g)] = [r["avg_val_acc"], r["val_forgetting"]]
            print(f"   γ={g:g}: val ACC {r['avg_val_acc']:6.2f}% | val FGT {r['val_forgetting']:6.2f}% | {time.time() - t0:.0f}s")
            save()
        state["choice"]["fecam"] = float(max(tab, key=lambda k: tab[k][0]))
        print(f"   → γ = {state['choice']['fecam']:g}")
        save()
    if "fecam" in state["choice"]:
        FECAM_GAMMA = (state["choice"]["fecam"], state["choice"]["fecam"])
    if "gov_mask_tf5" in METHODS and "gov_mask_tf5" not in state["choice"]:
        print("\n🧪 gov_mask_tf5 on VALIDATION: budgets with the best val accuracy, then rule + decision (K, w)")
        t0 = time.time()
        rv, units, trials, best = run_gov_mask_tf5(999, None, rule=None, rules_list=rules_list)
        state["choice"]["gov_mask_tf5"] = {"rule": best["rule"], "budgets": units, "vote": rv["vote"]["components"],
                                           "decision": [best["K"], best["w"]], "gamma": FECAM_GAMMA[0]}
        state["table"]["gov_mask_tf5"] = dict(rv, budget_trials=trials, best=best)
        print(f"   → units {units} (total {sum(units.values())} of {ADAPTER_DIM}) | rule {best['rule']} | "
              f"K={best['K']} w={best['w']} (val ACC {best['val_acc']:.2f}%) | γ={FECAM_GAMMA[0]:g} | {time.time() - t0:.0f}s")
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
                kw = {"lam": state["choice"][m]} if m in ("ewc", "si") else (
                    {"C": int(state["choice"][m])} if m == "hope_cms" else {})
                print(f"\n▶ seed {SEED + rid} | {m} {kw if kw else ''}" + (f"(γ={FECAM_GAMMA[0]:g})" if m == "fecam" else ""))
                t0 = time.time()
                if m == "gov_mask_tf5":
                    c = state["choice"][m]
                    print(f"   (rule {c['rule']}, decision K={c['decision'][0]} w={c['decision'][1]}, γ={c['gamma']:g}, "
                          f"units {c['budgets']})")
                    want = EXPORT and rid == EXPORT_RUN and not state.get("export")
                    r = run_gov_mask_tf5(rid, c["budgets"], rule=c["rule"], rules_list=rules_list,
                                         vote_comps=c.get("vote"), keep=want, decision=tuple(c["decision"]))
                    if want:
                        r, kept = r
                else:
                    r = run_fecam(rid) if m == "fecam" else run_sequence(rid, m, **kw)
                r["seconds"] = round(time.time() - t0)
                state["results"].append(r)
                save()
                if m == "gov_mask_tf5" and want:
                    do_export(state, r, kept, save)
                    del kept
            if "task_inference_acc" in r:
                ti = r["task_inference_acc"]
                print(f"   task inference (%): " + " ".join(f"{t}={ti[t]:.0f}" for t, _ in TASKS)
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
        r, kept = run_gov_mask_tf5(EXPORT_RUN, c["budgets"], rule=c["rule"], rules_list=rules_list,
                                   vote_comps=c.get("vote"), verbose=False, keep=True,
                                   decision=tuple(c["decision"]))
        do_export(state, r, kept, save)
        del kept
    ex = state.get("export")
    if ex and ex.get("verified") and not os.path.exists(os.path.join(EXPORT_DIR, "gov_mask_config.json")):
        print(f"\n   (export folder not found at {EXPORT_DIR}: model card on HF left unchanged)")
    elif ex and ex.get("verified"):                     # model card: results over all finished seeds
        write_readme(EXPORT_DIR, json.load(open(os.path.join(EXPORT_DIR, "gov_mask_config.json"))), summary_rows(state))
        if HF_REPO_ID and HF_TOKEN:
            if ex.get("uploaded"):
                hf_upload(EXPORT_DIR, files=["README.md"])
            else:                                       # token added after the export: upload everything now
                hf_upload(EXPORT_DIR); ex["uploaded"] = True; save()

    # ---- summary
    from scipy.stats import ttest_rel
    by = {m: sorted([r for r in state["results"] if r["method"] == m], key=lambda r: r["run_id"]) for m in METHODS}
    print("\n" + "=" * 80 + "\n📊 SPLIT CIFAR-100, 10 TASKS, TEST, no task ID (mean ± sd over seeds)\n" + "=" * 80)
    print(f"   {'method':13} {'ACC':>14} {'PLAST':>14} {'FGT':>14} {'ACC w/ task ID':>16} {'last':>14} {'TOPO-2026':>10} seeds")
    for m in METHODS:
        rs = by[m]
        if not rs:
            continue
        f = lambda xs: f"{np.mean(xs):6.2f} ± {np.std(xs, ddof=1) if len(xs) > 1 else 0:4.2f}"
        g = lambda k: f([r[k] for r in rs])
        print(f"   {m:13} {g('avg_test_acc'):>14} {g('plasticity'):>14} {g('avg_forgetting'):>14} "
              f"{g('acc_with_task_id'):>16} {f([b_final(r) for r in rs]):>14} {sum(map(certified, rs)):>6}/{len(rs)}    {len(rs)}")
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
    print(f"   {'task':5} " + " ".join(f"{m[:12]:>12}" for m in METHODS if by[m]))
    for j, (t, _) in enumerate(TASKS):
        print(f"   {t:5} " + " ".join(f"{np.mean([r['acc_matrix_test'][-1][j] * 100 for r in by[m]]):12.1f}"
                                   for m in METHODS if by[m]))
    g = by.get("gov_mask_tf5", [])
    if g:
        order = [t for t, _ in TASKS]
        print(f"\n   gov_mask_tf5 task inference (% of each task's images routed to it), mean over seeds:")
        print("   " + " ".join(f"{t}={np.mean([r['task_inference_acc'][t] for r in g]):.0f}" for t in order)
              + f" | forgetting with task ID {np.mean([r['forgetting_with_task_id'] for r in g]):.2f}%"
              + f" | units {g[0]['units_per_task']} | rule {g[0].get('rule')} (validation)")
        C = np.mean([[r["routing_confusion"][t] for t in order] for r in g], 0)
        pairs = sorted(((C[i, j], order[i], order[j]) for i in range(len(order)) for j in range(len(order)) if i != j),
                       reverse=True)[:8]
        print("   most frequent routing confusions (true task → chosen task: test images): "
              + ", ".join(f"{a}→{b} {n:.0f}" for n, a, b in pairs))
        a = {r["run_id"]: r for r in g}
        others = [o for o in METHODS if o != "gov_mask_tf5" and len(set(a) & {r["run_id"] for r in by[o]}) >= 2]
        if others:
            print("\n   paired t-tests (same seeds): gov_mask_tf5 − other | Holm over the compared methods, per metric")
            for k, lab in (("avg_test_acc", "ACC"), ("avg_forgetting", "FGT")):
                rows = []
                for o in others:
                    b = {r["run_id"]: r for r in by[o]}
                    ids = sorted(set(a) & set(b))
                    dd = [a[i][k] - b[i][k] for i in ids]
                    rows.append((o, dd, ttest_rel([a[i][k] for i in ids], [b[i][k] for i in ids]).pvalue))
                adj = holm(np.array([p for _, _, p in rows]))
                for (o, dd, p), ph in zip(rows, adj):
                    better = sum(x > 0 for x in dd) if lab == "ACC" else sum(x < 0 for x in dd)
                    print(f"     {lab} vs {o:9}: mean {np.mean(dd):+6.2f} | gov better in {better}/{len(dd)} seeds "
                          f"| p = {p:.1e} | Holm p = {ph:.1e}")
    print(f"\n   💾 {RES_PATH}")


if __name__ == "__main__":
    main()