# ============================================================================
# TOPO-2026 gov_mask (STL-10, 13 tasks): GENERAL INFERENCE TEST FROM HUGGING FACE
#   No Google Drive, no cached features: everything is downloaded and computed here.
#   Runs in Colab, Kaggle, Jupyter or plain Python on a CUDA GPU (~10 GB VRAM).
#
#   What it does
#     1. Downloads the model from the Hub and the STL-10 test set (torchvision, ~2.6 GB).
#     2. Real images -> Gemma feature model (4-bit, like training) -> gov_mask, per task.
#     3. Compares per-task balanced accuracy with the model card.
#          FULL = True : all 8,000 test images (~10-20 min on an L4) -> should match the card
#                        (small differences of a few hundredths are possible on another GPU).
#          FULL = False: N_PER_TASK sampled images per task (quick) -> close to the card,
#                        within sampling noise.
#     4. Optional: classify your own images (IMAGE_PATHS).
#   v3: the image always reaches the feature model. With newer Unsloth/transformers, the v2 loader's
#   processor call returned no image tensor, the model saw the prompt alone, and every task scored 50.00.
#   If the Hub loader is older than v3, this test uses the v3 feature code below, and it stops if the
#   features still look unlike training (standardized SD far from 1).
#
#   Requirements
#     * A Hugging Face token whose account has been granted access to the gated feature model
#       frankmorales2020/gemma-4-e4b-unesco-optimized (request it on that model page).
#       The token is read from Colab Secrets (HF_TOKEN), else the HF_TOKEN environment variable,
#       else your saved `huggingface-cli login`. Never paste the token into this file.
#     * Run in a fresh session/kernel: unsloth must be imported before transformers.
# ============================================================================
import os, sys, io, subprocess, importlib.util, logging, warnings, contextlib

FULL = False                 # True: full test set, exact comparison with the card
N_PER_TASK = 200             # images per task when FULL = False
IMAGE_PATHS = []             # e.g. ["my_cat.jpg"]: your own images to classify
IMAGE_TASK = "I"             # which task to ask about them (I = Cat vs Dog)
REPO = "frankmorales2020/TOPO2026-gov_mask-STL10-13tasks"
DATA_DIR = "./data"
SEED = 0

# ---------------------------------------------------------------- install (only what is missing)
need = [p for p, m in [("unsloth", "unsloth"), ("huggingface_hub", "huggingface_hub"),
                       ("safetensors", "safetensors"), ("scikit-learn", "sklearn"),
                       ("torchvision", "torchvision"), ("bitsandbytes", "bitsandbytes")]
        if importlib.util.find_spec(m) is None]
if need:
    print("installing:", " ".join(need))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])

# ---------------------------------------------------------------- quiet output
os.environ["UNSLOTH_ENABLE_LOGGING"] = "0"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)


@contextlib.contextmanager
def quiet():
    """Hide everything printed inside (Python and C-level). Exceptions still surface."""
    buf = io.StringIO()
    sys.stdout.flush(); sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1); os.dup2(null, 2)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            yield
    finally:
        os.dup2(saved[0], 1); os.dup2(saved[1], 2)
        for fd in saved + [null]:
            os.close(fd)


with quiet():
    import unsloth                  # FIRST: the Gemma feature model is an Unsloth 4-bit save
import torch, numpy as np, torchvision
from huggingface_hub import snapshot_download
from sklearn.metrics import balanced_accuracy_score
try:
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()
except Exception:
    pass

assert torch.cuda.is_available(), "A CUDA GPU is needed for the 4-bit Gemma feature model."
dev = "cuda"


def get_token():
    try:
        from google.colab import userdata          # Colab Secrets
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    return os.environ.get("HF_TOKEN")              # None -> saved `huggingface-cli login`


HF_TOKEN = get_token()
STL = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]  # STL-10 label order

# ---------------------------------------------------------------- model from the Hub
with quiet():
    path = snapshot_download(REPO, token=HF_TOKEN)
sys.path.insert(0, path)
sys.modules.pop("load_gov_mask_stl", None)
import load_gov_mask_stl
from load_gov_mask_stl import GovMaskSTL

# ---------------------------------------------------------------- v3 feature code (if the Hub loader is older)
V3_FEATURES = r'''
class _V3:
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

'''
if not getattr(load_gov_mask_stl, "LOADER_VERSION", "1").startswith("3"):
    _ns = {"torch": torch}
    exec(V3_FEATURES, _ns)
    GovMaskSTL.extract_features = _ns["_V3"].extract_features
    for _m in ("_image_inputs", "_processors", "_processor_without_video", "_to_device"):
        setattr(GovMaskSTL, _m, _ns["_V3"].__dict__[_m])          # __dict__ keeps @staticmethod
    print("   (Hub loader older than v3: using the v3 feature code from this test)")
gm = GovMaskSTL.from_dir(path, device=dev)
cfg = gm.cfg
print(f"✅ loaded {REPO} | seed {cfg['seed']} | width {cfg['adapter_dim']} | "
      f"loader {getattr(load_gov_mask_stl, 'LOADER_VERSION', '1')[:1]}")
print(f"   feature model: {cfg['feature_model']} (gated: your token needs access)")

# ---------------------------------------------------------------- STL-10 test set + feature model
with quiet():
    test = torchvision.datasets.STL10(root=DATA_DIR, split="test", download=True)
y = torch.as_tensor(test.labels).long()
try:
    with quiet():
        gm.extract_features([test[0][0]], token=HF_TOKEN)      # loads Gemma once
except Exception as e:
    sys.exit(f"❌ feature model {cfg['feature_model']}: {type(e).__name__}: {e}\n"
             "   (if it says access/401/403: check that your HF token has been granted access to that gated model)")
print(f"   feature model loaded (4-bit) | STL-10 test images: {len(y)}")


def task_split(t):
    c0 = [STL.index(c) for c in cfg["tasks"][t]["label0"]]
    c1 = [STL.index(c) for c in cfg["tasks"][t]["label1"]]
    m = torch.isin(y, torch.tensor(c0 + c1))
    return torch.nonzero(m).flatten(), torch.tensor(c1)


# images to evaluate: all, or a sample per task (features computed once for the union)
g = torch.Generator().manual_seed(SEED)
pick = {}
for t in cfg["task_order"]:
    idx, _ = task_split(t)
    pick[t] = idx if FULL else idx[torch.randperm(len(idx), generator=g)[:N_PER_TASK]]
need_idx = sorted(set(torch.cat(list(pick.values())).tolist()))
print(f"\n🖼️ extracting Gemma features for {len(need_idx)} images "
      f"({'full test set' if FULL else f'{N_PER_TASK} per task'}) ...")
feats = {}
CH = 256
for s in range(0, len(need_idx), CH):
    ids = need_idx[s:s + CH]
    with quiet():
        f = gm.extract_features([test[i][0] for i in ids], token=HF_TOKEN).float().cpu()
    feats.update(zip(ids, f))
    print(f"   {min(s + CH, len(need_idx))}/{len(need_idx)}", end="\r")
print()

# ---------------------------------------------------------------- features must look like training's
Xall = torch.stack([feats[i] for i in need_idx])
z = (Xall - gm.w["feat_mean"].cpu()) / gm.w["feat_std"].cpu()
print(f"   standardized features: mean {z.mean():+.2f}, sd {z.std():.2f} (training: about 0 and 1)")
if not z.std() < 2.0:
    sys.exit("❌ features unlike training (sd far from 1): the feature model is not seeing the images as in training")

# ---------------------------------------------------------------- per-task accuracy vs card
print(f"\n🧪 per-task balanced accuracy from real images vs the model card")
print(f"   {'task':4} {'name':28} {'n':>5} {'acc %':>7} {'card %':>7} {'diff':>6}")
diffs, accs = [], []
for t in cfg["task_order"]:
    idx, c1 = pick[t], task_split(t)[1]
    X = torch.stack([feats[int(i)] for i in idx])
    yt = torch.isin(y[idx], c1).long()
    p = torch.cat([gm.predict_features(X[i:i + 2048], t).cpu() for i in range(0, len(X), 2048)])
    acc = balanced_accuracy_score(yt.numpy(), p.numpy()) * 100
    card = cfg["test_acc_per_task"][t]
    accs.append(acc); diffs.append(acc - card)
    print(f"   {t:4} {cfg['tasks'][t]['name'][:28]:28} {len(idx):5d} {acc:7.2f} {card:7.2f} {acc - card:+6.2f}")
card_mean = np.mean([cfg["test_acc_per_task"][t] for t in cfg["task_order"]])
print(f"   mean {np.mean(accs):.2f}% vs card {card_mean:.2f}% | max |diff| {max(map(abs, diffs)):.2f} pts")
if FULL:
    ok = max(map(abs, diffs)) <= 0.5
    print("   " + ("✅ matches the card (full test set)" if ok else
                   "❌ differs from the card by more than 0.5 pts: check the feature-model loading"))
else:
    print("   (sample of the test set: differences of ~1-2 pts are sampling noise; set FULL = True for the exact check)")

# ---------------------------------------------------------------- your own images (optional)
if IMAGE_PATHS:
    from PIL import Image
    lab = cfg["tasks"][IMAGE_TASK]
    with quiet():
        p = gm.predict_features(gm.extract_features([Image.open(q) for q in IMAGE_PATHS], token=HF_TOKEN), IMAGE_TASK)
    print(f"\n📷 your images, task {IMAGE_TASK} ({lab['name']}):")
    for q, k in zip(IMAGE_PATHS, p.tolist()):
        print(f"   {q}: {'/'.join(lab['label1'] if k else lab['label0'])}")