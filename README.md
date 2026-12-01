# Owned Units, Frozen Statistics: Eliminating Catastrophic Forgetting With and Without Task Identity

Code and results for the TOPO-2026 paper (Paper 2).

**Frank Morales Aguilera**, BEng, MEng, SMIEEE
Sovereign Machine Laboratory (SOMALA), Montreal, Canada · [sovereign-machine-lab.ai](https://sovereign-machine-lab.ai/)
[frank.morales@sovereign-machine-lab.ai](mailto:frank.morales@sovereign-machine-lab.ai) · ORCID [0009-0003-9528-0745](https://orcid.org/0009-0003-9528-0745)

---

## In one paragraph

**gov_mask** gives each task a small set of units, chosen by a continual-backpropagation utility signal (after Dohare et al., 2024). It trains them with a task head and then freezes them. With task identity, forgetting is exactly 0.00 in every seed, so catastrophic forgetting is solved; PackNet and CLNP reach 0.00 too. **gov_mask_tf5** removes the task identity. Each task keeps only summary statistics of its own training data: class means, k-means prototypes and a Ledoit–Wolf covariance, all computed on frozen features. A routing rule chosen on validation sends each input to the most familiar task. It eliminates catastrophic forgetting without task identity: the remaining FGT of 6–7 comes from routing alone, and with task identity the same models forget nothing. On a stream of 30 binary text tasks, forgetting with task identity stays at zero even when the task boundaries are detected rather than given; the price is about 3 points of accuracy on each new task.

## Main results (test, mean ± sample SD over 5 seeds: 123–127)

**With task identity**

| Benchmark | Method | ACC | FGT |
|---|---|---|---|
| STL-10, 13 tasks | gov_mask | 98.36 ± 0.09 | 0.00 |
| STL-10, 13 tasks | PackNet | 98.30 ± 0.14 | 0.00 |
| STL-10, 13 tasks | CLNP | 98.12 ± 0.17 | 0.00 |
| Text, 13 datasets | gov_mask | 89.64 ± 0.28 | 0.00 |
| Text, 13 datasets | PackNet | 90.79 ± 0.17 | 0.00 |
| Text, 13 datasets | CLNP | 88.60 ± 0.66 | 0.00 |
| Text, 13 datasets | Replay (stores data) | 89.73 ± 0.68 | 2.35 ± 0.54 |

**Without task identity (gov_mask_tf5)**

| Benchmark | ACC | FGT | Last task | TOPO-2026 certified |
|---|---|---|---|---|
| AG News, 2 tasks | 89.47 ± 0.35 | 6.46 ± 0.09 | 87.96 ± 0.62 | 5 of 5 seeds |
| Text, 13 datasets, 126 classes | 75.23 ± 0.26 | 6.67 ± 0.02 | 88.16 ± 0.49 | 5 of 5 seeds |
| Split CIFAR-100, 10 tasks | 81.45 ± 0.07 | 6.90 ± 0.10 | 78.64 ± 0.27 | 0 of 5 seeds |

On both text benchmarks, gov_mask_tf5 is the only tested method certified. On Split CIFAR-100 it has the highest ACC of all tested methods, but its last-task accuracy falls short of certification. The baselines are fine-tuning (bp), EWC, SI, replay, a HOPE-like continuum memory system and, on CIFAR-100, FeCAM.

**Long stream: 30 binary text tasks (Section 6.6)**

| Method | ACC with task ID | FGT with task ID | ACC / FGT without task ID | Units per layer at the end |
|---|---|---|---|---|
| bp (fine-tuning) | 91.18 ± 0.93 | 3.44 ± 0.74 | — | — |
| CBP (Dohare et al., 2024) | 91.91 ± 0.67 | 2.54 ± 0.75 | — | — |
| gov_mask (boundaries given) | 90.48 ± 0.36 | 0.00 | 68.81 ± 2.12 / 2.81 ± 0.54 | 730 ± 129 |
| full (boundaries detected) | 89.60 ± 1.53 | 0.03 ± 0.01 | 68.29 ± 2.33 / 2.82 ± 0.89 | 357 ± 343 |

Both of our methods forget less than bp and CBP in every seed (Holm p ≤ 0.0033). The price is plasticity: in the last 10 positions they learn each new task 2.8–3.7 points less well (Holm p ≤ 0.0045). No method loses plasticity over the 30 tasks, but the stream returns to datasets it has seen, so this says nothing about long streams of unrelated tasks. `full` detects task boundaries from frozen features alone: 143 of 145 boundaries over 5 seeds, with no false alarms. The two it misses are Subjectivity followed by Rotten Tomatoes or SST-2, which share the same movie-review source.

**TOPO-2026 certification:** a seed is certified when last-task accuracy ≥ 85 AND FGT ≤ 10. The method must still learn and must keep what it learned.

## Repository contents

| File | What it is |
|---|---|
| `topo_stl10_packnet_clnp.py` | Section 5.1 |
| `Study8-text-packnet-clnp.py` | Section 5.2 |
| `topo_agnews2_taskfree_tf5.py` | Section 6.1 |
| `study7-item7.py` | Sections 6.2 and 6.4 |
| `study6-cifar100.py` | Section 6.3 |
| `study10-Topo-agnews2-sutton.py` | Section 6.5 |
| `study11-Topo-text-longstream.py` | Section 6.6 |
| `test_gov_mask_stl_hf_general.py` | Test of the released STL-10 model on real images |
| `limit_shared_source.py` | Section 6.2: shared texts and upper bounds on routing |
| `results_5.1_stl10_taskid.json` | Results of Section 5.1: all nine STL-10 methods, 5 seeds |
| `results_5.2_text_taskid_all.json` | Results of Section 5.2: all nine methods, 5 seeds (8-GPU run) |
| `results_text_taskid.json` | Results of gov_mask in Section 5.2 (earlier Colab run, same numbers) |
| `results_tf5_bench.json` | Results of Section 6.1 |
| `results_6.2_text13_taskfree.json` | Results of Section 6.2 |
| `results_6.3_cifar100_taskfree.json` | Results of Section 6.3: all seven methods, 5 seeds |
| `results_limit_shared_source.json` | Shared texts and routing bounds (Section 6.2) |
| `results_topo-text-longstream.json` | Results of Section 6.6 |
| `pnas_manuscript.pdf`, `pnas_manuscript.tex` | PNAS version of the paper (5 pages) |
| `pnas_si.pdf`, `pnas_si.tex` | *SI Appendix* of the PNAS version (Tables S1–S23), built from the results files above |
| `pnas-new.cls`, `pnasresearcharticle.sty`, `widetext.sty` | PNAS LaTeX class files; build each PDF with two `pdflatex` runs |

## Scripts

There is one script per benchmark. Each script trains every method of its section on the same data, frozen backbone and seeds.

| Paper section | Script | Setting | Backbone (frozen) | Methods |
|---|---|---|---|---|
| 5.1 | `topo_stl10_packnet_clnp.py` | STL-10, 13 binary tasks, task ID | Gemma-4-E4B features | gov_mask, PackNet, CLNP, replay, gov_utility, EWC, SI, bp |
| 5.2 | `Study8-text-packnet-clnp.py` | Text, 13 datasets, task ID | Qwen2.5-0.5B | gov_mask, PackNet, CLNP, replay; with `TOPO_ALL=1` also frozen, bp, CBP, gov_utility, cbp_gov |
| 6.1 | `topo_agnews2_taskfree_tf5.py` | AG News, 2 tasks, task-free | Qwen2.5-0.5B | bp, EWC, SI, replay, HOPE-like (CMS), gov_mask_tf5 |
| 6.2, 6.4 | `study7-item7.py` | Text, 13 datasets, task-free | Qwen2.5-0.5B | bp, EWC, SI, replay, HOPE-like (CMS), gov_mask_tf5 |
| 6.2 | `limit_shared_source.py` | Text, 13 datasets: shared texts and routing bounds (no continual training) | Qwen2.5-0.5B | frozen-feature logistic regression, word/character n-gram SVM |
| 6.3 | `study6-cifar100.py` | Split CIFAR-100, task-free | Gemma-4-E4B vision tower | bp, EWC, SI, replay, HOPE-like (CMS), FeCAM, gov_mask_tf5 |
| 6.5 | `study10-Topo-agnews2-sutton.py` | AG News, 2 tasks, the Sutton study | Qwen2.5-0.5B | oracle, stream, stream_release, full |
| 6.6 | `study11-Topo-text-longstream.py` | 30-task text stream, boundaries detected | Qwen2.5-0.5B | bp, CBP, gov_mask, full |
| — | `test_gov_mask_stl_hf_general.py` | Test of the STL-10 gov_mask model from the Hub, on real images | Gemma-4-E4B (4-bit) | — |

The HOPE-like baseline is a Continuum Memory System after Behrouz et al. (2025). It is not the full HOPE architecture, which has no official code. CBP uses the authors' own code (github.com/shibhansh/loss-of-plasticity), cloned at a pinned commit.

## Data

All data are public and are downloaded by the scripts from the Hugging Face Hub (images: torchvision).

| Task | Hub dataset |
|---|---|
| AG News | `fancyzhx/ag_news` |
| SST-2 | `SetFit/sst2` |
| DBpedia-14 | `fancyzhx/dbpedia_14` |
| Emotion | `dair-ai/emotion` |
| Enron spam | `SetFit/enron_spam` |
| IMDB | `stanfordnlp/imdb` |
| TREC (coarse labels) | `SetFit/TREC-QC` |
| BBC News | `SetFit/bbc-news` |
| Subjectivity | `SetFit/subj` |
| Yelp polarity | `fancyzhx/yelp_polarity` |
| Banking77 | `PolyAI/banking77` |
| Rotten Tomatoes | `cornell-movie-review-data/rotten_tomatoes` |
| Amazon polarity | `fancyzhx/amazon_polarity` |
| STL-10, CIFAR-100 | torchvision |

The 30-task stream of Section 6.6 draws binary class pairs from the first 12 (Banking77 has too few texts per class).

## Released models (Hugging Face)

| Model | Setting |
|---|---|
| [TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks](https://huggingface.co/frankmorales2020/TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks) | Text, 13 tasks, without task identity (seed 123) |
| [TOPO2026-gov_mask-STL10-13tasks](https://huggingface.co/frankmorales2020/TOPO2026-gov_mask-STL10-13tasks) | STL-10, 13 tasks, with task identity (seed 124, chosen on validation) |

**Use the task-free text model** (no task ID; it picks the task and the label):

```python
from huggingface_hub import hf_hub_download
import sys, os
path = hf_hub_download("frankmorales2020/TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks", "load_gov_mask_tf5.py")
sys.path.insert(0, os.path.dirname(path))
from load_gov_mask_tf5 import GovMaskTF5
m = GovMaskTF5.from_dir("frankmorales2020/TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks")   # downloads the base model too
print(m.predict(["Stocks rallied after the earnings report.", "What a wonderful film!"]))
```

Each prediction gives the chosen task, its name, the label and the label name.

**Test the STL-10 model** with `test_gov_mask_stl_hf_general.py`. It needs no Drive and no cached features: it downloads the model and the STL-10 test images, computes the Gemma features, and compares per-task balanced accuracy with the model card (`FULL = True`: all 8,000 test images, which should match the card; `FULL = False`: a quick sample). It runs on a CUDA GPU with about 10 GB, in a fresh session (Unsloth must be imported before `transformers`). Use this test rather than the loader's own `extract_features`: with recent Unsloth/`transformers`, the loader on the Hub (v2) gets a tokenizer without image processing and silently computes text-only features. The test carries the corrected feature code (v3), which always passes the image to the feature model (checked on 2,254 test images: mean 98.10% vs 98.39% on the card). The Gemma feature model `frankmorales2020/gemma-4-e4b-unesco-optimized` is gated: request access on its page, and use a token from that account.

## Running

**Requirements:** Python 3.10+, a CUDA GPU with bf16 (A100/H100 class for the text benchmarks), and these packages:

```
pip install torch transformers datasets scikit-learn scipy numpy safetensors huggingface_hub
```

The STL-10 and CIFAR-100 scripts also need `torchvision`, and the Gemma backbone loads with Unsloth or plain `transformers`.

**Hugging Face token.** The scripts read the token, and never contain it:
- in Colab, from Secrets: add `HF_TOKEN` under the key icon;
- elsewhere, from the environment: `export HF_TOKEN=...` in the terminal or `~/.bashrc` (with `chmod 600 ~/.bashrc`).

**Run a benchmark:**

```
python study11-Topo-text-longstream.py
```

In Colab, the scripts save their results to Google Drive under `MyDrive/TOPO2026/`. Elsewhere they save to a folder next to the script. Every script is resumable: finished runs are saved after each seed and printed as "(saved)" when the script is run again.

**Switches:**

| Variable | Scripts | Effect |
|---|---|---|
| `TOPO_SMOKE=1` | all but 5.1 | Tiny random model and synthetic data: tests the code in minutes, on CPU |
| `TOPO_ALL=1` | `Study8-text-packnet-clnp.py` | Every method of both Section 5.2 tables in one run, per seed, into `topo_text_5.2_all/results.json`; nothing read from earlier runs, nothing exported |
| `TOPO_ITEM=6` | `study7-item7.py` | Section 6.2 (default: Section 6.4, the top-K decision) |
| `TOPO_METHODS=gov_mask` | `Study8-text-packnet-clnp.py`, `study11-Topo-text-longstream.py` | Runs only the listed methods |
| `TOPO_GPUS=8` | `Study8-text-packnet-clnp.py` | Multi-GPU: one process per GPU, methods split by expected cost; the parent prepares the data, model and CBP code once, waits for every part (logs in `part_i/log.txt`) and merges them into one `results.json`. Same seeds give the same results as one process |
| `TOPO_SAVE_DIR=path` | `Study8-text-packnet-clnp.py` | Saves results to this folder instead of the default |
| `TOPO_MERGE=dir1,dir2` | `Study8-text-packnet-clnp.py` | Merges the `results.json` of these folders into the save folder (e.g. to redo the merge of a multi-GPU run from its `part_i` folders, with `TOPO_GPUS` unset); runs found there are never retrained, and only runs missing from all of them are trained |
| `EXPORT_ONLY` (in the file) | `topo_stl10_packnet_clnp.py` | `True` skips training and only exports the model; set `False` to run the benchmark |

**Section 5.2, both tables, on 8 GPUs** (8× A100-SXM4-80GB: 7.1 h, against about 50 h estimated on one A100 40GB):

```
TOPO_GPUS=8 TOPO_ALL=1 python Study8-text-packnet-clnp.py
```

The run is bound by CPU (one core per process), so each GPU is about half used.

The 5.1 script runs in Colab only, because it mounts Google Drive.

## Protocol

- **Seeds:** 123–127 for every test run.
- **Validation:** every hyperparameter (λ for EWC and SI, C for the HOPE-like baseline, unit budgets, routing rule, detection threshold) is chosen on validation under seed offset 999, never on test.
- **Metrics (test, %):** ACC is the mean final accuracy over all tasks; PLAST is the mean accuracy on each task right after learning it; FGT is the mean, over all tasks but the last, of best earlier accuracy minus final accuracy.
- **Statistics:** mean ± sample SD (n − 1); paired t-tests over seeds, Holm-corrected per metric.
- **Results files:** every script writes one `results.json` with every accuracy matrix, every validation grid and every routing rule tried. Eight are in this repository:
  - `results_5.1_stl10_taskid.json` (Section 5.1): all nine STL-10 methods, 5 seeds, with accuracy matrices, effective ranks and the gov_mask budget trials;
  - `results_5.2_text_taskid_all.json` (Section 5.2): all nine methods (frozen, bp, CBP, gov_utility, cbp_gov, PackNet, CLNP, replay, gov_mask), 5 seeds, with accuracy matrices, the λ grid of gov_utility and the gov_mask budgets;
  - `results_text_taskid.json` (Section 5.2): the gov_mask runs, 5 seeds, with accuracy matrices, per-task budgets and the validation trials behind them;
  - `results_tf5_bench.json` (Section 6.1): 5 seeds of all six methods, with the chosen λ, C and routing rule;
  - `results_6.2_text13_taskfree.json` (Section 6.2): 5 seeds of all six methods, with the chosen routing rule and per-task budgets, and the record of the released model (seed 123);
  - `results_6.3_cifar100_taskfree.json` (Section 6.3): 5 seeds of all seven methods, with the chosen λ, C, γ and routing rule;
  - `results_limit_shared_source.json` (Section 6.2): verbatim texts shared between tasks, and per-task routing of two classifiers trained on all 13 tasks at once (upper bounds on routing);
  - `results_topo-text-longstream.json` (Section 6.6): 5 seeds, all four methods, with the segment log of each `full` run (which true tasks each detected segment holds, and which segments were taken as returning tasks).

## Limitations

- **Routing among similar tasks** is what remains without task identity. On 13 text tasks, SST-2, Rotten Tomatoes and Subjectivity are built from the same review sentences (15–41% of each one's test texts appear verbatim in another's data). Even classifiers trained on all 13 tasks at once route only 51–55% of these three tasks' texts correctly (gov_mask_tf5: 39%; chance 33%), so most of that confusion is set by the data. The gaps that remain open are Rotten Tomatoes (11% against 46–54% for the bounds) and IMDB and Yelp texts claimed by Amazon (78% and 92% against 96% and 97–99%). On CIFAR-100, visually similar classes cap the last task at about 78.6.
- **Capacity:** units of stored tasks are never released by gov_mask. On the 30-task stream it holds 576–864 of 4,864 units per layer at the end; longer streams will need smaller budgets or shared units.
- **Boundary detection:** in one seed of Section 6.6, a boundary found one batch late let the next task (Amazon, after Yelp) pass as a returning task, and it was never learned (33.5 on that task). A label rule that counts only the classes holding most of a segment's batches would block this; it is not tested here.

## Dedication

To Keith J. Worsley and Alan C. Evans, whose work on the statistics of brain maps taught that a score means something only against its own baseline.

## Citation

```bibtex
@misc{morales2026ownedunits,
  author = {Morales Aguilera, Frank},
  title  = {Owned Units, Frozen Statistics: Eliminating Catastrophic Forgetting With and Without Task Identity},
  year   = {2026},
  note   = {Sovereign Machine Laboratory (SOMALA). Code: https://github.com/frank-morales2020/PNAS2026}
}
```
