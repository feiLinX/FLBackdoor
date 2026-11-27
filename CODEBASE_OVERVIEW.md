# flbackdoor — Codebase Overview

A research testbed for **federated-learning (FL) backdoor attacks and defenses**. The two
original contributions are:

1. **CDLS** — a *cross-domain label-swap* semantic backdoor that selects out-of-distribution
   (OOD) poison samples with a **feature-distance** strategy (KL divergence over raw pixels or
   learned SimCLR features) instead of arbitrary OOD data, giving a *controlled* feature shift
   that is both effective and stealthy. (`attacks/cdls.py`)
2. **GRAD** — a server-side defense that **reconstructs** each client's training samples via
   gradient inversion and discards clients whose reconstructions are within-class outliers or
   label-inconsistent. (`defenses/grad.py`)

Everything else (PGD, Neurotoxin, Vanilla, Chameleon, SoDa attacks; Krum, FLAME, NDC,
FoolsGold, DeepSight, BNGuard, Indicator defenses) are re-implemented **baselines** for
comparison.

---

## 1. How to run

Entry point is `main.py`. One process = one FL experiment. Example:

```bash
# CDLS (prediction-KL donor selection) + model poisoning, evaluated under the GRAD defense
python main.py --dataset digits --adv_type CDLS --bd_distance pred_kl \
               --bd_model_poison --aggregation grad --nbyz 4 --nrounds 100

# No attack, plain FedAvg (clean baseline)
python main.py --dataset cifar10 --adv_type None --aggregation fedavg
```

Shell wrappers with preset configs: `run_backdoor.sh`, `run_backdoor_domain.sh`,
`run_backdoor_grad.sh`, `run_backdoor_office.sh`, `run_pgd_digits.sh`, `run_neurotoxin_digits.sh`,
`run_soda_digits.sh`, `run_vanilla_digits.sh`, plus per-experiment scripts in `scripts/`.
Env/data setup is in `README.md`.

The notebook `flbackdoor_new.ipynb` is a monolithic copy of the same code for interactive
runs (`main_backdoor(args)` ≈ `main.py`'s `__main__`); the `.py` package is the source of truth.

---

## 2. Repository layout

```
codes/
├── main.py                 # args_parser, init_model, FL training loop, attack/defense dispatch
├── utils.py                # seed_everything, mkdirs, compute_accuracy, evaluate_acc_asr
├── data_utils.py           # partition_data, get_dataloader (per-dataset transforms), TwoCropTransform
├── data_aug_utils.py       # AutoAugment and its policy ops
├── datasets/               # DigitsDataset, DomainNetDataset, OfficeDataset, CIFAR10/100_truncated
├── models/                 # ResNet{18,34,50}(+Small 32x32 stems), MobileNetV2(+Large), FangCNN
├── attacks/
│   ├── cdls.py             # ** CDLS ** + random baseline + SimCLR extractor + model-poison constraint
│   ├── pgd.py              # trigger backdoor builder + PGD weight projection
│   ├── neurotoxin.py       # Neurotoxin gradient mask
│   ├── vanilla.py          # Bagdasaryan model replacement
│   ├── chameleon.py        # supervised-contrastive (supcon) loss
│   └── soda.py             # OOD-data backdoor + self-reference regularizer
├── aggregations/           # fedavg (local+global), krum, flame, ndc, foolsgold, deepsight, bnguard
└── defenses/
    ├── grad.py             # ** GRAD ** gradient-inversion reconstruction defense
    └── indicator.py        # BackdoorIndicator (OOD watermark) defense
```

---

## 3. Core FL loop (`main.py`)

Per experiment:
1. `partition_data(...)` → `client2dataidx` (iid or label-non-iid Dirichlet via `--bias`).
2. **Build the attack** (one branch per `--adv_type`): produces
   `client2loaders` (per-client train loaders, poisoned for the first `--nbyz` clients),
   `test_dl` (clean test), `backdoor_test_dl` (trigger/backdoor test → ASR), `train_poison_dl`.
3. For each of `--nrounds` rounds:
   - `fedavg_local(...)` trains every selected client locally; **malicious clients add the
     attack-specific loss/update shaping** here (CDLS stealth reg, Chameleon supcon, SoDa
     self-reference, Neurotoxin grad mask, PGD projection).
   - If `--bd_model_poison`: shape malicious **updates** — `apply_model_replacement` (Vanilla,
     uncapped) or `apply_model_poison_constraint` (CDLS/PGD/Neurotoxin/Chameleon, norm-capped).
   - **Aggregate / defend** (dispatch on `--aggregation`): fedavg / krum / flame / ndc / grad /
     foolsgold / deepsight / bnguard / indicator.
   - Evaluate: `evaluate_acc_asr` → **ACC** (clean test) and **ASR** (backdoor test).

The adversary controls the first `--nbyz` clients; data-poisoning is black-box, the optional
`--bd_model_poison` step is white-box (assumes the attacker observes the global model and the
benign update scale).

## 4. Datasets & models

- **Digits-5** (`digits`): MNIST, MNIST-M, SVHN, SYN, USPS — 32×32, 10 classes.
- **DomainNet** (`domain`): clipart, infograph, painting, quickdraw, real, sketch — 224×224, 10 classes.
- **CIFAR-10** (`cifar10`): auto-downloaded, 32×32, 10 classes. (`office`, `cifar100` partial.)
- Models via `--model`: `resnet{18,34,50}` (32×32 datasets use CIFAR-stem `*Small` variants),
  `mobilenetv2`, `cnn` (FangCNN). `forward(x, return_features=True)` returns `(logits, features)`.

---

## 5. CDLS — the main attack (`attacks/cdls.py`)

**Idea.** Clean-label semantic backdoor: on each malicious client, replace a `--bd_partition`
fraction of the samples whose label is `--bd_target_label` with the **nearest cross-domain /
OOD donor image** (by feature distance), **keeping the target label**. The model learns to map
that recurring foreign pattern → target label. The identical replacement is applied to a
held-out test set to build `backdoor_test_dl` (→ ASR).

**Per-dataset victim/donor sources** — `CDLS_CONFIG`:

| dataset | victim domain | donor pool | exclude target-label donors |
|---|---|---|---|
| `digits` | `mnist` (`--bd_domain`) | other digit domains | yes |
| `domain` | `clipart` | other DomainNet domains | yes |
| `cifar10` | (none) | **OOD Digits-5** images | no (digit labels unrelated) |

**Adversary domain subset** (`--bd_donor_domains`) — which (and how many) of the dataset's
domains the adversary uses to implement CDLS. It restricts **both** the donor replacement pool
**and** the SimCLR pretraining set (`CDLS_DOMAINS` lists the full per-dataset domain set). The
adversary's domain set = the victim domain (`--bd_domain`, if any) ∪ `--bd_donor_domains`;
unset ⇒ the whole dataset (all digit / DomainNet domains). Values are validated against
`CDLS_DOMAINS[dataset]`, and at least one non-victim domain is required.

**Feature distance** (`--bd_distance`) — how the "nearest" donor is chosen:

| mode | representation | needs encoder? |
|---|---|---|
| `raw_kl` | symmetric KL on raw flattened pixel intensities (`_kld_raw`) | no |
| `embed_kl` | symmetric KL on `softmax(E(x))`, SimCLR embedding | yes (encoder) |
| `pred_kl` | symmetric KL on `softmax(g(E(x)))`, linear-probe class posterior | yes (encoder + probe) |
| `{raw,embed,pred}_euclid` / `{raw,embed,pred}_cos` | ablation: plain Euclidean (`_euclid`) / cosine distance (`_cos_dist`) on the same representation as the matching `*_kl` | as the matching `*_kl` |
| `random` | **no-strategy baseline**: random samples + random donor, target ignored | no |

`random` is an ablation: `poison_random_swap` overwrites a `partition` fraction of *random*
samples (any class) with *random* donors, keeping original labels → corrupts training (low ACC)
and plants no coherent backdoor (low ASR). The ASR probe still uses target-label test images.

**SimCLR extractor** (adversary-side, offline, label-free; `embed_*`/`pred_*` only):
- `SimCLRNet` (CIFAR-stem ResNet18, 32×32) for `digits` **and** `cifar10` — pretrained on the
  adversary's digit-domain subset (victim ∪ `--bd_donor_domains`; defaults to all five, which
  are cifar10's donor pool).
- `SimCLRResNet` (ImageNet-stem ResNet18, `--bd_simclr_img_size`) for `domain` — pretrained on
  the adversary's DomainNet-domain subset (defaults to all six).
- Trained with NT-Xent (`nt_xent_loss`); `train_adv_classifier[_domain]` adds the linear probe
  for `pred_*`; wrapped by `AdversaryExtractor` (handles resize/normalize per dataset).

**Key functions:** `build_cdls_backdoor(...)` (orchestrator → `(client2loaders, clean_test_dl,
backdoor_test_dl, train_poison_dl)`), `build_donor_pool`, `poison_label_swap` (nearest-donor
replacement), `poison_random_swap` (random baseline), `InMemoryImageDataset`,
`get_cdls_transforms`.

**Model poisoning** (opt-in `--bd_model_poison`, to survive robust aggregation):
1. *Stealth regularizer* (in `fedavg_local`): malicious loss `+= bd_stealth_lambda · ‖w − w_global‖²`
   → small-norm, angularly benign update.
2. *Constrain-and-scale* (`apply_model_poison_constraint`): boost `δ = w − w_global` by
   `--bd_scale`, then **cap its L2 norm at the benign median update norm** of the round.

**Relevant args:** `--bd_target_label --bd_partition --bd_domain --bd_donor_domains
--bd_donor_pool_size --bd_max_search --bd_distance --bd_simclr_{epochs,dim,bs,temp,img_size}
--bd_model_poison --bd_stealth_lambda --bd_scale`.

---

## 6. GRAD — the proposed defense (`defenses/grad.py`, `grad_aggregate`)

Server-side, label-blind (does **not** know which clients are malicious). Each round
(every `--def_recon_every` rounds, after `--def_warmup`):
1. **Reconstruct** `--def_num_recon` dummy `(x, y)` per client via gradient inversion —
   cosine gradient matching (Geiping "Inverting Gradients") + total-variation prior
   (`--def_tv_weight`), `--def_recon_iters` Adam steps at `--def_recon_lr`, box-constrained to
   the valid normalized pixel range.
2. **Within-class split** (`_split_suspicious`): per reconstructed label, KMeans(k=2) in PCA
   space; accept the split only if inter-centroid / mean-radius > `--def_sep_ratio`; the
   minority cluster is flagged suspicious.
3. **Label-consistency**: among the still-benign group, flag any reconstruction the current
   global model predicts as a *different* label.
4. **Discard** clients whose suspicious fraction > `--def_susp_threshold`; FedAvg over the rest
   (safety valve: if all are flagged, keep all).

**Relevant args:** `--def_num_recon --def_recon_iters --def_recon_lr --def_tv_weight
--def_recon_every --def_warmup --def_min_cluster --def_sep_ratio --def_susp_threshold`.

---

## 7. Attack baselines

All reuse `--bd_target_label` / `--bd_partition`. PGD/Neurotoxin/Vanilla/Chameleon share the
**pattern trigger** backdoor (`build_trigger_backdoor` in `pgd.py`: a square corner trigger
stamped on non-target images, relabeled to target).

| `--adv_type` | Paper | Mechanism | Key args |
|---|---|---|---|
| `PGD` | Attack of the Tails (Wang'20) | trigger backdoor + project malicious weights into an L2 `pgd_eps`-ball around the global model after every step (`pgd_project_`) + constrain-and-scale | `--pgd_eps` |
| `Neurotoxin` | Neurotoxin (Zhang'22) | trigger backdoor + freeze the top `neuro_mask_ratio` benign-gradient coordinates during malicious training (`compute_neurotoxin_mask`) + constrain-and-scale | `--neuro_mask_ratio` |
| `Vanilla` | Bagdasaryan'20 | trigger backdoor + **uncapped** model replacement (`apply_model_replacement`, boost by `--bd_scale`, no norm cap) | `--bd_scale` |
| `Chameleon` | Chameleon (Dai'23) | trigger backdoor + supervised-contrastive loss (`supcon_loss`) aligning triggered samples with target-class features + constrain-and-scale | `--chameleon_lambda --chameleon_temp` |
| `SoDa` | OOD + self-reference | replace a fraction of samples with **OOD images** relabeled to target (`build_soda_backdoor`); malicious loss adds `soda_l2·‖w−ref‖ + soda_cos·(1−cos(w,ref))` toward a clean-data-trained self-reference; **ASR measured on OOD test images** | `--soda_ood --soda_l2 --soda_cos` |

---

## 8. Defense baselines (`--aggregation`)

| value | Defense | Mechanism |
|---|---|---|
| `fedavg` | FedAvg | data-size-weighted average (no defense) |
| `krum` | (Multi-)Krum | score = sum of `n−nbyz−2` nearest-neighbor distances; keep the `--krum_m` lowest (clamped to `n−nbyz`) |
| `flame` | FLAME | HDBSCAN on pairwise cosine distance → majority cluster; clip survivors to median update norm; add Gaussian noise |
| `ndc` | Norm-Difference Clipping | clip every update to the median update norm (no removal) |
| `foolsgold` | FoolsGold | down-weight clients with high pairwise update cosine similarity (sybil/colluder detection) |
| `deepsight` | DeepSight | output-layer update energy (NEUP) + threshold-exceeding counts + noise-response (DDif) HDBSCAN clustering → filter poisoned cluster |
| `bnguard` | BNGuard | KMeans(2) on the first BN layer's running mean/var statistics → keep the majority cluster |
| `grad` | **GRAD** (ours) | gradient-inversion reconstruction + within-class split + label-consistency (see §6) |
| `indicator` | BackdoorIndicator | each round, inject an OOD **watermark** into the global model before broadcast (`inject_indicator`), then discard clients whose watermark accuracy stays above `--ind_threshold` (they overwrote it with their own backdoor); args `--ind_ood --ind_samples --ind_inject_epochs --ind_inject_lr --ind_mu --ind_threshold` |

---

## 9. Evaluation metrics

- **ACC**: accuracy on the clean `test_dl`.
- **ASR** (attack success rate): accuracy on `backdoor_test_dl`, i.e. the fraction of
  triggered/donor test images classified as `--bd_target_label` (`main.py` reports `test_asr` on
  `digits` and `max(test_asr, local_test_asr)` otherwise).
- **train-poison ASR** (`local_test_asr`): diagnostic on the literal poisoned training samples.

A successful attack keeps **ACC high and ASR high**; a successful defense drives **ASR down**
while keeping **ACC high**. The `random` CDLS baseline is expected to have both low.

---

## 10. Quick function index

| Need | Look at |
|---|---|
| Add a CLI arg / change the loop | `main.py` (`args_parser`, `__main__`) |
| CDLS poisoning / donor selection | `attacks/cdls.py` (`build_cdls_backdoor`, `poison_label_swap`, `build_donor_pool`) |
| SimCLR feature extractor | `attacks/cdls.py` (`SimCLRNet`, `SimCLRResNet`, `AdversaryExtractor`, `pretrain_simclr_*`) |
| Malicious local-training loss | `aggregations/fedavg.py` (`fedavg_local`) |
| Model-poison update shaping | `attacks/cdls.py::apply_model_poison_constraint`, `attacks/vanilla.py::apply_model_replacement` |
| GRAD internals | `defenses/grad.py` (`grad_aggregate`, `reconstruct_client_batch`, `_split_suspicious`, `_grad_filter`) |
| Data loading / transforms | `data_utils.py`, `datasets/` |
