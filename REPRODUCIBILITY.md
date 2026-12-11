# Reproducibility

Every number in the paper is written by an evaluation script to `results/<group>.json` (through `tools/record.py`) and
checked by `tools/verify.py` against `results/expected.json`. Figures and LaTeX tables read only from `results/`.
Every command runs from the repository root; runtimes are for one A100 80 GB unless stated.

| Variable | Default | Holds |
|---|---|---|
| `CLRG_DATA` | `data/` | datasets and public checkpoints (`scripts/data/fetch.py`) |
| `CLRG_LOGS` | `logs/` | job logs |
| `CLRG_SCRATCH` | `outputs/scratch/` | temporary image folders for FID |

FID and KID use clean-fid; its Inception weights are fetched once (`fetch.py --only fid_inception`) and read through
`TMPDIR=$CLRG_DATA/fid_refs/tmp`. KID subsets and precision/recall subsampling are seeded, so repeated runs on the same
checkpoints give identical numbers.

## Three levels

| Level | What | Command | Time |
|---|---|---|---|
| 1 | All tables, from trained checkpoints | `scripts/reproduce_tables.sh` | ~1.5 h |
| 1 | Large-scale results (StyleGAN2, Drifting-B, law and floor) | `scripts/reproduce_large_scale.sh`, `scripts/reproduce_drift_fid.sh` | ~2 h |
| – | Check every number | `python tools/verify.py` | seconds |
| 2 | Retrain one arm | one line of `scripts/regen/jobs_*.txt` | minutes |
| 3 | Retrain everything | sections 1–4 below | days on 4 GPUs |

## 1. Data and autoencoders

```bash
python scripts/data/fetch.py --list
python scripts/data/fetch.py --only cifar10 cifar100_tv ffhq128 fid_inception
python experiments/selection/cifar_ae.py --latent-dim 64  --run-root outputs/selection/cifar/ae_d64  --data-root $CLRG_DATA/torchvision
python experiments/selection/cifar_ae.py --latent-dim 128 --run-root outputs/selection/cifar/ae_d128 --data-root $CLRG_DATA/torchvision
python experiments/selection/cifar_ae.py --latent-dim 64  --run-root outputs/selection/cifar/ae_d64_pub100 --data-root $CLRG_DATA/torchvision --fit-on cifar100
python experiments/selection/make_modes.py --ae-dir outputs/selection/cifar/ae_d64/current      # mode labels for the heterogeneity runs
python experiments/selection/ffhq_ae.py  --latent-dim 256 --run-root outputs/selection/ffhq/ae_d256  --data-root $CLRG_DATA/ffhq128/thumbnails128x128
bash scripts/regen/mnist.sh
```

Each trainer writes `<run_root>/<timestamp>_latent<d>/` and points `<run_root>/current` at it. A retrained autoencoder
gives a slightly different latent space, so absolute EMD and FID move by about 1–2 points; orderings, retention,
variance ratios, precision/recall and ρ̄ are stable.

## 2. Generators

`scripts/regen/make_jobs.py` writes one line per trained model with explicit seeds; the lists behind the paper are
committed as `scripts/regen/jobs_*.txt`. `scripts/run_queue.py` runs a list on the local GPUs and skips finished jobs.

```bash
python scripts/run_queue.py scripts/regen/jobs_cifar.txt    --per-gpu 4 --log-dir $CLRG_LOGS/queue_cifar
python scripts/run_queue.py scripts/regen/jobs_ffhq.txt     --per-gpu 4 --log-dir $CLRG_LOGS/queue_ffhq
python scripts/run_queue.py scripts/regen/jobs_appendix.txt --per-gpu 4 --log-dir $CLRG_LOGS/queue_appendix   # then jobs_overlap
python scripts/regen/make_jobs.py --stage appendix2 > scripts/regen/jobs_appendix2.txt   # writes the Dirichlet partitions
python scripts/run_queue.py scripts/regen/jobs_appendix2.txt --per-gpu 4 --log-dir $CLRG_LOGS/queue_appendix2  # then jobs_pub100 (same partitions)
bash scripts/regen/in100.sh                                 # ImageNet-100 federation (encode, 25 clients, pooled, evaluate)
python experiments/selection/fedavg_rounds.py --rounds 3     # multi-round FedAvg baseline
python experiments/selection/ffhq_distill.py                 # ensemble distillation baseline (FFHQ)
```

| Arm type | Flags | What differs between members |
|---|---|---|
| independent | `--init-seed s --data-seed s` | initialisation, training noise, data order |
| shared initialisation | `--init-seed 0 --data-seed s` | training noise, data order |
| CLRG | `--data-seed s` | training noise, data order (W starts at zero) |

Evaluation noise is fixed (`manual_seed(4242)`) for every arm, so arms are compared on identical noise.

## 3. Public generators

| Study | Training | Evaluation |
|---|---|---|
| StyleGAN2 latent spaces (5 domains) | `scripts/selection/train_sg2w.sh`, `train_sg2w_cat.sh`, `domains_sg2w.sh` | `law_across.py`, `plots/make_coupling_figure.py`, `make_sg2_figure.py` |
| Public StyleGAN2s merged directly | none (NVIDIA checkpoints) | `experiments/selection/sg2_indep_merge.py`, `floor_check.py` |
| Drifting-B federation and composition (JAX) | `scripts/backbone/train_single_domain.sh`, `train_fed_k.sh`, `train_noniid*.sh`, `train_nonlinear_*.sh` | `scripts/reproduce_drift_fid.sh`, `experiments/backbone/coupling_law.py` |
| Priming B-160 soup | `third_party/priming/posttrain.py` with `patches/` | `experiments/backbone/priming_soup_eval.py` |
| Nonlinear heads on the shared reference | `scripts/selection/train_head_*.sh` | `head_survival.py`, `head_disjoint_eval.py` |

The StyleGAN2 studies need NVIDIA's code; Drifting-B training and sampling run in a JAX environment (`requirements-jax.txt`, `.venv-jax`); decoding and FID run
in the PyTorch one. Third-party code is fetched into `third_party/` (not tracked) and patched:

```bash
git clone https://github.com/lambertae/drifting third_party/drifting && git -C third_party/drifting apply ../../patches/drifting_jax010_clip.patch
git clone https://github.com/NVlabs/stylegan2-ada-pytorch third_party/stylegan2-ada-pytorch
git clone https://github.com/JaeyeonKim01/priming third_party/priming && git -C third_party/priming apply ../../patches/priming_posttrain_seed_study.patch
cp patches/b160_fast_seed2.yaml third_party/priming/configs/posttrain/      # independent (seed 2) post-training of B-160
python experiments/backbone/test_drift_tangent.py                           # exactness check; run before training
```

## 4. Evaluation → `results/`

| Group(s) | Script |
|---|---|
| `retention`, `kscaling`, `ablation`, `coordinates`, `map_distance`, `federated`, `width` | `experiments/selection/collect_results.py` |
| `realistic` (decoded-image FID/KID, precision, recall) | `realistic_merge_groups.py` |
| `precision_recall`, `ffhq`, `theorem_law`, `variance_mechanism`, `dp_reference`, `rebasin` | the script of the same name |
| `appendix_d64`, `appendix_ffhq`, `appendix_fed2` | `appendix_eval.py --part d64 / ffhq / fed2` |
| `repair_cocktail`, `partial_merge`, `overlap_rule`, `modesplit`, `mixture`, `hybrid`, `phase_diagram`, `headspace` | the script of the same name |
| `federated_general`, `fissionvae`, `in100` | `federated_general.py`, `tools/ingest_fissionvae.py`, `in100_fed_eval.py` |
| `head_survival`, `head_disjoint`, `law_across`, `sg2_indep`, `floor_real` | the script of the same name |
| `coupling_law`, `drift_fid`, `priming_soup` | `experiments/backbone/` |

## 5. Figures and tables

| Output | Script (`plots/`, `tools/`) |
|---|---|
| Figures 1–5, 11 | `figures_main.py` |
| Figure 6 (phase diagram) | `figure_phase.py` |
| Figure 7 (the law in 2-D) | `figure_theorem0.py` |
| Figures 9, 10 (head space) | `figure_headspace.py` |
| Law across scales, diversity floor | `make_law_across.py`, `make_floor_plot.py` |
| Collapse figures and animations | `make_coupling_figure.py`, `make_sg2_figure.py`, `make_interp_anim.py` |
| Federation figures, contributor demo | `make_federation_figure.py`, `make_demo_assets.py` |
| LaTeX numbers (`\res{group/key}`) and tables | `tools/make_tex.py` → `tables/` |

## 6. Tests

```bash
python -m pytest tests -q        # exactness of CLRG merging and composition (CPU, ~10 s)
```
