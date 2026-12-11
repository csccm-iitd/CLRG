<div align="center">

# From Collapse to Composition
### Canonical Generators for Weight-Space Merging

**Sawan Kumar · Souvik Chakraborty** · IIT Delhi · AAAI 2027

<a href="#"><img src="assets/badges/paper.svg" alt="arXiv: coming soon"></a>&nbsp;
<a href="project_page/index.html"><img src="assets/badges/project.svg" alt="Project page"></a>&nbsp;
<a href="https://colab.research.google.com/github/csccm-iitd/CLRG/blob/main/notebooks/quickstart.ipynb"><img src="assets/badges/colab.svg" alt="Open in Colab"></a>&nbsp;
<a href="project_page/assets/clrg_story.mp4"><img src="assets/badges/video.svg" alt="Video: 2 min"></a>

<img src="project_page/assets/schematic.webp" width="100%" alt="(a) Averaging the weights of two standard generators collapses their output to the mean. (b) CLRG generators share a Gaussian optimal-transport reference and frozen random features; only a linear head is trained, so the average of two heads stays in the model family.">

</div>

**TL;DR.** Averaging the weights of two independently trained generators usually produces the mean image, not a better
generator. We show why: a training loss fixes *which* images a generator makes but never *which noise makes which image*,
and averaging acts on that coupling. The spread an average keeps is $(1+(k-1)\bar\rho)/k$, where $\bar\rho$ is the
members' agreement on the same noise. **CLRG** fixes the coupling by construction (a shared reference, frozen public
features and a trainable linear head), so averaging its weights is exactly averaging its functions.

## Highlights

<table>
<tr>
<td width="50%"><img src="project_page/assets/interp_sg2.webp" width="100%" alt="Weight interpolation between two public StyleGAN2 face generators dissolves the faces; CLRG faces stay intact."></td>
<td width="50%"><img src="project_page/assets/interp_cats.webp" width="100%" alt="Weight interpolation between two standard cat generators melts into one ghost cat; CLRG cats stay unchanged."></td>
</tr>
<tr>
<td align="center"><sub>Walking the weights between two independently trained public StyleGAN2s (top) and two CLRG generators (bottom).</sub></td>
<td align="center"><sub>Standard cat generators (top) melt into one ghost halfway; CLRG (bottom) does not move.</sub></td>
</tr>
</table>

- **A predictive law.** $\bar\rho$ predicts how much diversity a merge keeps before you merge; it matches measurements
  from small MLPs to 133M-parameter one-step generators.
- **A guarantee for nonlinear models.** The diversity kept by a weight average is at least
  $\sqrt{(1+(k-1)\bar\rho)/k}-\Delta$, where $\Delta$ is its distance from the output average.
- **Exactness, and its price.** Exact merging for every pair of models forces the model to be affine in its trainable
  parameters, even at one fixed weight; CLRG is the minimal such construction.
- **One-round federation.** Clients that share only a seed and per-class statistics train once, and the server
  averages; no gradients or data are exchanged.

## Gallery

<table>
<tr>
<td width="50%"><img src="project_page/assets/toggle.webp" width="100%" alt="Four contributors to a 133M-parameter one-step generator switched on and off; the merged model changes accordingly, on identical noise."></td>
<td width="50%"><img src="project_page/assets/coupling_dog.webp" width="100%" alt="Standard dog generators collapse when averaged; CLRG dog generators stay diverse."></td>
</tr>
<tr>
<td align="center"><sub>Switching four contributors on and off in a 133M-parameter one-step generator: the server just averages their weights.</sub></td>
<td align="center"><sub>Model 1, model 2, their weight average. Standard (top) collapses; CLRG (bottom) keeps every sample.</sub></td>
</tr>
</table>

<p align="center"><img src="project_page/assets/fig_federation_kniid_dog.webp" width="92%" alt="Four dog clients, each trained on one coat colour, paint the same noise in their own colouring; their one-round average looks like a model trained on all the data."><br>
<sub>Four clients each see one coat colour; one round of weight averaging gives the population (FID 103.7; trained on all data 101.5).</sub></p>

## Quickstart

```bash
git clone <this repository> clrg && cd clrg
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q                  # exactness checks, CPU, ~10 s
jupyter lab notebooks/quickstart.ipynb     # collapse vs composition on a 2-D toy, CPU, ~3 min
```

The core model is about forty lines (`CLRG` in `experiments/selection/merge_mmd_train.py`):

```python
from merge_mmd_train import CLRG, bures_sqrt

g = CLRG(num_classes=10, noise_dim=64, latent_dim=64, feat_width=2048, feat_seed=0)   # public seed
g.set_reference_bures(mu, bures_sqrt(cov))          # public per-class moments
x = g(noise, labels)                                # mu_c + Sigma_c^{1/2} noise + W_c phi(noise, c)
# merge k clients: average their W (exactly their functions)
```

## Reproduce the paper

The paper's tables are regenerated, and checked, from this repository. Every reported number goes through `tools/record.py` into `results/*.json`; `tools/verify.py` compares them with
`results/expected.json` and prints pass or fail.

| Level | What | Command | Time (1 A100) |
|---|---|---|---|
| 1 | Tables from checkpoints | `scripts/reproduce_tables.sh` | ~1.5 h |
| 1 | Large-scale results | `scripts/reproduce_large_scale.sh`, `scripts/reproduce_drift_fid.sh` | ~2 h |
| – | Check every number | `python tools/verify.py` | seconds |
| 2 | Retrain one arm | `experiments/selection/merge_mmd_train.py` (flags in `scripts/regen/jobs_*.txt`) | minutes per model |
| 3 | Regenerate everything | [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | days |

<details>
<summary><b>Data and checkpoints</b></summary>

```bash
export CLRG_DATA=data
python scripts/data/fetch.py --only cifar10 ffhq128 fid_inception      # resumable, multi-connection
huggingface-cli download Skr02/CLRG --local-dir .                        # trained checkpoints and samples (outputs/)
git clone https://github.com/NVlabs/stylegan2-ada-pytorch third_party/stylegan2-ada-pytorch   # public StyleGAN2 studies
```

Public generators used in the large-scale study (StyleGAN2-ADA, Drifting-B, Priming) are downloaded from their official
releases by `scripts/data/fetch.py`; they are not redistributed here.
</details>

## Repository

```
experiments/selection/   CLRG and baselines, autoencoders, every evaluation
experiments/backbone/    merging fine-tunes of a frozen Drifting-B generator (JAX), Priming evaluation
notebooks/               quickstart
plots/                   paper and project-page figures
results/                 every reported number (JSON) and expected values
tools/                   record.py, verify.py, ingestion of training-time metrics
scripts/                 reproduction entry points, data download, job lists
project_page/            project website
video/                   explainer video (Manim scenes, narration)
```

## Third-party code

| | License | Use |
|---|---|---|
| [Drifting Models](https://github.com/lambertae/drifting) (fetched, not tracked) | MIT | Drifting-B backbone and loss |
| [Priming Models](https://github.com/JaeyeonKim01/priming) (fetched, not tracked) | Apache-2.0 | coupling study on released checkpoints |
| [StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch) (fetched, not tracked) | NVIDIA Source Code License (non-commercial) | public generators and latent spaces |
| [clean-fid](https://github.com/GaParmar/clean-fid) | MIT | FID and KID |

## Citation

```bibtex
@inproceedings{kumar2027collapse,
  title     = {From Collapse to Composition: Canonical Generators for Weight-Space Merging},
  author    = {Kumar, Sawan and Chakraborty, Souvik},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). Third-party models and code keep their own licenses.
