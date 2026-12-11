# Camera-ready results

Scripts behind the result groups added for the AAAI-27 camera-ready. Each writes `results/<group>.json` through
`tools/record.py`; `tools/verify.py` checks them against `results/expected.json`. Run from the repository root on a GPU node.

| Group | Script | What it measures |
|---|---|---|
| `cr_dp_std` | `cr_dp_std.py` | Tab. A11: DP release of the moments, mean and std over the 3 noise draws (same runs as `dp_reference`) |
| `cr_ffhq_pixfid` | `cr_ffhq_pixel_fid.py` | Tab. 2 pixel FID on FFHQ (clean-FID, n=5000, 4-model merges, 5 runs) |
| `cr_fig1_stats` | `cr_fig1_stats.py DOM` | Fig. 1 and gallery statistics on the StyleGAN2-W generators (std ratio, P/R in W) |
| `cr_new_kmerge` | `cr_new_kmerge_train.sh`, `cr_new_kmerge_eval.py` | Merging up to 64 AFHQ-cat generators into one: kept variance and P/R against the variance law |
| `cr_new_unlearn` | `cr_new_unlearn_train.sh` (runs `cr_new_unlearn_prep.py`), `cr_new_unlearn_eval.py`, `cr_new_unlearn_attr.py` | Exact unlearning by subtracting one client's head (AFHQ-cat) |
| `cr_sd_regen`, `cr_sd_sub`, `cr_t11`, `cr_t3_cifar` | `ingest_merge_tables.py` | Spreads and FIDs for Tab. 1, 2, A7, A8 and the public-encoder table, from the run logs |
| `cr_t5_activation` | `t5_activation_pr.py` | Tab. A14: activation-matching Re-Basin, P/R |
| `cr_t1_derived` | `t1_record_derived.py` | Variance-law floors and group shares (reads `logs/group_shares_*.log`) |
| `identity_check` | `t14_identity_check.py` | RMS map distance vs inner-product correlation (Theorem 2 identity) |
| `story_maps`, `story_weights` | `story_compute.py` | Per-layer and per-map merge statistics for the story figures |
| `story_law` | `make_story_law.py` | One derived number for the variance-law figure |
| `story_coupling2d` | `cr_story_coupling2d.py` | 2-D ring: noise-to-sample coupling of Standard vs CLRG generators and their weight averages |

`cr_contrib_sample.sh` and `cr_contrib_decode.py` produce the Drift-B contributor-composition gallery (latents only, no result
group). `style_cr.py` is the shared figure style.
