# VPRED_Stochastic_SVG

**PAI-SG Phase 11 `SVG-LP` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| SVG-LP | `prediction.world_dynamics` | self_supervised (future frames are the target) | from_scratch, S budget | pass | 0.444 | 3 / 5 |

## Method

Learned prior over per-step latents, LSTM frame predictor, skip connections. Stochastic models are evaluated with the prior mean (one prediction, no best-of-N).

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Denton & Fergus, Stochastic video generation with a learned prior, ICML 2018

## Results

Data: Moving-FL36: two FashionLetters36 object crops moving with constant velocity and bouncing, 64x64 grey, observe 5 frames, predict 5; 512 fixed test sequences.

Value: skill = 1 - MSE / MSE of repeating the last observed frame (higher is better, 0 = no gain).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `vp_svg_v2` | 0.444 | 0.000 | 0.000 | 2.262 -> 1.807 | pass |
| 778 | `vp_svg_v2_s778` | 0.444 | 0.000 | 0.000 | 2.501 -> 1.810 | pass |
| 779 | `vp_svg_v2_s779` | 0.444 | 0.000 | 0.000 | 2.219 -> 1.799 | fail(not_converging) |
| 780 | `vp_svg_v2_s780` | 0.445 | 0.000 | 0.000 | 2.118 -> 1.802 | fail(not_converging) |
| 781 | `vp_svg_v2_s781` | 0.443 | 0.000 | 0.000 | 2.581 -> 1.804 | pass |

All 5 finished seeds: mean 0.444, range 0.443 - 0.445 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 4246209 |
| bs | 32 |
| linear_out | 0 |
| max_steps | 1500 |
| eval_mse_model | 0.0212 |
| eval_mse_copy_last | 0.0381 |
| eval_mse_per_step | [0.0137, 0.0197, 0.0227, 0.0244, 0.0254] |
| train_min | 0.8 |
| peak_vram_gb | 0.72 |

</details>

## Earlier version (kept)

First version: stopped improving within the first 10 % of 12,000 steps, so the loss rule could not see the decrease; v2 is the same model with fewer steps.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `vp_svg` | 0.450 | 0.000 | 0.000 | 1.874 -> 1.792 | fail(not_converging) |
| 778 | `vp_svg_s778` | 0.449 | 0.000 | 0.000 | 1.905 -> 1.795 | fail(not_converging) |
| 779 | `vp_svg_s779` | 0.450 | 0.000 | 0.000 | 1.868 -> 1.792 | fail(not_converging) |
| 780 | `vp_svg_s780` | 0.450 | 0.000 | 0.000 | 1.857 -> 1.795 | fail(not_converging) |

## Known failures - challengers welcome

Not every seed passed. The failed runs are published as they are:

- seed 779 (`vp_svg_v2_s779`): fail(not_converging) - last10/first10=0.811 > 0.8
- seed 780 (`vp_svg_v2_s780`): fail(not_converging) - last10/first10=0.851 > 0.8

If you can make it pass on the same data and budget, please open an Issue or a Pull Request with your change and the resulting `results/<run>/` files.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `vp_svg_v2_model.pth` (17.0 MB), SHA-256 `fe7af83541fbfb5a62d5ee4181e57dcb4a7835707fe907923e10b9a6f3f0dfd8`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_vpred.py --model svg --steps 1500 --minutes 25 --name vp_svg_v2
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
