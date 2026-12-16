# DeepVIO v3: regenerated data, retrained models, honest re-evaluation

v3 revisits the report's pipeline after an audit of the original (v2) setup. That audit found three issues:

| v2 issue | Effect | v3 fix |
|---|---|---|
| Every sequence of a motion family flew the **identical path**; only the ground texture changed | Models could memorise trajectory *shape*. Test figure-8s were the training figure-8. | Each sequence draws its own amplitudes, frequencies, phases, altitude, heading and centre. A 4th training family (`wander`) and procedural ground textures were added. |
| Checkpoints were selected on `output/val`, which was the **held-out linear family** | The "unseen" numbers were partly tuned on | An in-distribution `val` split for model selection. The linear family (`unseen`) is used only for the final evaluation. |
| ATE integration started from the identity orientation | Wrong whenever a sequence doesn't start level with zero yaw | Integration starts from the true initial pose |

## Dataset (Blender 5.1, Cycles GPU)

| Split | Sequences | Families | Purpose |
|---|---:|---|---|
| `train` | 80 | lissajous, spiral, figure-8, wander (randomised) | training |
| `val` | 8 | same, new seeds | checkpoint selection |
| `test` | 12 | same, new seeds | in-distribution evaluation |
| `unseen` | 8 | **linear** (never trained or selected on) | generalisation to a new motion type |
| `fixed` | 80 | v2's exact lissajous / spiral / figure-8 paths | **ablation**: same size as `train`, no trajectory diversity |

Each sequence has 200 frames at 640×480 / 10 Hz plus a 1 kHz IMU with OysterSim noise. That makes 37,600 rendered frames in total, which took under an hour of GPU time once persistent render data was enabled.

## Results

Mean over sequences. ATE is the position RMSE after integrating relative poses from the true initial pose (no alignment). Drift is the final error as a percentage of path length.

**Trained on randomised trajectories (`train`):**

| Model | Test ATE (m) | Test loss | Test drift | Unseen-linear ATE (m) | Unseen drift | Gate α |
|---|---:|---:|---:|---:|---:|---:|
| DeepVO · ResNet-18 | 13.9 | 0.148 | 12% | 14.7 | 40% | – |
| DeepIO · Bi-LSTM | 14.1 | 0.164 | 17% | 36.1 | 97% | – |
| **DeepVIO · FiLM one-shot** | **9.6** | **0.083** | 12% | **6.8** | **19%** | 0.24 |
| DeepVIO · FiLM two-stage | 12.6 | 0.143 | 12% | 12.2 | 33% | 0.47 |

**Ablation: the same models trained on v2-style fixed trajectories (`fixed`):**

| Model | Test ATE (m) | Test loss | Unseen-linear ATE (m) | Unseen drift |
|---|---:|---:|---:|---:|
| DeepVO · ResNet-18 | 26.3 | 0.361 | 37.7 | 98% |
| DeepIO · Bi-LSTM | 29.7 | 0.444 | 38.4 | 82% |
| DeepVIO · FiLM one-shot | 29.2 | 0.382 | 33.0 | 83% |
| DeepVIO · FiLM two-stage | 24.5 | 0.338 | 35.5 | 92% |

### What we learned

1. **Trajectory diversity matters most.** With the architecture and the dataset size held fixed, randomising trajectories cuts the best test ATE from 24.5 m to 9.6 m. On the never-seen linear family it goes from 33.0 m to 6.8 m (drift 83% → 19%). The fixed-trajectory models fail exactly the way the report described: they learn path shape, not motion.
2. **With diverse data, sensor fusion clearly pays off.** One-shot FiLM VIO beats both single-sensor models, and on the unseen family it has about 5× less IMU-only drift (19% vs 97%).
3. **The report's two-stage result does not carry over.** On v2 data, one-shot FiLM collapsed (gate α < 0.2), and the two-stage schedule fixed it. On v3 data, one-shot FiLM is the best model. Its gate stays at α ≈ 0.24: it relies mostly on the IMU, and that is the right call here. Two-stage training gets a "balanced" α ≈ 0.47 but finishes barely better than its vision-only initialisation. A balanced gate is not a goal in itself. The v2 "imbalance" was at least partly a symptom of memorisable data.
4. **v3 ATEs are not comparable with the report's 1.5 m.** v2's test figure-8 was the training figure-8. The v3 numbers come from paths the models have never seen.

Caveats: 12 test and 8 unseen sequences (see `results/*/metrics.json` for per-sequence values and spread); one training seed per model; synthetic data only.

## Reproduce

Submit from `Code/Phase 2/`. The `BLENDER`, `BLENDER_XLIBS`, `PY` and `FF` environment variables point the jobs at your installs.

```bash
# data (one job per slice; each job skips finished sequences)
DATA=/path/deepvio_v3 SPLIT=train START=0 COUNT=16 sbatch v3/slurm/datagen.sbatch   # ...and val / test / unseen / fixed
# train + evaluate (vo -> io -> film1 -> film2), then the ablation
DATA=/path/deepvio_v3 TAG=rand  TRAIN_SPLIT=train sbatch v3/slurm/train.sbatch
DATA=/path/deepvio_v3 TAG=fixed TRAIN_SPLIT=fixed sbatch v3/slurm/train.sbatch
# result video: typical test sequence (median ATE), Blender render, then HUD compositing
DATA=/path/deepvio_v3 TAG=rand FUSED=film1 sbatch v3/slurm/video_pipeline.sbatch
```

The photo textures are the 5 Unsplash images from the project's original `textures/` folder. `textures/` lives under `$DATA`.
