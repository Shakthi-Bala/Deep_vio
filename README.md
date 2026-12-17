<div align="center">

# DeepVIO: Learned Visual-Inertial Odometry with FiLM Fusion

**End-to-end 6-DoF ego-motion from a monocular camera and an IMU, trained entirely on a synthetic simulator we built.**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](#reproduce)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](#reproduce)
[![Blender](https://img.shields.io/badge/Blender-4.5%20%7C%205.1-F5792A?logo=blender&logoColor=white)](#synthetic-data-pipeline)
[![3DGS](https://img.shields.io/badge/Rendering-3D%20Gaussian%20Splatting-6f42c1)](#synthetic-data-pipeline)
[![Report](https://img.shields.io/badge/Report-IEEE%20PDF-0A66C2?logo=adobeacrobatreader&logoColor=white)](cv_p4ph2.pdf)

<img src="docs/assets/deepvio_flight_cinematic.webp" width="96%" alt="Blender render: drone flies the ground-truth path while the camera+IMU and camera-only estimates grow as trails">

<sub>Blender render of a <b>typical held-out test flight</b> (the median-error sequence, not the best). The world is rebuilt from the sequence's seed and re-lit with sky, sun shadows and depth of field for the video. White is ground truth; green is DeepVIO (camera + IMU, FiLM); blue is DeepVO (camera only). The inset shows the exact flat-shaded frames the network saw. [Full-quality MP4](docs/assets/deepvio_flight_cinematic.mp4)</sub>

[**Report (PDF)**](cv_p4ph2.pdf) · [**Slides**](computer_vision_p4_presntation.odp) · [**Gaussian-splat videos**](https://drive.google.com/drive/folders/16WqCDxDA3hWMpzP5yoHXiH_Ceoxm3lwd) · [**Architecture**](#architecture) · [**v3 results**](#v3-regenerated-data-retrained-models-honest-re-evaluation) · [**Report results**](#results-original-report-v2-data)

</div>

---

## TL;DR

- **Full pipeline built from scratch:** a Blender + 3D Gaussian Splatting simulator with OysterSim IMU noise, trajectory generators, a PyTorch training stack, and evaluation code.
- **Cut v2 test loss by 92%** (0.3017 → 0.0237) through four changes, each measured on its own: data curation, a pretrained ResNet-18 encoder, FiLM fusion, and two-stage training.
- **Found and fixed modality imbalance on v2 data.** With naive training the IMU branch converges about 10× faster and silences vision (gate α ≈ 0.07–0.18). Two-stage training rebalanced it (α ≈ 0.39–0.47), so the fused model beat vision-only on test loss.
- **Audited our own pipeline and rebuilt it (v3).** All v2 sequences of a motion family flew the identical path, so models memorised shapes. v3 renders 37.6k frames with randomised trajectories and retrains everything. With the same models and the same data size, **trajectory diversity cuts the best ATE from 24.5 m to 9.6 m, and from 33.0 m to 6.8 m on a never-trained motion type.**
- **Reported what didn't reproduce.** On v3's diverse data the two-stage fix is no longer needed: one-shot FiLM wins, and its low gate (α ≈ 0.24) is the right call. The v2 imbalance was at least partly a symptom of memorisable data.

## Why this problem is hard

Classical VIO (MSCKF, VINS-Mono) works well but needs hand-tuned feature pipelines. Learned VIO replaces those with networks, which brings three new problems:

1. **Ground-truth poses are expensive to collect**, so we generate them.
2. **Sensor fusion can backfire.** The fused model performed *worse* than vision alone in our first experiments.
3. **Models can memorise trajectory shapes** instead of learning motion.

This project attacks all three and measures each fix.

## Architecture

<p align="center"><img src="docs/assets/architecture.svg" width="100%" alt="DeepVIO architecture: ResNet-18 visual encoder, Bi-LSTM IMU encoder, FiLM modulation, soft gate, pose head"></p>

| Component | Design | Why |
|---|---|---|
| Visual encoder | ResNet-18 (ImageNet) with a 6-channel `conv1` on stacked frames `[I_t ‖ I_t+1]` | A from-scratch CNN plateaued. Pretrained features gave **−84%** test loss on their own. |
| IMU encoder | 2-layer bidirectional LSTM with LayerNorm, over 100 samples (1 kHz, 6-axis) per frame interval | Captures the short-horizon dynamics between camera frames. |
| Fusion | **FiLM**: the IMU predicts per-channel `γ, β` that rescale visual features. Initialised to identity. | Richer than concatenation: inertial context can amplify or suppress specific visual channels. |
| Gate | `α = σ(MLP[ṽ ; i])`, fused = `α·ṽ + (1−α)·i` | Interpretable: α tells you how much the network trusts vision. |
| Head + loss | FC 256→128→64. Outputs Δp ∈ ℝ³ and a unit quaternion. Loss = L1 position + geodesic rotation. | A proper SO(3) rotation error, with no Euler-angle singularities. |

Implementation: [`models_v2.py`](Code/Phase%202/models_v2.py) · two-stage training: [`train_twostage.py`](Code/Phase%202/train_twostage.py)

## v3: regenerated data, retrained models, honest re-evaluation

An audit of the original pipeline turned up three issues:
- Every v2 sequence of a family flew the *same* path.
- Checkpoints were selected on the "unseen" linear split.
- ATE integration ignored the initial orientation.

v3 fixes all three:
- **New dataset:** 188 Blender sequences with per-sequence random trajectories, procedural ground textures, an in-distribution validation split and a held-out linear split.
- **Retraining:** every model is trained twice, on randomised and on v2-style fixed trajectories, with the same size and architecture.

<p align="center"><img src="docs/assets/v3_trajectory_diversity.png" width="100%" alt="ATE for each model trained on fixed vs randomised trajectories"></p>

| Trained on randomised trajectories | Test ATE (m) | Test loss | Unseen-linear ATE (m) | Unseen drift (% of path) | Gate α |
|---|:-:|:-:|:-:|:-:|:-:|
| DeepVO · ResNet-18 | 13.9 | 0.148 | 14.7 | 40% | – |
| DeepIO · Bi-LSTM | 14.1 | 0.164 | 36.1 | 97% | – |
| **DeepVIO · FiLM one-shot** | **9.6** | **0.083** | **6.8** | **19%** | 0.24 |
| DeepVIO · FiLM two-stage | 12.6 | 0.143 | 12.2 | 33% | 0.47 |

**Takeaways**
- **Data diversity was the bottleneck, not the architecture.** Every model improves about 2× once trajectories vary.
- **Fusion now clearly pays off.** On the unseen motion type, camera + IMU drifts 19% of path length, against 40% for camera-only and 97% for IMU-only.
- **A balanced gate is not the goal.** One-shot FiLM settles at α ≈ 0.24, leaning on the IMU, and that is the right call for this data.
- **These ATEs are not comparable with the report's 1.5 m.** That number came from a test path identical to the training path.

Details, per-sequence metrics and caveats (12 test / 8 unseen sequences, one seed, synthetic only) are in [`Code/Phase 2/v3/`](Code/Phase%202/v3/README.md).

## Results (original report, v2 data)

> These are the numbers from the course report. The v3 audit above found that v2 test paths repeated the training paths, so read them as in-distribution results.

<p align="center"><img src="docs/assets/test_loss_progression.png" width="88%" alt="Test loss for every experiment, from 0.3017 down to 0.0237"></p>

### Absolute Trajectory Error (m, lower is better)

| Model | Fig-8 (seen family) | Spiral (seen) | Lissajous (seen) | **Linear (unseen family)** |
|---|:-:|:-:|:-:|:-:|
| DeepVO · CNN | 6.6 | – | – | 33.8 |
| DeepIO · LSTM | 10.6 | – | – | 48.1 |
| DeepVIO · concat | 17.1 | – | – | 41.5 |
| DeepVO · ResNet-18 | **1.5** | **1.5** | **3.2** | 29.9 |
| **DeepVIO · FiLM two-stage** | 3.5 | 3.5 | 3.8 | 31.3 |

<p align="center"><img src="Code/Phase%202/visualizations/fig21_vo_io_vio_individual.png" width="100%" alt="DeepVO vs DeepIO vs DeepVIO trajectories on the same test sequence"></p>

**How to read this.** Two-stage FiLM has the best *test loss* (per-frame relative pose), and its gate shows it really uses both sensors. ResNet-18 vision-only has the lowest *integrated* ATE on seen trajectory families. All models degrade by roughly 20× on the unseen linear family. That points to motion-shape priors rather than general odometry, and it drives the [next steps](#limitations--next-steps).

## Debugging story: what broke and how it was fixed

<table>
<tr>
<td width="50%"><img src="Code/Phase%202/visualizations/fig1_image_quality_grid.png" alt="Featureless vs textured training frames"></td>
<td width="50%"><img src="Code/Phase%202/visualizations/fig5_modality_imbalance.png" alt="IMU converges ~10x faster than vision"></td>
</tr>
<tr>
<td><b>1 · The data was the bottleneck.</b> Laplacian-variance blur scoring showed <b>54% of frames were nearly featureless</b>: 7 of 22 textures rendered as flat grey from 12 m altitude. We removed those textures, added procedural textures and 3D objects for parallax, and filtered sequences with blur &lt; 30. The CNN's test loss dropped by <b>40%</b> with no change to the model.</td>
<td><b>2 · Fusion made things worse.</b> Concatenation-based VIO lost to vision-only. The IMU branch converges in about 3 epochs, takes over the gradient flow, and suppresses the slower visual branch. In that setup the best epoch was always epoch 1.</td>
</tr>
<tr>
<td colspan="2"><img src="Code/Phase%202/visualizations/fig12_v2_training_curves.png" alt="Training curves and gate collapse under one-shot training"></td>
</tr>
<tr>
<td colspan="2"><b>3 · The gate made the failure visible.</b> Under one-shot FiLM training the learned vision weight collapses to α &lt; 0.2 (right). The fix is <b>two-stage training</b>: pretrain the visual encoder, freeze it while the IMU, FiLM and gate layers learn, then finetune everything at a lower learning rate. The gate settles at α ≈ 0.39–0.47, and the fused model beats vision-only on test loss (0.0237 vs 0.0295).</td>
</tr>
</table>

> **v3 update:** on the regenerated, trajectory-diverse dataset, step 3 no longer holds: one-shot FiLM beats two-stage, with a low gate (α ≈ 0.24) that turns out to be the right choice. Steps 1–2 still stand; the "imbalance" was at least partly a symptom of memorisable data. See [v3](#v3-regenerated-data-retrained-models-honest-re-evaluation).

## Synthetic data pipeline

<p align="center"><img src="Code/Phase%202/visualizations/fig10_data_generation.png" width="100%" alt="Rendered frames, trajectories and optical flow from the data generator"></p>

- **Scenes (v2):** a 200 m × 200 m textured ground plane with 20 random 3D primitives for parallax, rendered in Blender 4.5 (EEVEE). A 20 mm lens (84° HFOV) flies at 10–15 m altitude. See [`blender_script.py`](Code/Phase%202/blender_script.py).
- **Scenes (v3):** a fresh world per sequence from its seed: a 240 m ground plane with photo or procedural (noise / Voronoi / brick) textures and 28 random primitives, rendered with Blender 5.1 Cycles on GPU at 640×480. Every sequence flies its own randomised Lissajous / spiral / figure-8 / wander path. See [`blender_datagen_v3.py`](Code/Phase%202/v3/blender_datagen_v3.py).
- **Photorealism:** 3D Gaussian Splatting scenes (grass, tile, long-tile, rubber) rendered with the `gsplat` CUDA rasteriser along each trajectory. [Videos ↗](https://drive.google.com/drive/folders/16WqCDxDA3hWMpzP5yoHXiH_Ceoxm3lwd)
- **IMU:** 1 kHz accelerometer and gyroscope streams derived from the analytic trajectory, with realistic bias and noise from the OysterSim model ([`oystersim_imuutlils.py`](Code/Phase%202/oystersim_imuutlils.py)).
- **Motion families:** Lissajous, spiral and figure-8 for training (plus wander in v3). Linear is held out to test generalisation to a new motion pattern.

<p align="center"><img src="Code/Phase%202/figures/trajectory_types.png" width="60%" alt="Four trajectory families"></p>

## Limitations & next steps

We report these openly because they set the direction for the next iteration:

- **Generalisation across motion types.** v3's randomised trajectories took unseen-family ATE from ~33 m to 6.8 m, but absolute drift is still ~10–20% of path length. Next: optical-flow / RAFT inputs and longer sequence context.
- **No temporal context.** Each frame pair is predicted independently. A recurrent or transformer sequence model should reduce drift.
- **Fixed gate.** Next: heteroscedastic uncertainty heads, so the model can down-weight a sensor when it degrades (darkness, vibration).
- **Sim-to-real.** Next: evaluate on EuRoC and KITTI, and randomise over a wider range of IMU noise profiles.

A classical counterpart (MSCKF + sliding-window VIO in C++) lives in a separate repo, [**Classical_vio**](https://github.com/Shakthi-Bala/Classical_vio).

## Reproduce

```bash
git clone https://github.com/Shakthi-Bala/Deep_vio.git && cd Deep_vio
pip install torch torchvision numpy scipy matplotlib pandas opencv-python tqdm
cd "Code/Phase 2"
```

**1. Generate data** (Blender 4.5, headless; writes `output/` next to the script):

```bash
blender --background datasetgen.blend --python blender_script.py
python cleanup_bad_sequences.py          # drop low-texture / blurry sequences
```

**2. Train.** The V1 baselines (CNN / LSTM / concat) use:

```bash
python train.py --data output/train --model all --epochs 50
```

The V2 models (ResNet-18 visual, then two-stage FiLM) use:

```bash
bash train_v2.sh                         # trains checkpoints/v2_resnet_visual/best.pt (edit the cd/conda lines first)
python train_twostage.py                 # loads that checkpoint, writes checkpoints/v2_twostage_film/best.pt
```

**3. Evaluate:**

```bash
python evaluate.py --data output/test --checkpoint-dir checkpoints   # V1 models
python eval_all_models.py                # ATE on test (seen) + val (unseen) for all 5 models
python hard_test.py                      # cross-trajectory generalisation
```

**v3 pipeline** (SLURM; Blender 5.x with Cycles GPU; see [`v3/README.md`](Code/Phase%202/v3/README.md)):

```bash
DATA=/path/deepvio_v3 SPLIT=train START=0 COUNT=16 sbatch v3/slurm/datagen.sbatch   # + val / test / unseen / fixed
DATA=/path/deepvio_v3 TAG=rand TRAIN_SPLIT=train sbatch v3/slurm/train.sbatch        # vo, io, film1, film2 + eval
DATA=/path/deepvio_v3 TAG=rand FUSED=film1 sbatch v3/slurm/video_pipeline.sbatch     # Blender result video
```

> Datasets and checkpoints are not committed because of their size; v3 metrics and integrated trajectories are in `Code/Phase 2/v3/results/`. The `Code/` root holds an earlier homography-based prototype ([Phase 1 notes](Code/README.md)).

<details>
<summary><b>Repository layout</b></summary>

```
Deep_vio/
├── README.md
├── cv_p4ph2.pdf                       # IEEE-format report
├── computer_vision_p4_presntation.odp # slides
├── docs/                              # README assets (architecture, charts, flight video) + chart script
└── Code/
    ├── *.py, dataset/, checkpoints*/  # Phase 1: homography prototype
    └── Phase 2/                       # Final system
        ├── models.py                  # V1: CNN / LSTM / concat baselines
        ├── models_v2.py               # V2: ResNet-18 encoder, FiLM layer, soft gate
        ├── dataset.py                 # image-pair + IMU-window loader
        ├── train.py, train_twostage.py, train_v2.sh
        ├── evaluate.py, eval_all_models.py, hard_test.py
        ├── blender_script.py, datasetgen.blend, oystersim_imuutlils.py
        ├── gen_v2_trajectories.py, gen_report_plots.py, visualize_trajectory.py
        ├── splat_scripts/             # training on Gaussian-splat renders
        ├── v3/                        # regenerated dataset + retraining + result video
        │   ├── blender_datagen_v3.py  # per-sequence random worlds and trajectories
        │   ├── train_v3.py, eval_v3.py
        │   ├── render_video.py, composite_video.py
        │   ├── slurm/                 # datagen / train / video jobs
        │   └── results/               # metrics.json + integrated trajectories (rand, fixed)
        ├── report.tex
        └── visualizations/, figures/  # all plots used above
```
</details>

## Team

Built for **RBE 549 Computer Vision (WPI, Spring 2026)** by **Shakthibala Sivagami Balamurugan**, Aditya Patwardhan and Bradley Kohler.

<details>
<summary>References</summary>

- Wang et al., *DeepVO: Towards End-to-End Visual Odometry with Deep RNNs*, ICRA 2017
- Clark et al., *VINet: Visual-Inertial Odometry as a Sequence-to-Sequence Learning Problem*, AAAI 2017
- Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018
- Wang et al., *What Makes Training Multi-Modal Classification Networks Hard?*, CVPR 2020
- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023
</details>
