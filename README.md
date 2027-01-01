<div align="center">

# 🏔️ Landslide Detection

**Does a photo from above show a landslide? And does the shape of the ground help to answer?**

![Python](https://img.shields.io/badge/Python-3.11-257de0?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-f47230?logo=pytorch&logoColor=white)
![Network](https://img.shields.io/badge/Network-ConvNeXt--Tiny-6a4ce2)
![Runs on](https://img.shields.io/badge/Runs_on-CPU_%7C_Apple_GPU_%7C_NVIDIA-00b894)
![License](https://img.shields.io/badge/License-MIT-008a17)

</div>

A ConvNeXt-Tiny network, fine-tuned on satellite photos from Bijie, China. It gives each photo a landslide score from 0 to 1.

| 🎯 Same region, 554 unseen photos | 🌍 12 places around the world, no extra training | ⛰️ Photo + terrain |
|:---:|:---:|:---:|
| **98.1%** of answers correct | **85%** of landslide windows found, but **19%** false alarms | **No reliable gain** over photo only |

## 🚀 Run it with one command

You need [Git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs Python and all packages for you.

```bash
git clone https://github.com/Sanketkhaire/landslide-detection.git
cd landslide-detection
uv run landslide
```

This scores the six example photos. The trained model (56 MB) is already in the repository. The first run also installs the packages, which can take a few minutes.

**Your own photos:**

```bash
uv run landslide photo.jpg my_folder/
```

Use views from straight above, about 200 m wide. Add `--device cpu` if your GPU causes problems.

### What you will see

```text
  landslide_1_oso_washington.jpg        ██████████████████░░  0.881  LANDSLIDE
  landslide_2_west_salt_creek_edge.jpg  ██░░░░░░░░░░░░░░░░░░  0.111  no landslide
  landslide_3_west_salt_creek_top.jpg   ████████████████████  0.992  LANDSLIDE
  no_landslide_1_forest.jpg             ████░░░░░░░░░░░░░░░░  0.204  no landslide
  no_landslide_2_river_gravel.jpg       █████████████░░░░░░░  0.658  no landslide
  no_landslide_3_bare_meadow.jpg        ████████████████████  0.998  LANDSLIDE
```

The answer is "landslide" from a score of 0.879. This cutoff was chosen on validation photos.

| ![Oso landslide](examples/landslide_1_oso_washington.jpg) | ![West Salt Creek landslide, edge](examples/landslide_2_west_salt_creek_edge.jpg) | ![West Salt Creek landslide, top](examples/landslide_3_west_salt_creek_top.jpg) |
|:---:|:---:|:---:|
| Landslide: ✅ found | Landslide: ❌ missed | Landslide: ✅ found |
| ![Forest](examples/no_landslide_1_forest.jpg) | ![River with gravel](examples/no_landslide_2_river_gravel.jpg) | ![Bare meadow](examples/no_landslide_3_bare_meadow.jpg) |
| Forest: ✅ correct | River gravel: ✅ correct | Bare meadow: ❌ false alarm |

We chose these US photos before the model scored them, and kept both mistakes. They show its two main weak points: photos almost filled by a landslide, and bare ground.

## 🧠 How it works

![Data preparation, network and fine-tuning](assets/architecture.svg)

- **Data.** Some photos show the same ground. We kept those in the same part of the split, so the test has no ground from training that we know of.
- **Our layer.** ConvNeXt-Tiny ends with a layer for 1,000 everyday classes. We replaced it with one layer that gives a single landslide score.
- **Terrain channel.** We widened the first layer from three to four channels, so the network can also read a terrain map. Photo only won, so the published model gets zeros there.
- **Fine-tuning.** All 27.8 million weights keep learning, in small steps, so the network adapts without losing what it knows. Settings: AdamW, learning rate 0.0001, batches of 32, up to 8 epochs, and the epoch with the best validation score is kept.

## 📊 Results

### From our own CNN to a fine-tuned network

![Validation score of each design](assets/designs.svg)

### Test photos from the same region

We ran this test once, after choosing the design. Numbers are the mean of 5 training runs on 554 photos, 154 of them with a landslide.

| Average precision | Accuracy | Precision | Recall | F1 |
|:---:|:---:|:---:|:---:|:---:|
| **0.995** | **98.1%** | 95.9% | 97.4% | 96.7% |

Always answering "no landslide" would give 72% accuracy.

### New places around the world

We cut large pictures of 12 landslide sites from the [GVLM dataset](https://github.com/zxk688/GVLM) into 2,676 windows of 200 m. The model got no training there.

![Score in eleven new places](assets/places.svg)

| | Our model | Simple color rule |
|---|:---:|:---:|
| Mean AUC of 11 places | **0.943** | 0.881 |
| Landslide windows found | 85.0% | – |
| False alarms on other windows | 18.6% | – |
| "Landslide" answers that were right | 65.1% | – |

The twelfth place, Asakura in Japan, had too few windows without a landslide for its own score. This test used five models with the same network but slightly different training, and averaged their scores. The model in this repository is one of the five from the first test, so its results in new places can differ.

### Does terrain help?

| Test | Photo only | Photo + terrain |
|---|:---:|:---:|
| Fine-tuned, all 1,773 training photos | 0.997 | 0.996 |
| Fine-tuned, only 89 training photos | 0.973 | 0.969 |

*Average precision on validation photos.*

Terrain alone scored about 0.51, against 0.28 for guessing. So it holds a real but weak signal, and the photo already tells the model more. These terrain files store no real heights in meters, so better terrain data could still change the answer.

## ⚠️ Limits

- **It is not a warning system.** It only tells whether a landslide is visible in a photo.
- **Bare ground confuses it.** In new places, it often calls bare slopes, roads and river gravel a landslide.
- **The training photos come from one region.** Expect weaker results elsewhere, and choose a new cutoff for your own photos.

## 🔧 Train it yourself

1. Download the [Bijie Landslide Dataset](https://gpcv.whu.edu.cn/data/Bijie_pages.html) and unpack it to `data/raw/bijie/Bijie-landslide-dataset`.
2. Train the best design. This took about 22 minutes on an Apple M5:

```bash
uv run python -m landslide_detection.train --version rgb --network convnext --learning-rate 0.0001 --max-epochs 8
```

Use `--version rgb_dem` to add terrain, or `--network custom` for our own CNN. To run the tests: `uv run pytest -q`

<details>
<summary><b>📁 What is in this repository</b></summary>

| Path | Content |
|---|---|
| `src/landslide_detection/predict.py` | The `landslide` command |
| `src/landslide_detection/pretrained.py` | ConvNeXt-Tiny with our changes |
| `src/landslide_detection/model.py` | Our own CNNs |
| `src/landslide_detection/train.py`, `crossval.py` | Training with one split, or with 5 folds |
| `src/landslide_detection/dataset.py`, `transforms.py`, `normalization.py` | Loading, random changes and normalization |
| `src/landslide_detection/terrain.py`, `tracing.py` | Terrain maps, and an experiment that also draws the landslide outline |
| `src/landslide_detection/windows.py` | Cuts the large GVLM pictures into windows |
| `models/` | The trained model that the command uses |
| `splits/` | The exact photos in each part, so the results can be repeated |
| `tests/` | Tests for all of the above |

</details>

## 🙏 Credits

- **Training data:** [Bijie Landslide Dataset](https://gpcv.whu.edu.cn/data/Bijie_pages.html), [Ji et al., 2020](https://doi.org/10.1007/s10346-020-01353-2). Its photos are not in this repository.
- **Test in new places:** [GVLM](https://github.com/zxk688/GVLM), [Zhang et al., 2023](https://doi.org/10.1016/j.isprsjprs.2023.01.018). Its photos are not in this repository.
- **Example photos:** USDA National Agriculture Imagery Program (NAIP), from the USGS National Map, public domain.
- **Network:** [ConvNeXt](https://arxiv.org/abs/2201.03545), with ImageNet weights from [torchvision](https://docs.pytorch.org/vision/stable/models/convnext.html).

## 📄 License

The code is under the [MIT License](LICENSE). The datasets have their own terms. The trained model learned from the Bijie dataset, which states no license, so check with its authors before commercial use.

Made by [Sanket Khaire](https://github.com/Sanketkhaire).
