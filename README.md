# Emotion Recognition from Body Posture

Deep Learning project — Universidade Católica Portuguesa

**Author:** Daniel Rodrigues
**Date:** January 2026

## Overview

Multi-label emotion classification based exclusively on body posture: facial
information is deliberately blurred so the model must rely on non-verbal body
cues. Built on the EMOTIC dataset (26 emotion categories) with a ResNet50
backbone and transfer learning (TensorFlow 2.18).

## Results

Final model: ResNet50, two-phase training (head + fine-tuning), face-blurred
crops, per-class decision thresholds optimized on the validation split.
**Training took ~16 hours on a local machine (single PC).**

| Metric (test set) | Value |
|---|---|
| mAP (mean Average Precision, 26 classes) | **0.2534** |
| F1 macro | 0.2970 |
| F1 micro | 0.4511 |
| F1 weighted | 0.5400 |
| Recall micro | 0.8319 |
| Precision micro | 0.3094 |

### Interpretation

Two reference points put the mAP of 0.2534 in context:

- **Chance level: mAP ≈ 0.17** — the mean class prevalence of the test set
  (7,278 samples), i.e. what a random ranking would score. The model sits
  ~50% above chance, so it learned genuine postural signal.
- **Original EMOTIC baseline (Kosti et al.): ~0.27 mAP** — obtained with two
  streams (body + whole-scene context) and **visible faces**. This model gets
  within ~2 points of it using a single stream and blurred faces.

The honest reading: a moderate result in absolute terms, but strong evidence
for the project's actual research question — body posture alone carries a
substantial fraction of the emotional signal. Posture-salient emotions
(Engagement, Confidence, Excitement) are recognized well; face-dependent and
rare emotions (Fear, Pain, Embarrassment) stay near chance, which is the
expected cost of removing facial information. Even low-AP rare classes such as
Suffering (AP 0.176 at ~2% prevalence, 8× above chance) show the model did not
collapse onto the majority class. The main practical limitation is precision:
the validation-optimized thresholds favor recall (micro recall 0.83 vs. micro
precision 0.31), so concrete predictions include many false positives.

Modern multi-stream / transformer approaches on EMOTIC (with faces) report
0.30–0.38 mAP, which bounds how much headroom remains.

### Per-class highlights (Average Precision)

| Emotion | Support | AP |
|---|---|---|
| Engagement | 5630 | 0.858 |
| Confidence | 3453 | 0.763 |
| Excitement | 3490 | 0.697 |
| Happiness | 3490 | 0.670 |
| Anticipation | 3424 | 0.569 |
| Pleasure | 2110 | 0.423 |
| ... | | |
| Fear | 233 | 0.050 |
| Embarrassment | 137 | 0.023 |

Performance correlates strongly with class support: frequent, posture-salient
emotions (Engagement, Confidence, Excitement) are learned well, while rare and
face-dependent emotions (Embarrassment, Fear, Pain) remain hard without facial
cues. Full breakdown in `results/ap_per_class.csv` and
`results/classification_report.txt`; plots in `results/training_history.png`
and `results/ap_per_class.png`.

## Dataset

- **EMOTIC** (EMOTions In Context) — 23,788 person annotations in 18,316 images
- 26 emotion categories, **multi-label** (one person can express several at once)
- Severe class imbalance (Engagement ≈ 44% of samples, Embarrassment < 1%)
- Official train/val/test splits are respected

## Methodology

### Face removal (privacy-preserving preprocessing)
- `apply_face_removal.py` blurs the face region of every person crop
  (MediaPipe Tasks `FaceDetector` / BlazeFace, OpenCV Haar Cascade fallback)
  and caches the result in `data/emotic/img_arrs_noface/`.
- Runs once over the ~34k `.npy` crops; already-processed files are skipped.
- With `CONFIG['remove_faces'] = True` (default), the whole pipeline trains and
  evaluates on the face-blurred crops.

### Data pipeline (tf.data + memmap)
- `pack_dataset.py` consolidates the crops into a single uint8 memmap per
  split (`data/emotic/packed/X_<split>.npy` + `y_<split>.npy`). Missing or
  truncated crops are counted and skipped — never fed as black images.
- `data_loader.make_dataset()` builds a `tf.data.Dataset` over the memmap with
  parallel loading and prefetch (`AUTOTUNE`), removing the thousands of
  per-epoch file opens of a naive pipeline.
- Augmentation (flip / rotation / translation / zoom) lives in Keras layers
  inside the model: it runs on the GPU and disables itself at inference.

### Problem formulation
EMOTIC is multi-label, so the model uses **sigmoid** activation (26
independent outputs) with **Binary Focal Crossentropy**
(`apply_class_balancing=True`) — never softmax + categorical crossentropy.

### Model and training
- **Backbone:** ResNet50 with ImageNet weights (configurable via `--backbone`:
  `resnet50` | `efficientnet` | `efficientnetv2` | `custom`)
- **Input:** 224×224 RGB, preprocessed with the backbone's own
  `preprocess_input` (not a plain `/255`)
- **Two-phase training** (~16 h total on a single local GPU):
  1. Head — frozen base, Adam lr=1e-3, 15 epochs
  2. Fine-tuning — base unfrozen from a named block (`conv5_` for ResNet50),
     Adam lr=1e-5, 25 epochs; each phase keeps its own best checkpoint
- **Mixed precision:** `mixed_float16` enabled automatically on GPU
  (float32 output layer for numerical stability)
- **Decision thresholds:** optimized per class on the validation split to
  maximize F1 (`models/thresholds.json`); 0.5 only as fallback
- **Batch size:** 32 · **Seed:** 42
- **Metrics:** AUC / precision / recall during training; mAP, F1 (macro/micro)
  and per-class AP at evaluation

## Project Structure

```
.
├── config.py                    # Global config and 26-emotion list (multi-hot order)
├── load_emotic_direct.py        # Builds annotations.json (multi-label, official splits)
├── apply_face_removal.py        # Blurs faces in the .npy crops (cached -> img_arrs_noface)
├── pack_dataset.py              # Packs crops into one memmap per split (packed/)
├── data_loader.py               # tf.data pipeline over the memmaps (backbone preprocess)
├── cnn_models.py                # Architectures, augmentation, focal loss, fine-tuning
├── face_removal.py              # FaceRemover class (MediaPipe/OpenCV + Gaussian blur)
├── evaluation.py                # Multi-label metrics (mAP, F1, per-class AP, thresholds)
├── train.py                     # Main training script (argparse entry point)
├── smoke_test.py                # Fast end-to-end pipeline check
├── notebooks/train_cloud.ipynb  # Cloud GPU training (Kaggle/Colab)
├── visualize_emotic.py          # Dataset visualization
└── requirements.txt             # Dependencies
```

## Installation and Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Download the face detection model (BlazeFace, ~225 KB) into models/
curl -L -o models/blaze_face_short_range.tflite \
  https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite

# Load the EMOTIC dataset (builds annotations.json + .npy crops)
python load_emotic_direct.py

# Blur faces in the crops (cached; runs once)
python apply_face_removal.py

# Pack the splits into single memmaps (runs once)
python pack_dataset.py

# (Optional, recommended) quick end-to-end smoke test
python smoke_test.py

# Train (see options with --help)
python train.py
python train.py --backbone efficientnetv2 --epochs-head 10 --batch-size 64
```

### Cloud GPU training
See `notebooks/train_cloud.ipynb`: upload `data/emotic/packed/` as a Kaggle
Dataset (or to Google Drive for Colab) and run the notebook — GPU and mixed
precision are detected automatically.

## Requirements

- Python 3.8+
- TensorFlow 2.18.0
- OpenCV 4.8.0+
- MediaPipe 0.10.0+
- NumPy, Pandas, Scikit-learn

## Generated Files

- `models/emotion_<backbone>_final.keras` — trained model (native Keras format)
- `models/emotion_<backbone>_best_head.keras` / `_best_finetune.keras` — best checkpoint per phase
- `models/emotions.json` — order of the 26 emotions (aligned with the multi-hot vectors)
- `models/thresholds.json` — per-emotion decision threshold (validation-optimized)
- `results/training_history.png` — training curves (loss/AUC/precision/recall)
- `results/ap_per_class.png` — Average Precision per emotion
- `results/classification_report.txt` — detailed multi-label report
- `results/ap_per_class.csv` — AP, support and threshold per emotion

## Limitations and Future Work

1. Use **pose keypoints** (e.g. MediaPipe Pose) instead of raw pixels
2. Incorporate **temporal** information (video)
3. Evaluate on other datasets (BodyTalk, HAPPEI)
4. Rare classes (support < 500) remain poorly recognized; targeted sampling or
   loss re-weighting per class could help

## Ethical Considerations

- **Privacy:** face blurring reduces biometric identification
- **Consent:** required for any real-world deployment
- **Human oversight:** mandatory given the moderate per-class performance
- **Appropriate use:** not suitable for high-stakes decisions

## Reference

Full report: `Relatorio_Final_Emocoes_Posturais.docx`

## License

Academic project — Universidade Católica Portuguesa
