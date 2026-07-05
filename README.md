# Emotion Recognition from Body Posture

Deep Learning project — Universidade Católica Portuguesa
**Author:** Daniel Rodrigues · January 2026

Multi-label emotion classification from body posture alone: faces are blurred
so the model must rely on non-verbal body cues. EMOTIC dataset (26 emotions),
ResNet50 with transfer learning, TensorFlow 2.18.

## Results

Training took ~16 hours on a single local machine (two phases: frozen-base
head + fine-tuning, per-class thresholds optimized on validation).

| Metric (test set) | Value |
|---|---|
| mAP (26 classes) | **0.2534** |
| F1 macro / micro | 0.2970 / 0.4511 |
| Precision / Recall (micro) | 0.3094 / 0.8319 |

**Interpretation.** Chance level on this test set is mAP ≈ 0.17 (mean class
prevalence), and the original EMOTIC baseline (Kosti et al., body + scene
context, visible faces) reports ~0.27. Reaching 0.2534 with a single stream
and blurred faces means posture alone carries a substantial fraction of the
emotional signal — the project's core question. Posture-salient emotions are
recognized well (Engagement AP 0.86, Confidence 0.76, Excitement 0.70);
face-dependent or rare ones (Fear, Pain, Embarrassment) stay near chance, the
expected cost of removing facial information. Main practical limitation:
thresholds favor recall, so predictions include many false positives.

Full breakdown: `results/ap_per_class.csv`, `results/classification_report.txt`,
plots in `results/`.

## Method

- **Dataset:** EMOTIC — 23,788 person annotations, 26 emotions, multi-label,
  severely imbalanced (Engagement ≈ 44%, Embarrassment < 1%); official splits.
- **Face removal:** MediaPipe BlazeFace (OpenCV Haar fallback) + Gaussian blur
  over every person crop, cached once (`apply_face_removal.py`).
- **Pipeline:** crops packed into one memmap per split (`pack_dataset.py`),
  read via `tf.data` with parallel loading and prefetch; augmentation as Keras
  layers inside the model (GPU, auto-disabled at inference).
- **Model:** ResNet50 (ImageNet), 224×224 input with the backbone's
  `preprocess_input`; sigmoid over 26 outputs + Binary Focal Crossentropy
  (multi-label — never softmax). Mixed precision on GPU. Seed 42.
- **Training:** head 15 epochs @ lr 1e-3, then fine-tuning from `conv5_`
  25 epochs @ lr 1e-5; separate best checkpoint per phase; batch size 32.
- **Evaluation:** mAP, macro/micro F1, per-class AP; decision thresholds
  optimized per class on validation (`models/thresholds.json`).

## Reproduce

```bash
pip install -r requirements.txt

# Face detection model (~225 KB)
curl -L -o models/blaze_face_short_range.tflite \
  https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite

python load_emotic_direct.py    # annotations + .npy crops
python apply_face_removal.py    # blur faces (cached, runs once)
python pack_dataset.py          # pack splits into memmaps
python smoke_test.py            # optional end-to-end check
python train.py                 # options: --help
```

Cloud GPU: `notebooks/train_cloud.ipynb` (Kaggle/Colab; upload
`data/emotic/packed/`).

## Project layout

```
config.py               # global config, 26-emotion list (multi-hot order)
load_emotic_direct.py   # annotations.json (multi-label, official splits)
apply_face_removal.py   # face blur over .npy crops (cached)
pack_dataset.py         # one memmap per split
data_loader.py          # tf.data pipeline
cnn_models.py           # architectures, augmentation, focal loss, fine-tuning
evaluation.py           # multi-label metrics and threshold optimization
train.py                # training entry point (argparse)
smoke_test.py           # fast pipeline check
```

## Future work

Pose keypoints instead of raw pixels; temporal information (video); other
datasets (BodyTalk, HAPPEI); better handling of rare classes.

## Ethics

Face blurring reduces biometric identification, but any real application
requires consent and human oversight; not suitable for high-stakes decisions.

## License

Academic project — Universidade Católica Portuguesa.
