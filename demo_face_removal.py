"""
Demonstração visual da remoção de rostos (ANTES vs DEPOIS) para a apresentação.

Carrega crops originais .npy (RGB), aplica `FaceRemover.remove_face` e gera 3
figuras em results/face_removal_demo/:
  1. face_removal_comparison.png    - 6 exemplos antes/depois
  2. face_removal_large_example.png - 1 exemplo ampliado
  3. slide_face_removal.png         - slide (3 emoções)

Notas:
  - Os .npy estão em RGB; o detetor assume BGR na conversão interna, por isso
    convertemos RGB->BGR antes de `remove_face` e BGR->RGB ao mostrar (igual ao
    apply_face_removal.py). O blur (GaussianBlur) é independente da ordem de cor.
  - Selecionamos amostras onde um rosto É detetado, para o blur ser visível
    (amostras aleatórias muitas vezes não têm rosto frontal e o DEPOIS ficava
    igual ao ANTES).
"""

import os
import json
import random

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless: grava ficheiros sem abrir janela
import matplotlib.pyplot as plt

from face_removal import FaceRemover

print("=" * 70)
print(" DEMONSTRAÇÃO DE REMOÇÃO DE ROSTOS")
print("=" * 70)

ANNOTATIONS_FILE = "data/emotic/annotations.json"
OUTPUT_DIR = "results/face_removal_demo"
os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(42)

with open(ANNOTATIONS_FILE, 'r') as f:
    annotations = json.load(f)
print(f" Total de imagens: {len(annotations)}")

face_remover = FaceRemover(blur_intensity=51)


def emotion_label(ann):
    """Texto da(s) emoção(ões) de uma anotação (suporta multi-etiqueta)."""
    emos = ann.get('emotions') or []
    return ", ".join(emos) if emos else "—"


def load_and_process(ann):
    """Devolve (original_rgb, processado_rgb, face_detetado:bool) ou None em erro."""
    try:
        img = np.load(ann['image_path'], allow_pickle=True)
        if img.dtype != np.uint8:
            img = (img * 255 if img.max() <= 1.0 else np.clip(img, 0, 255)).astype(np.uint8)
        if img.ndim != 3:
            return None
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        before = bgr.copy()
        processed = face_remover.remove_face(bgr.copy())
        detected = not np.array_equal(before, processed)
        return img, cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), detected
    except Exception as e:
        print(f" Erro a processar {ann.get('image_path')}: {e}")
        return None


# ---------------------------------------------------------------------------
# Construir um pool de amostras COM rosto detetado (uma única passagem)
# ---------------------------------------------------------------------------
print("\nA procurar amostras com rosto detetado...")
pool = []  # (ann, original_rgb, processado_rgb)
scan_order = annotations.copy()
random.shuffle(scan_order)

for ann in scan_order:
    res = load_and_process(ann)
    if res and res[2]:  # rosto detetado
        pool.append((ann, res[0], res[1]))
    if len(pool) >= 40:
        break

print(f" Amostras com rosto detetado no pool: {len(pool)}")
if len(pool) < 3:
    raise SystemExit(" Poucas amostras com rosto detetado para gerar a demo.")

# ===========================================================================
# 1) Comparação: 6 exemplos antes/depois
# ===========================================================================
n = min(6, len(pool))
fig, axes = plt.subplots(n, 2, figsize=(12, n * 3))
if n == 1:
    axes = axes.reshape(1, 2)
for idx in range(n):
    ann, orig, proc = pool[idx]
    axes[idx, 0].imshow(orig)
    axes[idx, 0].set_title(f'ANTES (Imagem {idx + 1})\nEmoção: {emotion_label(ann)}',
                           fontsize=11, fontweight='bold')
    axes[idx, 0].axis('off')
    axes[idx, 1].imshow(proc)
    axes[idx, 1].set_title(f'DEPOIS (Rosto Removido)\nEmoção: {emotion_label(ann)}',
                           fontsize=11, fontweight='bold')
    axes[idx, 1].axis('off')

plt.suptitle('Demonstração de Remoção de Rostos - ANTES vs DEPOIS',
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
out = os.path.join(OUTPUT_DIR, 'face_removal_comparison.png')
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f" Salvo: {out}")

# ===========================================================================
# 2) Exemplo ampliado (1)
# ===========================================================================
ann, orig, proc = pool[0]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
ax1.imshow(orig)
ax1.set_title('ANTES\n(Com Rosto Visível)', fontsize=18, fontweight='bold', pad=20)
ax1.axis('off')
ax2.imshow(proc)
ax2.set_title('DEPOIS\n(Rosto Removido com Gaussian Blur)', fontsize=18, fontweight='bold', pad=20)
ax2.axis('off')
plt.suptitle(f'Remoção de Rostos - Emoção: {emotion_label(ann)}',
             fontsize=20, fontweight='bold', y=0.98)
plt.tight_layout()
out = os.path.join(OUTPUT_DIR, 'face_removal_large_example.png')
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f" Salvo: {out}")

# ===========================================================================
# 3) Slide (3 emoções, preferindo Happiness/Engagement/Peace)
# ===========================================================================
emotions_wanted = ['Happiness', 'Engagement', 'Peace']
slide_samples, used = [], set()
for emo in emotions_wanted:
    for i, (ann, orig, proc) in enumerate(pool):
        if i not in used and emo in (ann.get('emotions') or []):
            slide_samples.append((emo, ann, orig, proc))
            used.add(i)
            break
# Completar com quaisquer amostras do pool se faltarem emoções pretendidas
for i, (ann, orig, proc) in enumerate(pool):
    if len(slide_samples) >= 3:
        break
    if i not in used:
        slide_samples.append((emotion_label(ann), ann, orig, proc))
        used.add(i)

fig, axes = plt.subplots(3, 2, figsize=(14, 12))
for idx, (label, ann, orig, proc) in enumerate(slide_samples):
    axes[idx, 0].imshow(orig)
    axes[idx, 0].set_title('Original', fontsize=14, fontweight='bold')
    axes[idx, 0].axis('off')
    axes[idx, 1].imshow(proc)
    axes[idx, 1].set_title('Rosto Removido', fontsize=14, fontweight='bold')
    axes[idx, 1].axis('off')
    fig.text(0.01, 0.83 - (idx * 0.31), label, fontsize=13, fontweight='bold',
             rotation=90, va='center')

backend = "MediaPipe Face Detection" if face_remover.use_mediapipe else "OpenCV Haar Cascade"
plt.suptitle(f'Técnica de Remoção de Rostos\n{backend} + Gaussian Blur',
             fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0.03, 0, 1, 0.96])
out = os.path.join(OUTPUT_DIR, 'slide_face_removal.png')
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f" Salvo slide: {out}")

face_remover.close()

print("\n" + "=" * 70)
print(" DEMONSTRAÇÃO CONCLUÍDA")
print("=" * 70)
print(" Ficheiros em results/face_removal_demo/:")
print("   1. face_removal_comparison.png    - 6 exemplos antes/depois")
print("   2. face_removal_large_example.png - 1 exemplo ampliado")
print("   3. slide_face_removal.png         - slide para apresentação")
