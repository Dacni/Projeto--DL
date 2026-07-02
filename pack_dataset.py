"""
Empacota os crops .npy do EMOTIC num único array memmap por split.

Motivação: o treino lia ~34k ficheiros .npy soltos por época (I/O aleatório e
milhares de opens). Este script consolida cada split num único ficheiro:

    data/emotic/packed/X_<split>.npy   uint8  (N, 224, 224, 3)  — imagens RGB
    data/emotic/packed/y_<split>.npy   float32 (N, 26)          — labels multi-hot
    data/emotic/packed/meta.json       — nomes dos crops e estatísticas

O data_loader lê estes ficheiros com np.load(..., mmap_mode='r'): o SO faz
cache das páginas e o acesso aleatório é ordens de magnitude mais rápido.
O ficheiro único também torna o upload para Kaggle/Colab prático.

Regras respeitadas:
  - Lê .npy com np.load (nunca cv2.imread).
  - Com CONFIG['remove_faces'], prefere a versão sem-rosto (fallback p/ original).
  - Os caminhos são resolvidos pelo NOME do ficheiro contra as pastas locais,
    o que corrige annotations.json com caminhos absolutos de outra máquina.
  - Crops em falta ou truncados são CONTADOS e SALTADOS (nunca entram no pack
    como imagens pretas).

Uso:
    python pack_dataset.py
"""

import os
import json

import cv2
import numpy as np
from tqdm import tqdm

from config import CONFIG, IMG_ARRS, IMG_ARRS_NOFACE

ANNOTATIONS_FILE = os.path.join('data', 'emotic', 'annotations.json')
PACKED_DIR = os.path.join('data', 'emotic', 'packed')
IMG_SHAPE = (CONFIG['img_height'], CONFIG['img_width'], 3)


def resolve_path(image_path):
    """Resolve o caminho local de um crop pelo basename (prefere noface).

    Returns:
        (path | None, used_noface: bool) — None se o ficheiro não existir/estiver truncado.
    """
    name = os.path.basename(image_path)
    if CONFIG.get('remove_faces'):
        noface = os.path.join(IMG_ARRS_NOFACE, name)
        # >1KB: exclui headers .npy truncados (~128 bytes) de gravações interrompidas
        if os.path.exists(noface) and os.path.getsize(noface) > 1024:
            return noface, True
    orig = os.path.join(IMG_ARRS, name)
    if os.path.exists(orig) and os.path.getsize(orig) > 1024:
        return orig, False
    return None, False


def pack_split(items, split):
    """Empacota um split em X_<split>.npy (uint8 memmap) + y_<split>.npy."""
    resolved = []
    n_missing = n_noface = 0
    for item in items:
        path, used_noface = resolve_path(item['image_path'])
        if path is None:
            n_missing += 1
            continue
        n_noface += used_noface
        resolved.append((path, item['labels']))

    n = len(resolved)
    print(f"\n {split}: {n} crops válidos | {n_missing} em falta (saltados) | "
          f"{n_noface}/{n} sem-rosto")

    X = np.lib.format.open_memmap(
        os.path.join(PACKED_DIR, f'X_{split}.npy'),
        mode='w+', dtype=np.uint8, shape=(n, *IMG_SHAPE),
    )
    y = np.zeros((n, CONFIG['num_classes']), dtype=np.float32)

    for i, (path, labels) in enumerate(tqdm(resolved, desc=f" Empacotando {split}")):
        arr = np.load(path)
        if arr.shape != IMG_SHAPE:
            arr = cv2.resize(arr, IMG_SHAPE[:2][::-1])
        X[i] = arr.astype(np.uint8)
        y[i] = labels

    X.flush()
    np.save(os.path.join(PACKED_DIR, f'y_{split}.npy'), y)
    return {'n': n, 'missing': n_missing, 'noface': n_noface,
            'names': [os.path.basename(p) for p, _ in resolved]}


def main():
    if not os.path.exists(ANNOTATIONS_FILE):
        raise FileNotFoundError(
            f"{ANNOTATIONS_FILE} não existe. Execute primeiro: python load_emotic_direct.py")

    with open(ANNOTATIONS_FILE, 'r') as f:
        data = json.load(f)

    os.makedirs(PACKED_DIR, exist_ok=True)
    meta = {'img_shape': IMG_SHAPE, 'remove_faces': bool(CONFIG.get('remove_faces')),
            'splits': {}}

    for split in ('train', 'val', 'test'):
        items = [a for a in data if a.get('split') == split]
        meta['splits'][split] = pack_split(items, split)

    with open(os.path.join(PACKED_DIR, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f)

    print("\n" + "=" * 60)
    print(" EMPACOTAMENTO CONCLUÍDO -> " + PACKED_DIR)
    for split, s in meta['splits'].items():
        print(f"  {split}: {s['n']} crops ({s['noface']} sem-rosto, {s['missing']} em falta)")
    print("=" * 60)


if __name__ == "__main__":
    main()
