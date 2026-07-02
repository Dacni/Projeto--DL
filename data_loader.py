"""
Carregamento de dados do EMOTIC (multi-etiqueta) via tf.data.

Pipeline: pack_dataset.py consolida os crops .npy num único memmap uint8 por
split (data/emotic/packed/). Aqui, make_dataset() lê fatias desse memmap num
tf.data.Dataset com carregamento paralelo (AUTOTUNE) e prefetch.

Pontos importantes:
  - As imagens são arrays .npy (RGB, 224x224x3, uint8) lidas com np.load
    (cv2.imread NÃO lê .npy — devolvia imagens a preto).
  - O pré-processamento é o esperado pela backbone com pesos ImageNet
    (p.ex. resnet50.preprocess_input), e NÃO um simples /255.
  - As labels são vetores multi-hot (26), usados diretamente.
  - A augmentation vive no MODELO (camadas Random* em cnn_models.py), na GPU,
    e desliga-se automaticamente na inferência.
"""

import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import resnet50, efficientnet, efficientnet_v2

from config import CONFIG, SEED

PACKED_DIR = os.path.join('data', 'emotic', 'packed')


def get_preprocess_fn(backbone):
    """Devolve a função de pré-processamento adequada à backbone."""
    if backbone == 'resnet50':
        return resnet50.preprocess_input
    if backbone == 'efficientnet':
        return efficientnet.preprocess_input
    if backbone == 'efficientnetv2':
        return efficientnet_v2.preprocess_input
    # CNN customizada: normalização simples [0, 1]
    return lambda x: x / 255.0


def load_packed(split):
    """Carrega (X memmap uint8, y float32) de um split empacotado."""
    x_path = os.path.join(PACKED_DIR, f'X_{split}.npy')
    y_path = os.path.join(PACKED_DIR, f'y_{split}.npy')
    if not (os.path.exists(x_path) and os.path.exists(y_path)):
        raise FileNotFoundError(
            f"Split empacotado não encontrado ({x_path}). "
            f"Execute primeiro: python pack_dataset.py")
    X = np.load(x_path, mmap_mode='r')
    y = np.load(y_path)
    return X, y


def make_dataset(split, batch_size, backbone='resnet50',
                 shuffle=False, limit=None):
    """
    Constrói um tf.data.Dataset (imagens pré-processadas float32, labels) de
    um split empacotado.

    Args:
        split: 'train' | 'val' | 'test'
        limit: usar apenas as primeiras N amostras (para smoke tests)

    Returns:
        (dataset, y): o dataset em batches e o array de labels (na ordem do
        memmap — útil para avaliação quando shuffle=False).
    """
    X, y = load_packed(split)
    n = len(X) if limit is None else min(int(limit), len(X))
    y = y[:n]

    preprocess = get_preprocess_fn(backbone)
    labels = tf.constant(y)
    img_shape = X.shape[1:]

    def fetch(idx):
        return np.asarray(X[idx])

    def load_batch(idx):
        imgs = tf.numpy_function(fetch, [idx], tf.uint8)
        imgs.set_shape((None, *img_shape))
        return preprocess(tf.cast(imgs, tf.float32)), tf.gather(labels, idx)

    ds = tf.data.Dataset.range(n)
    if shuffle:
        ds = ds.shuffle(n, seed=SEED, reshuffle_each_iteration=True)
    ds = (ds.batch(batch_size)
            .map(load_batch, num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE))
    return ds, y


def compute_pos_weights(labels):
    """
    Peso por classe = nº negativos / nº positivos.

    APENAS DIAGNÓSTICO: imprime a severidade do desbalanceamento no arranque
    do treino. O desbalanceamento é tratado pela BinaryFocalCrossentropy com
    apply_class_balancing (cnn_models.py), não por esta função.
    """
    pos = labels.sum(axis=0)
    neg = labels.shape[0] - pos
    pos = np.maximum(pos, 1.0)  # evitar divisão por zero
    return (neg / pos).astype(np.float32)


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(" TESTE DO MÓDULO DE CARREGAMENTO DE DADOS")
    print("=" * 70)
    try:
        ds, y = make_dataset('train', batch_size=4,
                             backbone=CONFIG['backbone'], shuffle=True, limit=8)
        X_batch, y_batch = next(iter(ds))
        print(f" Batch X: {X_batch.shape} ({X_batch.dtype}), y: {y_batch.shape}")
        print(f" Faixa de X após preprocess: "
              f"[{float(tf.reduce_min(X_batch)):.2f}, {float(tf.reduce_max(X_batch)):.2f}]")
        assert X_batch.shape == (4, CONFIG['img_height'], CONFIG['img_width'], 3)
        assert y_batch.shape == (4, CONFIG['num_classes'])
        assert bool(tf.reduce_all(tf.math.is_finite(X_batch)))
        print(" TESTE PASSOU.")
    except FileNotFoundError as e:
        print(f" {e}")
