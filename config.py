"""
Configurações globais do projeto.

Reconhecimento de Emoções através de Posturas Corporais (dataset EMOTIC).
O EMOTIC é um problema MULTI-ETIQUETA: cada pessoa pode exibir várias das
26 emoções em simultâneo. Por isso usamos ativação sigmoid + binary
crossentropy, e não softmax + categorical crossentropy.
"""

import os

import numpy as np

# Reprodutibilidade
SEED = 42
np.random.seed(SEED)

# Caminhos dos crops .npy.
#   IMG_ARRS         -> crops originais (rosto visível)
#   IMG_ARRS_NOFACE  -> crops com rosto desfocado (gerados por apply_face_removal.py)
IMG_ARRS = os.path.join('data', 'emotic', 'img_arrs')
IMG_ARRS_NOFACE = os.path.join('data', 'emotic', 'img_arrs_noface')

# Nomes das 26 colunas de emoção, exatamente como aparecem nos CSV do EMOTIC.
# A ordem desta lista define a ordem dos vetores multi-hot de labels.
EMOTIONS = [
    'Peace', 'Affection', 'Esteem', 'Anticipation', 'Engagement',
    'Confidence', 'Happiness', 'Pleasure', 'Excitement', 'Surprise',
    'Sympathy', 'Doubt/Confusion', 'Disconnection', 'Fatigue', 'Embarrassment',
    'Yearning', 'Disapproval', 'Aversion', 'Annoyance', 'Anger',
    'Sensitivity', 'Sadness', 'Disquietment', 'Fear', 'Pain', 'Suffering',
]

# Parâmetros do projeto
CONFIG = {
    'img_height': 224,
    'img_width': 224,
    'batch_size': 32,

    # Treino em duas fases: cabeça (base congelada) + fine-tuning (topo da base)
    'epochs_head': 15,
    'epochs_finetune': 25,
    'learning_rate': 1e-3,          # fase 1 (cabeça)
    'learning_rate_finetune': 1e-5,  # fase 2 (fine-tuning)
    # Bloco (por nome) a partir do qual a base é descongelada na fase 2.
    # None => default da backbone (cnn_models.DEFAULT_FINETUNE_BLOCK, p.ex. 'conv5_')
    'finetune_from_block': None,

    'num_classes': len(EMOTIONS),    # 26
    'backbone': 'resnet50',          # 'resnet50' | 'efficientnet' | 'custom'
    'classification_threshold': 0.5,  # limiar para converter probabilidades em labels
    'seed': SEED,

    # Premissa do projeto: classificar pela POSTURA, não pelo rosto.
    # Com True, o data_loader lê os crops com rosto desfocado de IMG_ARRS_NOFACE
    # (gerados previamente por apply_face_removal.py).
    'remove_faces': True,
}
