"""
Script de treino do projeto — Reconhecimento de Emoções através de Posturas Corporais.

Pipeline:
  1. Carrega os splits oficiais empacotados (pack_dataset.py) via tf.data.
  2. Constrói a backbone escolhida (--backbone ou CONFIG['backbone']).
  3. Treino em 2 fases: cabeça (base congelada) + fine-tuning (topo da base).
  4. Otimiza limiares de decisão por classe na validação.
  5. Avalia no conjunto de teste com métricas multi-etiqueta (mAP, F1, AP/classe).
  6. Guarda modelo (.keras), limiares e gráficos de treino.

Nota: remove_faces é decidido em config.py e aplicado no EMPACOTAMENTO
(pack_dataset.py), não aqui — para mudar, reexecutar o pack.
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import tensorflow as tf

from config import CONFIG, EMOTIONS, SEED
from data_loader import make_dataset, compute_pos_weights, PACKED_DIR
from cnn_models import (EmotionCNNModels, BACKBONES, create_callbacks,
                        enable_mixed_precision)
from evaluation import ModelEvaluator, optimize_thresholds

tf.random.set_seed(SEED)


def _plot_history(histories, save_path):
    """Concatena o histórico das 2 fases e plota loss/auc/precision/recall."""
    keys = ['loss', 'auc', 'precision', 'recall']
    merged = {k: [] for k in keys}
    merged_val = {k: [] for k in keys}
    for h in histories:
        for k in keys:
            merged[k] += h.history.get(k, [])
            merged_val[k] += h.history.get(f'val_{k}', [])

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, k in zip(axes.ravel(), keys):
        ax.plot(merged[k], label='Treino')
        ax.plot(merged_val[k], label='Validação')
        ax.set_title(k.upper())
        ax.set_xlabel('Época')
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f" Gráficos de treino salvos em {save_path}")


def train_model():
    print("=" * 70)
    print(" RECONHECIMENTO DE EMOÇÕES ATRAVÉS DE POSTURAS CORPORAIS")
    print(f" Backbone: {CONFIG['backbone']}  |  Classes: {CONFIG['num_classes']}")
    print("=" * 70)

    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    # ---- Dados (splits oficiais, empacotados por pack_dataset.py) ----
    print("\nPASSO 1: Carregar dados...")
    try:
        train_ds, y_train = make_dataset(
            'train', CONFIG['batch_size'], CONFIG['backbone'], shuffle=True)
        val_ds, y_val = make_dataset('val', CONFIG['batch_size'], CONFIG['backbone'])
        test_ds, y_test = make_dataset('test', CONFIG['batch_size'], CONFIG['backbone'])
    except FileNotFoundError as e:
        print(f" ERRO: {e}")
        sys.exit(1)
    print(f" train: {len(y_train)} | test: {len(y_test)} amostras (de {PACKED_DIR})")

    # Diagnóstico do desbalanceamento (a loss focal é que o mitiga)
    pos_weights = compute_pos_weights(y_train)
    print(f" Desbalanceamento (neg/pos) — máx: {pos_weights.max():.1f}, "
          f"mín: {pos_weights.min():.1f}")

    # ---- Modelo ----
    print("\nPASSO 2: Construir modelo...")
    input_shape = (CONFIG['img_height'], CONFIG['img_width'], 3)
    model = EmotionCNNModels.build(CONFIG['backbone'], input_shape, CONFIG['num_classes'])
    model = EmotionCNNModels.compile_model(model, CONFIG['learning_rate'])
    print(f" Modelo criado ({model.count_params():,} parâmetros)")

    histories = []

    # ---- Fase 1: cabeça ----
    print("\nPASSO 3: Treino fase 1 (cabeça, base congelada)...")
    h1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=CONFIG['epochs_head'],
        callbacks=create_callbacks(f"emotion_{CONFIG['backbone']}", 'head'),
        verbose=1,
    )
    histories.append(h1)

    # ---- Fase 2: fine-tuning ----
    if CONFIG['backbone'] != 'custom' and CONFIG['epochs_finetune'] > 0:
        print("\nPASSO 4: Treino fase 2 (fine-tuning do topo da base)...")
        model = EmotionCNNModels.enable_finetuning(
            model, CONFIG['learning_rate_finetune'],
            from_block=CONFIG['finetune_from_block'],
        )
        h2 = model.fit(
            train_ds, validation_data=val_ds,
            epochs=CONFIG['epochs_finetune'],
            callbacks=create_callbacks(f"emotion_{CONFIG['backbone']}", 'finetune'),
            verbose=1,
        )
        histories.append(h2)

    _plot_history(histories, 'results/training_history.png')

    # ---- Limiares por classe (otimizados na validação, nunca no teste) ----
    print("\nPASSO 5: Otimizar limiares de decisão por classe na validação...")
    val_probs = model.predict(val_ds, verbose=1)
    thresholds = optimize_thresholds(y_val, val_probs)
    with open('models/thresholds.json', 'w', encoding='utf-8') as f:
        json.dump({e: float(t) for e, t in zip(EMOTIONS, thresholds)},
                  f, ensure_ascii=False, indent=2)
    print(f" Limiares por classe salvos em models/thresholds.json "
          f"(mín {thresholds.min():.2f}, máx {thresholds.max():.2f})")

    # ---- Avaliação ----
    print("\nPASSO 6: Avaliar no conjunto de teste...")
    evaluator = ModelEvaluator(model, class_names=EMOTIONS, threshold=thresholds)
    evaluator.evaluate(test_ds, y_test)

    # ---- Guardar ----
    model_path = f"models/emotion_{CONFIG['backbone']}_final.keras"
    model.save(model_path)
    with open('models/emotions.json', 'w', encoding='utf-8') as f:
        json.dump(EMOTIONS, f, ensure_ascii=False, indent=2)
    print(f"\n Modelo salvo: {model_path}")
    print(" Ordem das emoções salva: models/emotions.json")
    print("\n TREINO CONCLUÍDO.")


def parse_args():
    """Overrides de linha de comando; os defaults vêm de config.CONFIG."""
    p = argparse.ArgumentParser(description="Treino EMOTIC (posturas, multi-etiqueta)")
    p.add_argument('--backbone', choices=['custom'] + list(BACKBONES),
                   default=CONFIG['backbone'])
    p.add_argument('--epochs-head', type=int, default=CONFIG['epochs_head'])
    p.add_argument('--epochs-finetune', type=int, default=CONFIG['epochs_finetune'])
    p.add_argument('--lr', type=float, default=CONFIG['learning_rate'])
    p.add_argument('--lr-finetune', type=float, default=CONFIG['learning_rate_finetune'])
    p.add_argument('--batch-size', type=int, default=CONFIG['batch_size'])
    p.add_argument('--finetune-from-block', default=CONFIG['finetune_from_block'],
                   help="bloco da backbone a partir do qual descongelar (default: auto)")
    p.add_argument('--deterministic', action='store_true',
                   help="determinismo total de ops TF (reprodutível, mas mais lento)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    CONFIG.update(
        backbone=args.backbone,
        epochs_head=args.epochs_head,
        epochs_finetune=args.epochs_finetune,
        learning_rate=args.lr,
        learning_rate_finetune=args.lr_finetune,
        batch_size=args.batch_size,
        finetune_from_block=args.finetune_from_block,
    )

    if args.deterministic:
        tf.config.experimental.enable_op_determinism()
        print(" Determinismo total de operações TF ativado (mais lento).")

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f" GPU detectada: {len(gpus)} dispositivo(s)")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print(" Sem GPU — treino em CPU (mais lento).")
    enable_mixed_precision()

    try:
        train_model()
    except KeyboardInterrupt:
        print("\n Treino interrompido pelo utilizador.")
        sys.exit(0)
    except Exception as e:
        print(f"\n ERRO durante treino: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
