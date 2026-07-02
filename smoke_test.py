"""
Smoke test do pipeline de treino (NÃO é o treino real).

Objetivo: confirmar, em segundos, que toda a cadeia liga sem erros, usando um
subconjunto minúsculo e poucas épocas:

    dados (versão SEM ROSTO) -> modelo -> 1 época cabeça -> 1 época fine-tuning
    -> inferência -> save/load do .keras

Não serve para medir performance (as métricas com tão poucas amostras não têm
significado). Serve para apanhar erros de integração ANTES das horas de treino.

Uso:
    .venv/Scripts/python.exe smoke_test.py
    .venv/Scripts/python.exe smoke_test.py --n-train 24 --n-val 16 --n-test 16
"""

import os
import sys
import argparse
import tempfile

import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import tensorflow as tf

from config import CONFIG, EMOTIONS, SEED, IMG_ARRS_NOFACE
from data_loader import EmotionDataGenerator, load_annotations
from cnn_models import EmotionCNNModels

ANNOTATIONS_FILE = "data/emotic/annotations.json"

np.random.seed(SEED)
tf.random.set_seed(SEED)


def _report_data_source(paths):
    """Quantos crops do subconjunto têm versão sem-rosto em cache (vs fallback)."""
    if not CONFIG.get('remove_faces'):
        return None
    have = sum(
        os.path.exists(os.path.join(IMG_ARRS_NOFACE, os.path.basename(p)))
        for p in paths
    )
    return have, len(paths)


def _make_gen(paths, labels, batch_size, augment):
    return EmotionDataGenerator(
        paths, labels,
        batch_size=batch_size,
        img_size=(CONFIG['img_height'], CONFIG['img_width']),
        backbone=CONFIG['backbone'],
        augment=augment,
        shuffle=augment,
    )


def main(n_train, n_val, n_test, batch_size):
    print("=" * 70)
    print(" SMOKE TEST DO PIPELINE (subconjunto minúsculo, NÃO é o treino real)")
    print(f" Backbone: {CONFIG['backbone']} | remove_faces: {CONFIG.get('remove_faces')}")
    print("=" * 70)

    checks = []  # (descrição, ok)

    def check(desc, ok):
        checks.append((desc, bool(ok)))
        print(f"   [{'OK ' if ok else 'FALHOU'}] {desc}")

    if not os.path.exists(ANNOTATIONS_FILE):
        print(f" ERRO: {ANNOTATIONS_FILE} não existe. Corra: python load_emotic_direct.py")
        sys.exit(1)

    # ---- 1) Dados ----
    print("\n[1/5] Carregar dados (subconjunto)...")
    splits = load_annotations(ANNOTATIONS_FILE)
    X_tr, y_tr = splits['train']
    X_va, y_va = splits['val']
    X_te, y_te = splits['test']
    X_tr, y_tr = X_tr[:n_train], y_tr[:n_train]
    X_va, y_va = X_va[:n_val], y_va[:n_val]
    X_te, y_te = X_te[:n_test], y_te[:n_test]
    check("subconjunto não vazio", len(X_tr) and len(X_va) and len(X_te))

    src = _report_data_source(X_tr)
    if src is not None:
        have, total = src
        print(f"   Treino a ler do img_arrs_noface: {have}/{total} "
              f"(restantes usam fallback p/ original)")

    train_gen = _make_gen(X_tr, y_tr, batch_size, augment=True)
    val_gen = _make_gen(X_va, y_va, batch_size, augment=False)

    Xb, yb = train_gen[0]
    check(f"batch shape {Xb.shape} e labels {yb.shape}",
          Xb.ndim == 4 and Xb.shape[1:] == (CONFIG['img_height'], CONFIG['img_width'], 3)
          and yb.shape[1] == CONFIG['num_classes'])
    check("batch sem NaN/Inf", np.isfinite(Xb).all())

    # ---- 2) Modelo ----
    print("\n[2/5] Construir e compilar modelo...")
    input_shape = (CONFIG['img_height'], CONFIG['img_width'], 3)
    model = EmotionCNNModels.build(CONFIG['backbone'], input_shape, CONFIG['num_classes'])
    model = EmotionCNNModels.compile_model(model, CONFIG['learning_rate'])
    out_units = model.output_shape[-1]
    check(f"saída com {out_units} unidades (= nº emoções)", out_units == CONFIG['num_classes'])

    # ---- 3) Fase 1: cabeça (1 época) ----
    print("\n[3/5] Treino fase 1 — cabeça (1 época)...")
    h1 = model.fit(train_gen, validation_data=val_gen, epochs=1, verbose=1)
    loss1 = h1.history['loss'][-1]
    check(f"loss da cabeça finito ({loss1:.4f})", np.isfinite(loss1))

    # ---- 4) Fase 2: fine-tuning (1 época) ----
    if CONFIG['backbone'] in ('resnet50', 'efficientnet'):
        print("\n[4/5] Treino fase 2 — fine-tuning (1 época)...")
        model = EmotionCNNModels.enable_finetuning(
            model, CONFIG['finetune_layers'], CONFIG['learning_rate_finetune'])
        h2 = model.fit(train_gen, validation_data=val_gen, epochs=1, verbose=1)
        loss2 = h2.history['loss'][-1]
        check(f"loss do fine-tuning finito ({loss2:.4f})", np.isfinite(loss2))
    else:
        print("\n[4/5] Backbone 'custom' — sem fase de fine-tuning (ok).")

    # ---- 5) Inferência + save/load ----
    print("\n[5/5] Inferência no teste + save/load do modelo...")
    test_gen = _make_gen(X_te, y_te, batch_size, augment=False)
    preds = model.predict(test_gen, verbose=0)
    check(f"predições shape {preds.shape}",
          preds.shape == (len(X_te), CONFIG['num_classes']))
    check("predições finitas e em [0,1] (sigmoid)",
          np.isfinite(preds).all() and preds.min() >= 0.0 and preds.max() <= 1.0)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "smoke_model.keras")
        model.save(path)
        reloaded = tf.keras.models.load_model(path)
        preds2 = reloaded.predict(test_gen, verbose=0)
        check("modelo grava e recarrega com predições idênticas",
              np.allclose(preds, preds2, atol=1e-4))

    # ---- Resumo ----
    print("\n" + "=" * 70)
    passed = sum(ok for _, ok in checks)
    total = len(checks)
    for desc, ok in checks:
        print(f"   [{'OK ' if ok else 'FALHOU'}] {desc}")
    print("=" * 70)
    if passed == total:
        print(f" SMOKE TEST PASSOU ({passed}/{total}). O pipeline liga ponta-a-ponta.")
        print(" Pode agora correr o treino real: python train.py")
        return 0
    print(f" SMOKE TEST FALHOU ({passed}/{total}). Ver as linhas marcadas FALHOU acima.")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test do pipeline de treino")
    parser.add_argument('--n-train', type=int, default=24)
    parser.add_argument('--n-val', type=int, default=16)
    parser.add_argument('--n-test', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices('GPU')
    print(" GPU detectada." if gpus else " Sem GPU — a correr em CPU (ok para smoke test).")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    try:
        sys.exit(main(args.n_train, args.n_val, args.n_test, args.batch_size))
    except Exception as e:
        print(f"\n SMOKE TEST ERRO: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
