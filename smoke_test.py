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

from config import CONFIG, EMOTIONS, SEED
from data_loader import make_dataset
from cnn_models import EmotionCNNModels, enable_mixed_precision

np.random.seed(SEED)
tf.random.set_seed(SEED)


def main(n_train, n_val, n_test, batch_size):
    print("=" * 70)
    print(" SMOKE TEST DO PIPELINE (subconjunto minúsculo, NÃO é o treino real)")
    print(f" Backbone: {CONFIG['backbone']} | remove_faces: {CONFIG.get('remove_faces')}")
    print("=" * 70)

    checks = []  # (descrição, ok)

    def check(desc, ok):
        checks.append((desc, bool(ok)))
        print(f"   [{'OK ' if ok else 'FALHOU'}] {desc}")

    # ---- 1) Dados ----
    print("\n[1/5] Carregar dados (subconjunto dos splits empacotados)...")
    try:
        train_ds, y_tr = make_dataset('train', batch_size, CONFIG['backbone'],
                                      shuffle=True, limit=n_train)
        val_ds, y_va = make_dataset('val', batch_size, CONFIG['backbone'], limit=n_val)
        test_ds, y_te = make_dataset('test', batch_size, CONFIG['backbone'], limit=n_test)
    except FileNotFoundError as e:
        print(f" ERRO: {e}")
        sys.exit(1)
    check("subconjunto não vazio", len(y_tr) and len(y_va) and len(y_te))

    Xb, yb = next(iter(train_ds))
    Xb, yb = Xb.numpy(), yb.numpy()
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
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=1, verbose=1)
    loss1 = h1.history['loss'][-1]
    check(f"loss da cabeça finito ({loss1:.4f})", np.isfinite(loss1))

    # ---- 4) Fase 2: fine-tuning (1 época) ----
    if CONFIG['backbone'] in ('resnet50', 'efficientnet'):
        print("\n[4/5] Treino fase 2 — fine-tuning (1 época)...")
        model = EmotionCNNModels.enable_finetuning(
            model, CONFIG['learning_rate_finetune'],
            from_block=CONFIG['finetune_from_block'])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=1, verbose=1)
        loss2 = h2.history['loss'][-1]
        check(f"loss do fine-tuning finito ({loss2:.4f})", np.isfinite(loss2))
    else:
        print("\n[4/5] Backbone 'custom' — sem fase de fine-tuning (ok).")

    # ---- 5) Inferência + save/load ----
    print("\n[5/5] Inferência no teste + save/load do modelo...")
    preds = model.predict(test_ds, verbose=0)
    check(f"predições shape {preds.shape}",
          preds.shape == (len(y_te), CONFIG['num_classes']))
    check("predições finitas e em [0,1] (sigmoid)",
          np.isfinite(preds).all() and preds.min() >= 0.0 and preds.max() <= 1.0)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "smoke_model.keras")
        model.save(path)
        reloaded = tf.keras.models.load_model(path)
        preds2 = reloaded.predict(test_ds, verbose=0)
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
    enable_mixed_precision()

    try:
        sys.exit(main(args.n_train, args.n_val, args.n_test, args.batch_size))
    except Exception as e:
        print(f"\n SMOKE TEST ERRO: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
