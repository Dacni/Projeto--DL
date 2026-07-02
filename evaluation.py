"""
Avaliação multi-etiqueta de modelos EMOTIC.

Métricas honestas para o problema:
  - mAP (mean Average Precision) macro e micro -> métrica de referência no EMOTIC.
  - AP por classe -> mostra quais emoções o modelo realmente aprende.
  - F1 / Precision / Recall (macro e micro) a um limiar configurável.

NOTA: "accuracy" e matriz de confusão multiclasse não se aplicam a um
problema multi-etiqueta e por isso não são usadas aqui.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score,
    classification_report,
)

from config import CONFIG, EMOTIONS


def optimize_thresholds(y_true, y_probs, grid=None):
    """
    Limiar de decisão POR CLASSE que maximiza o F1 na validação, em vez do
    0.5 global. Classes sem sinal na validação (melhor F1 = 0) mantêm 0.5.

    Returns:
        np.ndarray (n_classes,) de limiares em [0, 1].
    """
    grid = np.arange(0.05, 0.96, 0.01) if grid is None else np.asarray(grid)
    y_true = np.asarray(y_true)
    thresholds = np.full(y_true.shape[1], 0.5, dtype=np.float32)
    for c in range(y_true.shape[1]):
        f1s = np.array([f1_score(y_true[:, c], y_probs[:, c] >= t, zero_division=0)
                        for t in grid])
        if f1s.max() > 0:
            thresholds[c] = grid[int(f1s.argmax())]
    return thresholds


class ModelEvaluator:
    """Avalia um modelo multi-etiqueta treinado."""

    def __init__(self, model, class_names=None, threshold=None):
        """`threshold` pode ser um escalar (global) ou um array por classe
        (ver optimize_thresholds)."""
        self.model = model
        self.class_names = list(class_names) if class_names is not None else list(EMOTIONS)
        if threshold is None:
            threshold = CONFIG['classification_threshold']
        self.threshold = np.asarray(threshold, dtype=np.float32)

    def evaluate(self, dataset, y_true, save_dir='results'):
        """Avalia o modelo num tf.data.Dataset (SEM shuffle, na ordem de y_true)."""
        os.makedirs(save_dir, exist_ok=True)
        y_true = np.asarray(y_true, dtype=np.float32)
        y_probs = self.model.predict(dataset, verbose=1)
        y_pred = (y_probs >= self.threshold).astype(int)

        # mAP (não depende de limiar)
        map_macro = average_precision_score(y_true, y_probs, average='macro')
        map_micro = average_precision_score(y_true, y_probs, average='micro')

        # Métricas a limiar fixo
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        f1_micro = f1_score(y_true, y_pred, average='micro', zero_division=0)
        prec_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
        rec_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)

        print("\n" + "=" * 60)
        print(" RESULTADOS (multi-etiqueta)")
        print("=" * 60)
        print(f"  mAP (macro):   {map_macro:.4f}")
        print(f"  mAP (micro):   {map_micro:.4f}")
        print(f"  F1  (macro):   {f1_macro:.4f}")
        print(f"  F1  (micro):   {f1_micro:.4f}")
        print(f"  Precision (macro): {prec_macro:.4f}")
        print(f"  Recall    (macro): {rec_macro:.4f}")

        # AP por classe
        ap_per_class = average_precision_score(y_true, y_probs, average=None)
        self._save_per_class_report(y_true, y_pred, ap_per_class, save_dir)
        self._plot_ap_per_class(ap_per_class, save_dir)

        return {
            'map_macro': map_macro, 'map_micro': map_micro,
            'f1_macro': f1_macro, 'f1_micro': f1_micro,
            'precision_macro': prec_macro, 'recall_macro': rec_macro,
            'ap_per_class': ap_per_class,
            'y_true': y_true, 'y_pred': y_pred, 'y_probs': y_probs,
        }

    def _save_per_class_report(self, y_true, y_pred, ap_per_class, save_dir):
        report = classification_report(
            y_true, y_pred, target_names=self.class_names,
            digits=4, zero_division=0,
        )
        ap_df = pd.DataFrame({
            'emotion': self.class_names,
            'support': y_true.sum(axis=0).astype(int),
            'average_precision': ap_per_class,
            'threshold': np.broadcast_to(self.threshold, (len(self.class_names),)),
        }).sort_values('average_precision', ascending=False)

        path = os.path.join(save_dir, 'classification_report.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write("RELATÓRIO DE CLASSIFICAÇÃO MULTI-ETIQUETA\n")
            f.write("=" * 60 + "\n\n")
            if self.threshold.ndim == 0:
                f.write(f"Limiar: {float(self.threshold)} (global)\n\n")
            else:
                f.write("Limiar: por classe, otimizado para F1 na validação "
                        "(coluna 'threshold' abaixo)\n\n")
            f.write(report + "\n\n")
            f.write("Average Precision por emoção (ordenado):\n")
            f.write(ap_df.to_string(index=False))
        print(f" Relatório salvo em {path}")
        ap_df.to_csv(os.path.join(save_dir, 'ap_per_class.csv'), index=False)

    def _plot_ap_per_class(self, ap_per_class, save_dir):
        order = np.argsort(ap_per_class)
        names = [self.class_names[i] for i in order]
        plt.figure(figsize=(10, 9))
        plt.barh(names, ap_per_class[order], color='steelblue')
        plt.xlabel('Average Precision')
        plt.title('AP por emoção')
        plt.tight_layout()
        path = os.path.join(save_dir, 'ap_per_class.png')
        plt.savefig(path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f" Gráfico AP por classe salvo em {path}")


if __name__ == "__main__":
    print(" TESTE DO MÓDULO DE AVALIAÇÃO (optimize_thresholds, dados sintéticos)")
    rng = np.random.default_rng(42)
    n = 500
    y_true = (rng.random((n, 3)) < [0.5, 0.1, 0.02]).astype(float)
    # probs correlacionadas com y_true mas com escalas diferentes por classe
    y_probs = np.clip(y_true * [0.4, 0.3, 0.2] + rng.random((n, 3)) * 0.5, 0, 1)

    th = optimize_thresholds(y_true, y_probs)
    assert th.shape == (3,) and ((th >= 0.05) & (th <= 0.95)).all()

    # F1 com limiares otimizados >= F1 com 0.5 global (em cada classe)
    for c in range(3):
        f1_opt = f1_score(y_true[:, c], y_probs[:, c] >= th[c], zero_division=0)
        f1_05 = f1_score(y_true[:, c], y_probs[:, c] >= 0.5, zero_division=0)
        assert f1_opt >= f1_05, f"classe {c}: {f1_opt:.3f} < {f1_05:.3f}"

    # classe sem positivos na validação mantém o fallback 0.5
    y_true[:, 2] = 0
    th2 = optimize_thresholds(y_true, y_probs)
    assert th2[2] == 0.5

    print(" TESTE PASSOU.")
