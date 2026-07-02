"""
Arquiteturas CNN para classificação MULTI-ETIQUETA de emoções (EMOTIC).

Decisões chave:
  - Saída: Dense(26, activation='sigmoid')  -> cada emoção é independente.
  - Loss:  BinaryFocalCrossentropy(apply_class_balancing=True) -> mitiga o
           desbalanceamento severo (ratio ~30:1) sem ter de inventar class_weights.
  - Métricas: AUC (multi_label), Precision e Recall -> "accuracy" é enganadora
              em problemas multi-etiqueta desbalanceados.
"""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import ResNet50, EfficientNetB0
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from config import CONFIG

# Bloco a partir do qual a backbone é descongelada na fase 2 (por NOME).
DEFAULT_FINETUNE_BLOCK = {
    'resnet50': 'conv5_',
    'efficientnet': 'block6',
    'efficientnetv2': 'block6',
}


def enable_mixed_precision():
    """Ativa mixed_float16 se houver GPU (em CPU torna o treino mais lento).

    Chamar ANTES de EmotionCNNModels.build(). A camada de saída fica em
    float32 (dtype explícito nas Dense finais) para estabilidade numérica
    da sigmoid + focal loss.
    """
    if tf.config.list_physical_devices('GPU'):
        keras.mixed_precision.set_global_policy('mixed_float16')
        print(" Mixed precision (mixed_float16) ativada.")


def _find_backbone(model):
    """Localiza a backbone (sub-modelo Functional) dentro do modelo de transfer learning.

    Ignora o bloco 'augmentation' (também é um keras.Model, mas não é a backbone).
    """
    for layer in model.layers:
        if isinstance(layer, keras.Model) and layer.name != 'augmentation':
            return layer
    return None


def _augmentation():
    """Augmentation DENTRO do modelo (corre na GPU e desliga-se na inferência).

    Substitui o ImageDataGenerator legado (CPU, por-imagem): flip horizontal,
    rotação ±15°, translação ±10% e zoom ±10%, como no pipeline anterior.
    """
    return keras.Sequential([
        layers.RandomFlip('horizontal', seed=CONFIG['seed']),
        layers.RandomRotation(15 / 360, fill_mode='nearest', seed=CONFIG['seed']),
        layers.RandomTranslation(0.1, 0.1, fill_mode='nearest', seed=CONFIG['seed']),
        layers.RandomZoom(0.1, fill_mode='nearest', seed=CONFIG['seed']),
    ], name='augmentation')


class EmotionCNNModels:
    """Fábrica de arquiteturas CNN."""

    @staticmethod
    def create_custom_cnn(input_shape, num_classes):
        return models.Sequential([
            layers.Input(shape=input_shape),
            _augmentation(),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='sigmoid', dtype='float32'),
        ])

    @staticmethod
    def _transfer_head(base_model, input_shape, num_classes):
        """Cabeça de classificação comum às backbones de transfer learning."""
        base_model.trainable = False  # fase 1: base congelada

        inputs = keras.Input(shape=input_shape)
        x = _augmentation()(inputs)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(num_classes, activation='sigmoid', dtype='float32')(x)
        return keras.Model(inputs, outputs)

    @staticmethod
    def create_resnet_transfer(input_shape, num_classes):
        base = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
        return EmotionCNNModels._transfer_head(base, input_shape, num_classes)

    @staticmethod
    def create_efficientnet_transfer(input_shape, num_classes):
        base = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
        return EmotionCNNModels._transfer_head(base, input_shape, num_classes)

    @staticmethod
    def build(backbone, input_shape, num_classes):
        """Constrói a arquitetura indicada em CONFIG['backbone']."""
        if backbone == 'resnet50':
            return EmotionCNNModels.create_resnet_transfer(input_shape, num_classes)
        if backbone == 'efficientnet':
            return EmotionCNNModels.create_efficientnet_transfer(input_shape, num_classes)
        if backbone == 'custom':
            return EmotionCNNModels.create_custom_cnn(input_shape, num_classes)
        raise ValueError(f"Backbone desconhecida: {backbone}")

    @staticmethod
    def _metrics():
        return [
            keras.metrics.AUC(name='auc', multi_label=True),
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
        ]

    @staticmethod
    def compile_model(model, learning_rate=1e-3):
        model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss=keras.losses.BinaryFocalCrossentropy(
                gamma=2.0, apply_class_balancing=True
            ),
            metrics=EmotionCNNModels._metrics(),
        )
        return model

    @staticmethod
    def enable_finetuning(model, learning_rate=1e-5, from_block=None):
        """
        Fase 2: descongela a backbone a partir do bloco NOMEADO `from_block`
        (p.ex. 'conv5_' na ResNet50) e recompila com learning rate baixo.

        Por nome é robusto a mudanças na enumeração de camadas entre versões
        do Keras — "últimas N camadas" por índice não é. BatchNorm fica
        congelada (boa prática de transfer learning).
        """
        base = _find_backbone(model)
        if base is None:
            print(" Modelo sem backbone congelável (provavelmente CNN custom).")
            return model

        if from_block is None:
            from_block = DEFAULT_FINETUNE_BLOCK.get(CONFIG['backbone'], 'conv5_')
        if not any(l.name.startswith(from_block) for l in base.layers):
            raise ValueError(
                f"Nenhuma camada da backbone começa por '{from_block}'. "
                f"Exemplos de nomes: {[l.name for l in base.layers[-5:]]}")

        base.trainable = True
        unfreeze = False
        n_unfrozen = 0
        for layer in base.layers:
            if layer.name.startswith(from_block):
                unfreeze = True
            layer.trainable = unfreeze and not isinstance(layer, layers.BatchNormalization)
            n_unfrozen += layer.trainable
        print(f" Fine-tuning a partir de '{from_block}': "
              f"{n_unfrozen} camadas descongeladas (BatchNorm mantida congelada).")

        return EmotionCNNModels.compile_model(model, learning_rate)


def create_callbacks(model_name, phase):
    """Callbacks de treino, NOVOS por fase. Monitoriza val_auc.

    O checkpoint leva o nome da fase ('head' | 'finetune'): assim o melhor
    modelo da fase 1 nunca é sobrescrito por uma fase 2 pior, e as duas fases
    ficam comparáveis em disco.
    """
    os.makedirs('models', exist_ok=True)

    checkpoint = ModelCheckpoint(
        f'models/{model_name}_best_{phase}.keras',
        monitor='val_auc', mode='max',
        save_best_only=True, verbose=1,
    )
    early_stop = EarlyStopping(
        monitor='val_auc', mode='max',
        patience=10, restore_best_weights=True, verbose=1,
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=4, min_lr=1e-7, verbose=1,
    )
    return [checkpoint, early_stop, reduce_lr]


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(" TESTE DO MÓDULO DE MODELOS CNN")
    print("=" * 70)
    input_shape = (CONFIG['img_height'], CONFIG['img_width'], 3)
    n = CONFIG['num_classes']
    for bb in ('custom', 'resnet50', 'efficientnet'):
        try:
            m = EmotionCNNModels.build(bb, input_shape, n)
            m = EmotionCNNModels.compile_model(m, CONFIG['learning_rate'])
            print(f" {bb}: OK ({m.count_params():,} parâmetros)")
            del m
        except Exception as e:
            print(f" {bb}: ERRO -> {e}")
