"""
Aplica a remoção de rostos (blur facial) aos crops .npy do EMOTIC.

Premissa do projeto: classificar emoções pela POSTURA CORPORAL, removendo a
informação facial. Este script lê cada crop original (RGB, 224x224x3, uint8) de
`data/emotic/img_arrs/`, desfoca o rosto com `FaceRemover.remove_face` e grava o
resultado, com o MESMO nome de ficheiro, em `data/emotic/img_arrs_noface/`.

Características:
  - CACHE: se o ficheiro de saída já existir, salta (reexecutável sem repetir).
  - Progresso com tqdm e resumo final (processados / rostos detetados / falhas).

Gotcha de cor (importante):
  Os arrays .npy estão em RGB. `FaceRemover.remove_face_mediapipe` faz
  `cv2.cvtColor(image, BGR2RGB)` assumindo que o input é BGR — e a DETEÇÃO
  depende da ordem de cor correta. Para o detetor receber RGB válido, passamos o
  array já convertido para BGR (RGB->BGR); assim a conversão interna BGR->RGB
  devolve o RGB original. O blur (GaussianBlur) é independente da ordem de cor.
  No fim reconvertemos BGR->RGB antes de gravar, mantendo os .npy em RGB.

Fluxo de execução do projeto:
    python load_emotic_direct.py  ->  python apply_face_removal.py  ->  python train.py

Uso:
    .venv/Scripts/python.exe apply_face_removal.py            # processa tudo
    .venv/Scripts/python.exe apply_face_removal.py --limit 20  # apenas N crops (amostra)
"""

import os
import json
import argparse

import cv2
import numpy as np
from tqdm import tqdm

from config import IMG_ARRS, IMG_ARRS_NOFACE
from face_removal import FaceRemover

ANNOTATIONS_FILE = os.path.join('data', 'emotic', 'annotations.json')


def process(limit=None):
    if not os.path.exists(ANNOTATIONS_FILE):
        raise FileNotFoundError(
            f"{ANNOTATIONS_FILE} não existe. Execute primeiro: python load_emotic_direct.py"
        )

    with open(ANNOTATIONS_FILE, 'r') as f:
        items = json.load(f)

    if limit is not None:
        items = items[:limit]

    os.makedirs(IMG_ARRS_NOFACE, exist_ok=True)
    remover = FaceRemover()

    processed = skipped = faces_detected = failed = 0

    for item in tqdm(items, desc="Removendo rostos"):
        # Resolve pelo basename contra a pasta local: annotations.json pode ter
        # caminhos absolutos de outra máquina/localização do projeto.
        name = os.path.basename(item['image_path'])
        src = os.path.join(IMG_ARRS, name)
        out_path = os.path.join(IMG_ARRS_NOFACE, name)

        # Cache: saltar apenas se a saída existir E parecer válida (não um header
        # truncado de 128 bytes, p.ex. de uma gravação interrompida por disco cheio).
        if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
            skipped += 1
            continue

        tmp_path = out_path + '.tmp'
        try:
            arr_rgb = np.load(src)  # RGB uint8 (224,224,3)

            # RGB -> BGR para que a conversão interna do detetor devolva RGB correto.
            arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
            before = arr_bgr.copy()  # remove_face muta in-place; guardar p/ detetar mudança
            result_bgr = remover.remove_face(arr_bgr)

            if not np.array_equal(before, result_bgr):
                faces_detected += 1

            # Voltar a RGB e gravar mantendo o dtype original (uint8).
            result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)

            # Gravação ATÓMICA: escreve num temporário e só depois renomeia. Se o
            # disco encher a meio, falha no .tmp e o ficheiro final nunca fica
            # corrompido (não é saltado pela cache numa reexecução).
            with open(tmp_path, 'wb') as f:
                np.save(f, result_rgb.astype(arr_rgb.dtype))
            os.replace(tmp_path, out_path)
            processed += 1
        except Exception as e:
            print(f"\nErro ao processar {src}: {e}")
            failed += 1
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    remover.close()

    print("\n" + "=" * 60)
    print(" RESUMO DA REMOÇÃO DE ROSTOS")
    print("=" * 60)
    print(f" Total de itens        : {len(items)}")
    print(f" Processados (novos)   : {processed}")
    print(f" Saltados (cache)      : {skipped}")
    print(f" Rostos detetados      : {faces_detected}")
    print(f" Falhas                : {failed}")
    print(f" Saída                 : {IMG_ARRS_NOFACE}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aplica blur facial aos crops .npy do EMOTIC")
    parser.add_argument('--limit', type=int, default=None,
                        help="Processar apenas os primeiros N crops (para testes)")
    args = parser.parse_args()
    process(limit=args.limit)
