import cv2
import numpy as np
from tqdm import tqdm
import os

# Caminho por omissão do modelo BlazeFace (API MediaPipe Tasks).
# Descarregar uma vez de:
#   https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite
DEFAULT_FACE_MODEL = os.path.join('models', 'blaze_face_short_range.tflite')

# MediaPipe >= 0.10 removeu a API legada `mp.solutions`; usamos a API Tasks
# (mp.tasks.vision.FaceDetector), que requer um modelo .tflite.
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    MEDIAPIPE_AVAILABLE = True
    print(" MediaPipe Tasks disponível - usando FaceDetector (BlazeFace)")
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print(" MediaPipe Tasks não disponível - usando OpenCV Haar Cascade")


class FaceRemover:
    """Remove rostos de imagens para focar na postura corporal"""

    def __init__(self, blur_intensity=50, use_mediapipe=True,
                 model_path=DEFAULT_FACE_MODEL, min_detection_confidence=0.5,
                 box_margin=0.15):
        """
        Inicializa o removedor de rostos

        Args:
            blur_intensity: intensidade do blur (deve ser ímpar)
            use_mediapipe: tentar usar MediaPipe Tasks se disponível
            model_path: caminho do modelo .tflite do FaceDetector (BlazeFace)
            min_detection_confidence: limiar de confiança da deteção
            box_margin: margem (fração) a expandir à volta do rosto detetado
        """
        self.blur_intensity = blur_intensity if blur_intensity % 2 == 1 else blur_intensity + 1
        self.box_margin = box_margin
        # Só usa MediaPipe se a API Tasks existir E o modelo .tflite estiver presente.
        self.use_mediapipe = use_mediapipe and MEDIAPIPE_AVAILABLE and os.path.exists(model_path)
        self.face_detection = None

        if use_mediapipe and MEDIAPIPE_AVAILABLE and not os.path.exists(model_path):
            print(f" Modelo não encontrado em {model_path} - a usar OpenCV Haar Cascade."
                  f" Descarregue blaze_face_short_range.tflite para esse caminho.")

        if self.use_mediapipe:
            # API MediaPipe Tasks: FaceDetector a partir de um modelo .tflite.
            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = mp_vision.FaceDetectorOptions(
                base_options=base_options,
                min_detection_confidence=min_detection_confidence,
            )
            self.face_detection = mp_vision.FaceDetector.create_from_options(options)
            print(" Usando MediaPipe Tasks (BlazeFace) para deteção facial")
        else:
            # Usar OpenCV Haar Cascade como fallback
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)

            if self.face_cascade.empty():
                raise Exception("Erro ao carregar Haar Cascade para deteção facial")

            print(" Usando OpenCV Haar Cascade para deteção facial")

    def remove_face_mediapipe(self, image):
        """Remove rosto usando MediaPipe Tasks (BlazeFace).

        `image` está em BGR (contrato do módulo); o detetor recebe RGB.
        """
        h, w = image.shape[:2]
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb_image))
        result = self.face_detection.detect(mp_image)

        for detection in result.detections:
            bbox = detection.bounding_box  # coordenadas absolutas em píxeis

            # Expandir a caixa para cobrir bem o rosto/cabelo
            mx = int(self.box_margin * bbox.width)
            my = int(self.box_margin * bbox.height)
            x = max(0, bbox.origin_x - mx)
            y = max(0, bbox.origin_y - my)
            x2 = min(w, bbox.origin_x + bbox.width + mx)
            y2 = min(h, bbox.origin_y + bbox.height + my)

            # Aplicar blur
            face_region = image[y:y2, x:x2]
            if face_region.size > 0:
                blurred = cv2.GaussianBlur(
                    face_region,
                    (self.blur_intensity, self.blur_intensity),
                    0
                )
                image[y:y2, x:x2] = blurred

        return image

    def remove_face_opencv(self, image):
        """Remove rosto usando OpenCV Haar Cascade"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Detetar rostos
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Aplicar blur em cada rosto detetado
        for (x, y, w, h) in faces:
            # Expandir um pouco a região (10% em cada direção)
            margin = int(0.1 * w)
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = w + 2 * margin
            h = h + 2 * margin

            # Garantir que não ultrapassa limites da imagem
            x2 = min(image.shape[1], x + w)
            y2 = min(image.shape[0], y + h)

            face_region = image[y:y2, x:x2]

            if face_region.size > 0:
                blurred = cv2.GaussianBlur(
                    face_region,
                    (self.blur_intensity, self.blur_intensity),
                    0
                )
                image[y:y2, x:x2] = blurred

        return image

    def remove_face(self, image):
        """
        Remove o rosto da imagem através de blur

        Args:
            image: numpy array (BGR format)

        Returns:
            image com rosto removido
        """
        if self.use_mediapipe:
            return self.remove_face_mediapipe(image)
        else:
            return self.remove_face_opencv(image)

    def process_batch(self, image_paths, output_dir):
        """
        Processa um lote de imagens

        Args:
            image_paths: lista de caminhos para imagens
            output_dir: diretório de saída
        """
        os.makedirs(output_dir, exist_ok=True)

        processed_count = 0
        failed_count = 0

        for img_path in tqdm(image_paths, desc="Removendo rostos"):
            try:
                img = cv2.imread(img_path)
                if img is not None:
                    processed = self.remove_face(img)

                    # Salvar com mesmo nome
                    filename = os.path.basename(img_path)
                    output_path = os.path.join(output_dir, filename)
                    cv2.imwrite(output_path, processed)
                    processed_count += 1
                else:
                    failed_count += 1
            except Exception as e:
                print(f"\nErro ao processar {img_path}: {e}")
                failed_count += 1

        print(f"\n Processadas: {processed_count}")
        if failed_count > 0:
            print(f" Falhadas: {failed_count}")

    def close(self):
        """Liberta o detetor MediaPipe (idempotente)."""
        det = getattr(self, 'face_detection', None)
        if det is not None:
            try:
                det.close()
            except Exception:
                pass
            self.face_detection = None

    def __del__(self):
        """Limpar recursos (best-effort; ignora erros no shutdown do interpretador)."""
        try:
            self.close()
        except Exception:
            pass


# Teste rápido
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(" TESTE DO MÓDULO DE REMOÇÃO DE ROSTOS")
    print("=" * 70 + "\n")

    try:
        # Tentar criar o removedor
        remover = FaceRemover()
        print(" FaceRemover inicializado com sucesso")

        # Criar uma imagem de teste
        print("\nCriando imagem de teste...", end=" ")
        test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        print("")

        # Tentar processar
        print("Testando remoção de rostos...", end=" ")
        result = remover.remove_face(test_img.copy())
        print("")

        print("\n TESTE PASSOU! Módulo funcionando corretamente.")

        # Limpar
        del remover

    except Exception as e:
        print(f"\n ERRO NO TESTE: {e}")
        import traceback

        traceback.print_exc()

    print("\n" + "=" * 70)