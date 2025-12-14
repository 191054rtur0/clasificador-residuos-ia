import os

# Carpeta base del proyecto (la que contiene src, data, models)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ruta al dataset (carpetas por clase dentro de data/trashnet)
DATA_DIR = os.path.join(BASE_DIR, "data", "trashnet")

# Carpeta donde se guardará el modelo entrenado
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Parámetros de imágenes
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
BATCH_SIZE = 32

# Clases del dataset (subcarpetas en data/trashnet/)
CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

NUM_CLASSES = len(CLASS_NAMES)

# Parámetros de entrenamiento
EPOCHS = 50
LEARNING_RATE = 1e-4
PATIENCE = 10  # early stopping

# Nombre de archivo del modelo y mapeo de clases
MODEL_FILENAME = "trashnet_mobilenetv2.keras"
CLASS_MAPPING_FILENAME = "class_mapping.txt"
