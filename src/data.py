import os
import random
from typing import List, Tuple

import tensorflow as tf

from .config import DATA_DIR, CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


def _get_filepaths_and_labels(
    data_dir: str,
    class_names: List[str],
) -> Tuple[List[str], List[int]]:
    filepaths = []
    labels = []

    missing_dirs = [cls for cls in class_names if not os.path.isdir(os.path.join(data_dir, cls))]
    if missing_dirs:
        raise FileNotFoundError(
            f"Faltan carpetas de clase en {data_dir}: {', '.join(missing_dirs)}"
        )

    for idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)

        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                filepaths.append(os.path.join(class_dir, fname))
                labels.append(idx)

    if not filepaths:
        raise ValueError(f"No se encontraron imágenes en {data_dir}")

    combined = list(zip(filepaths, labels))
    random.shuffle(combined)
    filepaths, labels = zip(*combined)

    return list(filepaths), list(labels)


def _apply_general_augmentation(image):
    """Aumentación general para todas las clases - PURA TF"""
    # Random flip
    image = tf.image.random_flip_left_right(image)
    
    # Random brightness (ligero)
    image = tf.image.random_brightness(image, max_delta=0.1)
    
    # Random contrast (muy ligero)
    image = tf.image.random_contrast(image, lower=0.95, upper=1.05)
    
    # Random saturation (muy ligero)
    image = tf.image.random_saturation(image, lower=0.95, upper=1.05)
    
    # Random hue (muy ligero)
    image = tf.image.random_hue(image, max_delta=0.02)
    
    return image


def _apply_glass_specific_augmentation(image):
    """Aumentación específica para vidrio - PURA TF"""
    # 1. Brillo variable (el vidrio refleja luz de manera variable)
    image = tf.image.random_brightness(image, max_delta=0.25)
    
    # 2. Contraste variable (vidrio puede verse opaco o transparente)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    
    # 3. Simular diferentes condiciones de iluminación
    if tf.random.uniform(()) > 0.5:
        # Aumentar canal azul ligeramente
        r, g, b = tf.split(image, 3, axis=-1)
        b = b * tf.random.uniform([], 1.0, 1.3)
        image = tf.concat([r, g, b], axis=-1)
    
    # 4. Añadir 'brillo' o 'highlights' (reflejos en vidrio)
    if tf.random.uniform(()) > 0.7:
        highlight = tf.random.uniform([IMG_HEIGHT, IMG_WIDTH, 3], 0.8, 1.0)
        image = tf.minimum(image * highlight, 1.0)
    
    # 5. Distorsión para vidrio
    if tf.random.uniform(()) > 0.7:
        # Ruido gaussiano leve
        noise = tf.random.normal(tf.shape(image), mean=0.0, stddev=0.02)
        image = image + noise
        image = tf.clip_by_value(image, 0.0, 1.0)
        
        # Más variación de brillo
        image = tf.image.random_brightness(image, max_delta=0.15)
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    
    return image


def _preprocess_image(path: tf.Tensor, label: tf.Tensor, training: bool = False):
    """Preprocesamiento con aumentación específica para vidrio"""
    # Leer y decodificar imagen
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    
    # Redimensionar
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    
    # Convertir a float32 y normalizar a [0, 1]
    image = tf.cast(image, tf.float32) / 255.0
    
    # Aplicar aumentación si está en modo entrenamiento
    if training:
        # Índice del vidrio
        glass_idx = CLASS_NAMES.index('glass') if 'glass' in CLASS_NAMES else 1
        
        # Aumentación general para todas las clases
        image = _apply_general_augmentation(image)
        
        # Aumentación específica solo para vidrio
        if tf.equal(label, glass_idx):
            image = _apply_glass_specific_augmentation(image)
    
    # Aplicar normalización específica para MobileNetV2
    # Media y desviación estándar de ImageNet
    image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    
    return image, label


def _configure_dataset(ds: tf.data.Dataset, training: bool = False):
    """Configura dataset con optimizaciones"""
    AUTOTUNE = tf.data.AUTOTUNE
    
    # Mapear preprocesamiento (con o sin aumentación)
    ds = ds.map(
        lambda path, label: _preprocess_image(path, label, training),
        num_parallel_calls=AUTOTUNE
    )
    
    # Optimizaciones
    if training:
        ds = ds.shuffle(1000, seed=RANDOM_SEED, reshuffle_each_iteration=True)
    
    ds = ds.batch(BATCH_SIZE)
    ds = ds.cache()
    ds = ds.prefetch(AUTOTUNE)
    
    return ds


def create_datasets(
    train_split: float = 0.7,
    val_split: float = 0.2,
):
    """Crea datasets de entrenamiento, validación y test"""
    filepaths, labels = _get_filepaths_and_labels(DATA_DIR, CLASS_NAMES)
    total = len(filepaths)
    
    if total == 0:
        raise ValueError(f"No se encontraron imágenes en {DATA_DIR}")
    
    # Calcular splits
    train_end = int(total * train_split)
    val_end = train_end + int(total * val_split)

    # Dividir datos
    train_paths = filepaths[0:train_end]
    train_labels = labels[0:train_end]

    val_paths = filepaths[train_end:val_end]
    val_labels = labels[train_end:val_end]

    test_paths = filepaths[val_end:]
    test_labels = labels[val_end:]

    # Crear datasets
    train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    test_ds = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))

    # Configurar datasets
    train_ds = _configure_dataset(train_ds, training=True)
    val_ds = _configure_dataset(val_ds, training=False)
    test_ds = _configure_dataset(test_ds, training=False)

    # Estadísticas
    print(f"\n📊 DISTRIBUCIÓN DEL DATASET:")
    print(f"   Total imágenes: {total}")
    print(f"   Entrenamiento: {len(train_paths)} ({train_split*100:.0f}%)")
    print(f"   Validación: {len(val_paths)} ({val_split*100:.0f}%)")
    print(f"   Test: {len(test_paths)} ({100-train_split*100-val_split*100:.0f}%)")
    
    # Distribución por clase
    print(f"\n📈 DISTRIBUCIÓN POR CLASE:")
    for idx, class_name in enumerate(CLASS_NAMES):
        train_count = train_labels.count(idx)
        val_count = val_labels.count(idx)
        test_count = test_labels.count(idx)
        total_class = train_count + val_count + test_count
        print(f"   {class_name:10s}: {total_class:4d} total "
              f"({train_count}/{val_count}/{test_count} train/val/test)")

    return train_ds, val_ds, test_ds


def get_class_distribution():
    """Obtiene distribución completa por clase"""
    filepaths, labels = _get_filepaths_and_labels(DATA_DIR, CLASS_NAMES)
    
    distribution = {class_name: 0 for class_name in CLASS_NAMES}
    for label in labels:
        distribution[CLASS_NAMES[label]] += 1
    
    return distribution


# Función para preprocesar una sola imagen en inferencia
def preprocess_single_image(image_bytes):
    """Preprocesa una imagen para inferencia"""
    # Decodificar
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    
    # Redimensionar manteniendo aspecto (con padding si es necesario)
    image = tf.image.resize_with_pad(image, IMG_HEIGHT, IMG_WIDTH)
    
    # Normalizar
    image = tf.cast(image, tf.float32) / 255.0
    image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    
    # Añadir dimensión de batch
    image = tf.expand_dims(image, axis=0)
    
    return image