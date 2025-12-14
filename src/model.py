import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from .config import IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES, LEARNING_RATE, CLASS_NAMES


class GlassAwareLoss(tf.keras.losses.Loss):
    """Loss personalizada que da más peso a errores en clasificación de vidrio"""
    def __init__(self, glass_weight=3.0, name='glass_aware_loss', **kwargs):
        super().__init__(name=name, **kwargs)
        self.glass_weight = glass_weight
        self.glass_class_idx = CLASS_NAMES.index('glass') if 'glass' in CLASS_NAMES else 1
        
    def call(self, y_true, y_pred):
        # Loss normal de cross-entropy
        ce_loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
        
        # Identificar qué muestras son realmente vidrio
        is_glass = tf.equal(y_true, self.glass_class_idx)
        is_glass = tf.cast(is_glass, tf.float32)
        
        # Aumentar peso para muestras de vidrio
        weights = 1.0 + (self.glass_weight - 1.0) * is_glass
        weighted_loss = ce_loss * weights
        
        return tf.reduce_mean(weighted_loss)

    def get_config(self):
        config = super().get_config()
        config.update({"glass_weight": self.glass_weight})
        return config


def build_model() -> tf.keras.Model:
    input_shape = (IMG_HEIGHT, IMG_WIDTH, 3)

    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomTranslation(0.05, 0.05),
            layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # primera etapa: congelada

    inputs = layers.Input(shape=input_shape, name="input_image")
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    
    # OBTENER FEATURES ESPECÍFICOS PARA VIDRIO
    # 1. Features generales
    general_features = layers.GlobalAveragePooling2D(name="global_pool")(x)
    
    # 2. Features específicos para transparencia/reflejos (características de vidrio)
    # Usar una capa convolucional para detectar patrones de vidrio
    glass_detection_branch = layers.Conv2D(
        32, (3, 3), activation='relu', name='glass_conv'
    )(x)
    glass_detection_branch = layers.GlobalAveragePooling2D(name='glass_pool')(glass_detection_branch)
    glass_detection_branch = layers.Dense(64, activation='relu', name='glass_features')(glass_detection_branch)
    
    # 3. Combinar features generales + específicos de vidrio
    combined_features = layers.Concatenate(name='combined_features')([
        general_features, 
        glass_detection_branch
    ])
    
    # Capas densas con regularización
    x = layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(combined_features)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="TrashNet_MobileNetV2_GlassOptimized")

    # Usar nuestra loss personalizada que enfatiza el vidrio
    glass_loss = GlassAwareLoss(glass_weight=3.0)  # 3x más peso para errores con vidrio
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=glass_loss,  # ← Cambiado a nuestra loss personalizada
        metrics=["accuracy"],
    )

    model.summary()
    return model


def build_glass_sensitive_model():
    """Versión alternativa aún más enfocada en vidrio - CORREGIDA"""
    input_shape = (IMG_HEIGHT, IMG_WIDTH, 3)
    
    inputs = layers.Input(shape=input_shape)
    
    # Base model
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False
    
    # Preprocesar la entrada
    x = preprocess_input(inputs)
    x = base_model(x, training=False)
    
    # Para obtener características de capas tempranas, necesitamos un modelo intermedio
    # Crear un modelo que extraiga características de una capa intermedia
    intermediate_layer_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer('block_1_expand_relu').output
    )
    
    # Extraer características de la capa intermedia
    intermediate_features = intermediate_layer_model(preprocess_input(inputs))
    
    # Múltiples niveles de pooling para capturar diferentes características
    pool1 = layers.GlobalAveragePooling2D()(x)  # Features finales
    pool2 = layers.GlobalMaxPooling2D()(x)      # Features finales
    texture_features = layers.GlobalAveragePooling2D()(intermediate_features)  # Features tempranas
    
    # Combinar todas las características
    combined = layers.Concatenate()([pool1, pool2, texture_features])
    
    # Capas de clasificación enfocadas en vidrio
    x = layers.Dense(128, activation='relu')(combined)
    x = layers.Dropout(0.5)(x)
    
    # Capa adicional específica para características de vidrio
    glass_specific = layers.Dense(64, activation='relu', name='glass_specific_layer')(x)
    glass_specific = layers.Dropout(0.3)(glass_specific)
    
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(glass_specific)
    
    model = models.Model(inputs, outputs, name="TrashNet_GlassSensitive")
    
    # Metrics específicas para vidrio
    glass_idx = CLASS_NAMES.index('glass') if 'glass' in CLASS_NAMES else 1
    glass_precision = tf.keras.metrics.Precision(class_id=glass_idx, name='glass_precision')
    glass_recall = tf.keras.metrics.Recall(class_id=glass_idx, name='glass_recall')
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE * 0.5),  # LR más bajo
        loss=GlassAwareLoss(glass_weight=3.5),  # Más peso para vidrio
        metrics=['accuracy', glass_precision, glass_recall]
    )
    
    model.summary()
    return model