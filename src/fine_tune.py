import tensorflow as tf
import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from .model import GlassAwareLoss

# --- CONFIGURACIÓN ---
DATA_DIR = 'data/trashnet'  # Ruta actualizada a donde tienes tus imágenes
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 15  # Pocas épocas porque es ajuste fino
LEARNING_RATE = 1e-5  # Muy bajo para no romper los pesos existentes
MODEL_PATH = "models/trashnet_mobilenetv2.keras"

def main():
    print(f"📦 Cargando modelo existente desde: {MODEL_PATH}")
    
    # Verificar que existe el dataset antes de continuar
    if not os.path.exists(DATA_DIR):
        print(f"\n❌ ERROR CRÍTICO: No se encuentra la carpeta de imágenes '{DATA_DIR}'")
        print(f"   El script busca en: {os.path.abspath(DATA_DIR)}")
        print("   👉 Verifica que la carpeta 'data' y 'trashnet' existan y estén bien escritas.\n")
        return
    
    # 1. Cargar el modelo con la Loss personalizada
    # Necesitamos pasar custom_objects para que Keras entienda GlassAwareLoss
    try:
        model = tf.keras.models.load_model(
            MODEL_PATH,
            custom_objects={'GlassAwareLoss': GlassAwareLoss}
        )
    except OSError:
        print("❌ No se encontró el modelo. Asegúrate de que el archivo existe.")
        return

    # 2. Preparar los datos (con aumento de datos para mejorar texturas)
    print("🔄 Preparando generadores de datos...")
    train_datagen = ImageDataGenerator(
        # rescale=1./255,  <-- ELIMINADO: El modelo ya tiene preprocess_input interno
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.1,
        zoom_range=0.2,         # Importante para ver detalles de textura
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2    # Usar 20% para validar
    )

    train_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='sparse',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='sparse',
        subset='validation'
    )

    # 3. Estrategia de Fine-Tuning (Descongelar capas)
    print("🔓 Descongelando capas base para ajuste fino...")
    
    # Buscar la capa base (MobileNetV2) dentro del modelo
    # Nota: En tu arquitectura, MobileNetV2 suele ser la capa con índice 2 o 3, 
    # o podemos buscarla por tipo si tiene nombre.
    base_model = None
    for layer in model.layers:
        if 'mobilenetv2' in layer.name:
            base_model = layer
            break
    
    if base_model:
        base_model.trainable = True
        
        # Opcional: Congelar las primeras 100 capas y solo entrenar las últimas
        # Esto ayuda a mantener las características básicas y solo refinar las complejas
        for layer in base_model.layers[:100]:
            layer.trainable = False
            
        print("   ✅ Capas superiores de MobileNetV2 descongeladas.")
    else:
        print("   ⚠️ No se encontró capa base MobileNetV2 explícita, se entrenará todo el modelo.")

    # 4. Re-compilar con Learning Rate muy bajo
    # Usamos la misma loss personalizada
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=GlassAwareLoss(glass_weight=3.0),
        metrics=['accuracy']
    )

    # --- MEJORA: Calcular pesos de clase para balancear el aprendizaje ---
    # Esto ayuda si el modelo confunde clases (ej. plástico vs cartón) por desbalance
    print("⚖️  Calculando pesos de clases...")
    try:
        # Obtener las etiquetas del generador de entrenamiento
        labels = train_generator.classes
        unique, counts = np.unique(labels, return_counts=True)
        total_samples = np.sum(counts)
        n_classes = len(unique)
        # Fórmula para equilibrar: w_j = n_samples / (n_classes * n_samples_j)
        class_weights = dict(zip(unique, total_samples / (n_classes * counts)))
        print(f"   Pesos calculados: {class_weights}")
    except Exception as e:
        print(f"   ⚠️ No se pudieron calcular pesos automáticos: {e}")
        class_weights = None

    # --- MEJORA: Callbacks para evitar 'olvido catastrófico' ---
    # EarlyStopping con restore_best_weights=True es la clave para "no olvidar"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(filepath="models/trashnet_mobilenetv2_best.h5", monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    # 5. Entrenar
    print("🚀 Iniciando re-entrenamiento (Fine-Tuning)...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks,
        class_weight=class_weights
    )

    # 6. Guardar el modelo mejorado
    save_path = "models/trashnet_mobilenetv2_finetuned.h5"
    model.save(save_path)
    print(f"💾 Modelo mejorado guardado en: {save_path}")
    print("ℹ️  Actualiza tu app.py para cargar este nuevo modelo si los resultados son buenos.")

if __name__ == "__main__":
    main()