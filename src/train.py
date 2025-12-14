import os
import matplotlib.pyplot as plt
import tensorflow as tf

from .config import (
    MODEL_DIR,
    MODEL_FILENAME,
    CLASS_MAPPING_FILENAME,
    CLASS_NAMES,
    EPOCHS,
    PATIENCE,
    LEARNING_RATE,
)
from .data import create_datasets
# Asegúrate de que model.py tenga build_glass_sensitive_model (la versión 2.0 que te pasé)
from .model import build_model, build_glass_sensitive_model

def plot_history(history, output_path):
    """Grafica accuracy y loss, soportando nombres de métricas v1 y v2"""
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    
    # Intentar obtener métricas con nombres viejos O nuevos
    glass_prec = history.history.get("glass_precision", history.history.get("glass_prec", []))
    val_glass_prec = history.history.get("val_glass_precision", history.history.get("val_glass_prec", []))
    
    glass_rec = history.history.get("glass_recall", history.history.get("glass_rec", []))
    val_glass_rec = history.history.get("val_glass_recall", history.history.get("val_glass_rec", []))

    epochs_range = range(1, len(acc) + 1)

    # Crear figura dinámica
    has_metrics = bool(glass_prec or glass_rec)
    fig_width = 12 if has_metrics else 8
    num_plots = 1 + bool(glass_prec) + bool(glass_rec)
    
    plt.figure(figsize=(fig_width, 4))
    
    # 1. Accuracy General
    plt.subplot(1, num_plots, 1)
    plt.plot(epochs_range, acc, label="Train")
    plt.plot(epochs_range, val_acc, label="Val")
    plt.title("Exactitud General")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_idx = 2
    # 2. Precisión Vidrio
    if glass_prec:
        plt.subplot(1, num_plots, plot_idx)
        plt.plot(epochs_range, glass_prec, label="Train", color='green')
        plt.plot(epochs_range, val_glass_prec, label="Val", color='lime')
        plt.title("Precisión Vidrio")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plot_idx += 1
    
    # 3. Recall Vidrio
    if glass_rec:
        plt.subplot(1, num_plots, plot_idx)
        plt.plot(epochs_range, glass_rec, label="Train", color='blue')
        plt.plot(epochs_range, val_glass_rec, label="Val", color='cyan')
        plt.title("Recall Vidrio")
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, "accuracy_analysis_v2.png"), dpi=100)
    plt.close()

    # Gráfico de Loss separado
    plt.figure(figsize=(8, 4))
    plt.plot(epochs_range, loss, label="Train")
    plt.plot(epochs_range, val_loss, label="Val")
    plt.title("Pérdida (Loss)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_path, "loss_v2.png"), dpi=100)
    plt.close()

def save_class_mapping(output_path):
    mapping_path = os.path.join(output_path, CLASS_MAPPING_FILENAME)
    with open(mapping_path, "w", encoding="utf-8") as f:
        for idx, name in enumerate(CLASS_NAMES):
            f.write(f"{idx}:{name}\n")

def evaluate_class_specific(model, test_ds):
    print("\n📊 EVALUACIÓN DETALLADA:")
    
    # Matriz de confusión simple acumulada
    confusion = {cls: {cls2: 0 for cls2 in CLASS_NAMES} for cls in CLASS_NAMES}
    
    print("Calculando matriz de confusión...")
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        pred_idxs = tf.argmax(preds, axis=1).numpy()
        true_idxs = labels.numpy() # Asumiendo que labels no son one-hot en el dataset final
        # Si labels son one-hot: true_idxs = tf.argmax(labels, axis=1).numpy()
        
        for t, p in zip(true_idxs, pred_idxs):
            t_name = CLASS_NAMES[t]
            p_name = CLASS_NAMES[p]
            confusion[t_name][p_name] += 1

    # Imprimir bonito
    print(f"{'REAL':<10} | {'PREDICCIÓN (Filas=Real, Cols=Pred)':<50}")
    header = " " * 10 + " ".join([f"{c[:4]:>5}" for c in CLASS_NAMES])
    print(header)
    print("-" * 60)
    
    for real_class in CLASS_NAMES:
        row_str = f"{real_class:<10}"
        total = sum(confusion[real_class].values())
        correct = confusion[real_class][real_class]
        acc = (correct / total * 100) if total > 0 else 0
        
        for pred_class in CLASS_NAMES:
            val = confusion[real_class][pred_class]
            row_str += f"{val:5d}"
        
        print(f"{row_str} | Acc: {acc:.1f}%")

def main(use_glass_sensitive=True):
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ---------------------------------------------------------
    # SEGURIDAD: Cambiar nombre para NO borrar el modelo de tu amigo
    # ---------------------------------------------------------
    if use_glass_sensitive:
        SAFE_MODEL_NAME = "trashnet_glass_v2.keras"
        print(f"\n🛡️  MODO SEGURO: El modelo se guardará como '{SAFE_MODEL_NAME}'")
        print("    El modelo de tu amigo NO será tocado.")
    else:
        SAFE_MODEL_NAME = MODEL_FILENAME

    print("Creando datasets...")
    train_ds, val_ds, test_ds = create_datasets()

    print("Construyendo modelo...")
    
    if use_glass_sensitive:
        print("🚀 Usando arquitectura Multi-Escala V2 (Optimizada para Vidrio)...")
        # Este modelo YA viene compilado desde model.py con la Loss especial
        model = build_glass_sensitive_model()
        
        # Métrica clave para el vidrio (usamos el nombre definido en model.py v2)
        monitor_metric = "val_glass_rec" 
        monitor_mode = "max"
    else:
        print("⚠️ Usando arquitectura estándar...")
        model = build_model()
        # Compilación manual para el modelo estándar
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        monitor_metric = "val_accuracy"
        monitor_mode = "max"

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=PATIENCE + 5, # Un poco más de paciencia para la nueva arquitectura
            restore_best_weights=True,
            mode=monitor_mode,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(MODEL_DIR, SAFE_MODEL_NAME.replace('.keras', '_checkpoint.keras')),
            monitor=monitor_metric,
            save_best_only=True,
            mode=monitor_mode,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor_metric,
            factor=0.5,
            patience=3,
            verbose=1,
            mode=monitor_mode,
            min_lr=1e-6
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(MODEL_DIR, "training_log_v2.csv"))
    ]

    print("\nIniciando entrenamiento...")
    try:
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS,
            callbacks=callbacks,
            # NOTA: No usamos class_weight aquí porque GlassAwareLoss ya lo maneja internamente
            verbose=1
        )
    except KeyboardInterrupt:
        print("\n⚠️ Entrenamiento detenido por usuario. Guardando lo que tenemos...")
        history = None

    if history:
        print("Guardando gráficos...")
        plot_history(history, MODEL_DIR)

    print("Guardando mapeo de clases...")
    save_class_mapping(MODEL_DIR)

    print("\nEVALUACIÓN FINAL...")
    # Evaluación general
    results = model.evaluate(test_ds, verbose=0)
    print(f"Loss: {results[0]:.4f}")
    # Buscar accuracy en los resultados (el índice puede variar)
    for name, val in zip(model.metrics_names, results):
        if name == 'accuracy':
            print(f"Accuracy General: {val:.2%}")

    # Evaluación detallada
    evaluate_class_specific(model, test_ds)

    # Guardado Final Seguro
    final_path = os.path.join(MODEL_DIR, SAFE_MODEL_NAME)
    model.save(final_path) # Ya tiene formato keras por extensión
    print(f"\n✅ MODELO GUARDADO EXITOSAMENTE EN: {final_path}")
    print(f"ℹ️  Para usar este modelo, cambia src/config.py a: MODEL_FILENAME = '{SAFE_MODEL_NAME}'")

if __name__ == "__main__":
    # Activamos True para usar la nueva arquitectura V2
    main(use_glass_sensitive=True)