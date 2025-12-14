import os
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import tensorflow as tf

from .config import MODEL_DIR, MODEL_FILENAME, CLASS_NAMES
from .data import create_datasets


def main():
    model_path = os.path.join(MODEL_DIR, MODEL_FILENAME)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No se encontró el modelo en {model_path}")

    print("Cargando modelo...")
    model = tf.keras.models.load_model(model_path)

    _, _, test_ds = create_datasets()

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        preds = model.predict(images)
        pred_classes = np.argmax(preds, axis=1)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(pred_classes.tolist())

    print("Reporte de clasificación:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("Matriz de Confusión")
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45)
    plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"))
    plt.close()

    print("Matriz de confusi?n guardada en models/confusion_matrix.png")


if __name__ == "__main__":
    main()
