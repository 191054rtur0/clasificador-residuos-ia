# Clasificador de Basura con IA

Clasifica residuos (cartón, vidrio, metal, papel, plástico y basura común) usando MobileNetV2 y Streamlit.

## Estructura
- src/
  - config.py
  - data.py
  - model.py
  - train.py
  - evaluate.py
- models/ (aqu? se guarda el modelo entrenado)
- data/trashnet/ (subcarpetas: cardboard, glass, metal, paper, plastic, trash)
- app.py (interfaz web en Streamlit)

## Uso r?pido
1) Crear y activar el entorno virtual:
   python -m venv venv
   venv\Scripts\activate
2) Instalar dependencias:
   pip install -r requirements.txt
3) Colocar el dataset en data/trashnet/ con sus subcarpetas.
4) Entrenar el modelo:
   python -m src.train
5) (Opcional) Evaluar:
   python -m src.evaluate
6) Ejecutar la app web:
   streamlit run app.py

Notas:
- El modelo se guarda como models/trashnet_mobilenetv2.keras
- Ajusta hiperparámetros en src/config.py si lo necesitas.
