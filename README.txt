Proyecto IA - Clasificador de Basura con MobileNetV2 + Streamlit
----------------------------------------------------------------

Estructura principal:

- src/
    - __init__.py
    - config.py
    - data.py
    - model.py
    - train.py
    - evaluate.py
- models/           (se generará el modelo entrenado)
- data/trashnet/    (subcarpetas: cardboard, glass, metal, paper, plastic, trash)
- app.py            (aplicación web con Streamlit)

Pasos básicos:

1) Crear entorno virtual y activar (en la carpeta del proyecto):
   python -m venv venv
   venv\Scripts\activate   (en Windows)

2) Instalar dependencias:
   pip install -r requirements.txt

3) Colocar las imágenes del dataset en:
   data/trashnet/cardboard
   data/trashnet/glass
   data/trashnet/metal
   data/trashnet/paper
   data/trashnet/plastic
   data/trashnet/trash

4) Entrenar el modelo:
   python -m src.train

5) Ejecutar la app web:
   streamlit run app.py
