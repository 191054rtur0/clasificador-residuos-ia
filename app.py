import tensorflow as tf
import streamlit as st
import numpy as np
from PIL import Image
import os
import io
from src.model import GlassAwareLoss

# Configuración de página
st.set_page_config(
    page_title="Clasificador de Residuos IA",
    page_icon="♻️",
    layout="centered"
)

# Cargar modelo con cache
@st.cache_resource
def load_model():
    # Buscar el modelo
    model_paths = [
        "models/trashnet_mobilenetv2_finetuned.h5",
        "models/trashnet_mobilenetv2_inference.keras",
        "models/trashnet_mobilenetv2.keras", 
        "models/trashnet_mobilenetv2.h5"
    ]
    
    for MODEL_PATH in model_paths:
        if os.path.exists(MODEL_PATH):
            st.info(f"📦 Cargando modelo: {MODEL_PATH}")
            try:
                # Intentar cargar normalmente
                model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'GlassAwareLoss': GlassAwareLoss})
                st.success("✅ Modelo cargado exitosamente")
                return model
            except Exception as e:
                st.warning(f"⚠️ Primer intento falló: {e}")
                try:
                    # Cargar sin compilar
                    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
                    # Compilar con config simple
                    model.compile(
                        optimizer='adam',
                        loss='sparse_categorical_crossentropy',
                        metrics=['accuracy']
                    )
                    st.success("✅ Modelo cargado con compile=False")
                    return model
                except Exception as e2:
                    st.error(f"❌ Segundo intento falló: {e2}")
                    continue
    
    st.error("❌ No se encontró ningún modelo válido")
    return None

# Clases
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

def preprocess_image(image):
    """Preprocesa una imagen para el modelo"""
    img = image.resize((224, 224))
    img_array = np.array(img)  # <-- CORREGIDO: Enviar valores 0-255 crudos
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def main():
    st.title("♻️ Clasificador de Residuos con IA")
    st.markdown("""
    Sube una imagen de un residuo y la IA lo clasificará en:
    **cardboard, glass, metal, paper, plastic o trash**.
    """)
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Información del Modelo")
        st.markdown("""
        - **Arquitectura**: CNN (MobileNetV2)
        - **Precisión**: ~51% (mejorable)
        - **Clases**: 6 tipos de residuos
        - **Entrenado con**: Data augmentation específica para vidrio
        """)
        
        if st.button("🔄 Recargar Modelo"):
            st.cache_resource.clear()
            st.experimental_rerun()
    
    # Cargar modelo
    model = load_model()
    
    if model is None:
        st.error("""
        **Solución:**
        1. Entrena un modelo primero: `python -m src.train`
        2. Asegúrate que el modelo esté en la carpeta `models/`
        """)
        return
    
    # Subida de imagen
    st.subheader("📤 Subir Imagen")
    uploaded_file = st.file_uploader(
        "Elige una imagen...", 
        type=['jpg', 'jpeg', 'png'],
        help="Formatos soportados: JPG, JPEG, PNG"
    )
    
    if uploaded_file is not None:
        # Mostrar imagen subida
        image = Image.open(uploaded_file)
        st.image(image, caption="Imagen subida")
        
        # Botón para analizar
        if st.button("🔍 Analizar Imagen", type="primary"):
            with st.spinner("Procesando..."):
                # Preprocesar
                img_array = preprocess_image(image)
                
                # Predecir
                predictions = model.predict(img_array, verbose=0)
                predicted_class = np.argmax(predictions[0])
                confidence = float(predictions[0][predicted_class]) * 100
                
                # Mostrar resultado principal
                st.success(f"🎯 **Resultado:** {CLASS_NAMES[predicted_class].upper()}")
                st.metric("Confianza", f"{confidence:.1f}%")
                
                # Mostrar todas las probabilidades
                st.subheader("📊 Probabilidades por Clase")
                
                # Crear dataframe para mostrar
                import pandas as pd
                
                data = []
                for i, class_name in enumerate(CLASS_NAMES):
                    prob = predictions[0][i] * 100
                    data.append({
                        "Clase": class_name,
                        "Probabilidad (%)": f"{prob:.1f}%",
                        "Barra": prob
                    })
                
                df = pd.DataFrame(data)
                
                # Mostrar como tabla con barras
                for _, row in df.iterrows():
                    col1, col2, col3 = st.columns([2, 5, 2])
                    with col1:
                        st.write(f"**{row['Clase']}**")
                    with col2:
                        st.progress(row['Barra']/100)
                    with col3:
                        st.write(row['Probabilidad (%)'])
    
    # Separador
    st.markdown("---")
    
    # Ejemplos
    st.subheader("📸 Ejemplos para probar")
    
    # Crear columnas para ejemplos
    col1, col2, col3, col4, col5 = st.columns(5)
    
    example_images = [
        ("Botella de vidrio", "https://images.unsplash.com/photo-1604176354204-9268737828e4?w=400&h=300&fit=crop", col1),
        ("Latas de metal", "https://images.unsplash.com/photo-1587131780296-88b5cfd4913e?w=400&h=300&fit=crop", col2),
        ("Caja de cartón", "https://images.unsplash.com/photo-1598300042247-d088f8ab3a91?w-400&h=300&fit=crop", col3),
        ("Periódico", "https://images.unsplash.com/photo-1588681664899-f142ff2dc9b1?w=400&h=300&fit=crop", col4),
        ("Botella plástica", "https://images.unsplash.com/photo-1542838132-92c53300491e?w=400&h=300&fit=crop", col5)
    ]
    
    for name, url, col in example_images:
        with col:
            # Usar sin use_container_width para compatibilidad
            st.image(url, caption=name)

if __name__ == "__main__":
    main()