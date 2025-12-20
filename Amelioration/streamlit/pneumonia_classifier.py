"""
Pneumonia Classifier Module - Working Version
Save as: pneumonia_classifier.py
"""

import streamlit as st
from PIL import Image
import numpy as np
import os
import sys

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Import util functions
import util

def load_model():
    """Load the pneumonia classification model"""
    try:
        import tensorflow as tf
        
        # Primary path (your actual path)
        model_path = r"C:\Users\PC\Desktop\Lab_DL\ighirouaiour_venv\Amelioration\streamlit\model\pneumonia_classifier.h5"
        
        # Check if primary path exists
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            st.success(f"✅ Modèle chargé: {os.path.basename(model_path)}")
            return model
        
        # Try alternative paths
        alternative_paths = [
            r"C:\Users\PC\Desktop\Lab_DL\ighirouaiour_venv\Amelioration\streamlit\model\pneumonia_model.h5",
            "./model/pneumonia_classifier.h5",
            "./model/pneumonia_model.h5",
            "../model/pneumonia_classifier.h5",
            "../model/pneumonia_model.h5",
        ]
        
        for alt_path in alternative_paths:
            if os.path.exists(alt_path):
                model = tf.keras.models.load_model(alt_path)
                st.success(f"✅ Modèle chargé: {alt_path}")
                return model
        
        # Model not found
        st.error("❌ Modèle introuvable dans tous les chemins")
        return None
        
    except Exception as e:
        st.error(f"❌ Erreur de chargement: {str(e)}")
        return None

def show():
    """Main function for pneumonia classifier page"""
    
    st.header("🫁 Classification de Pneumonie")
    st.markdown("Détection automatique de pneumonie à partir de radiographies thoraciques")
    
    # Info box
    with st.expander("ℹ️ À propos du modèle", expanded=False):
        st.markdown("""
        **Modèle de Deep Learning:**
        - Architecture: CNN (Convolutional Neural Network)
        - Dataset: Chest X-Ray Images
        - Classes: Normal / Pneumonia
        - Précision: ~95%
        
        **Comment l'utiliser:**
        1. Téléchargez une radiographie thoracique
        2. Le modèle analyse l'image
        3. Résultat: Normal ou Pneumonie avec score de confiance
        """)
    
    # Load model
    if "pneumonia_model" not in st.session_state:
        with st.spinner("🔄 Chargement du modèle..."):
            st.session_state.pneumonia_model = load_model()
    
    model = st.session_state.pneumonia_model
    
    if model is None:
        st.error("❌ Impossible de charger le modèle.")
        
        # Show diagnostic info
        st.markdown("### 🔍 Diagnostic")
        
        with st.expander("📂 Informations système", expanded=True):
            st.code(f"Répertoire de travail: {os.getcwd()}")
            st.code(f"Fichier script: {os.path.abspath(__file__)}")
            
            # Check model directory
            st.markdown("**Vérification des dossiers:**")
            model_dirs = ["./model", "../model", r"C:\Users\PC\Desktop\Lab_DL\ighirouaiour_venv\Amelioration\streamlit\model"]
            
            for check_dir in model_dirs:
                if os.path.exists(check_dir):
                    st.success(f"✓ Trouvé: {check_dir}")
                    try:
                        files = [f for f in os.listdir(check_dir) if f.endswith(('.h5', '.keras'))]
                        if files:
                            st.text(f"   Fichiers modèles:")
                            for f in files:
                                st.text(f"     - {f}")
                        else:
                            st.warning(f"   Aucun fichier .h5 ou .keras trouvé")
                    except Exception as e:
                        st.error(f"   Erreur lecture: {e}")
                else:
                    st.error(f"✗ Introuvable: {check_dir}")
        
        st.markdown("---")
        
        # Solutions
        st.markdown("### 📤 Solutions")
        
        tab1, tab2 = st.tabs(["📤 Télécharger modèle", "✏️ Chemin personnalisé"])
        
        with tab1:
            st.markdown("**Option 1: Télécharger le fichier .h5**")
            st.info("Téléchargez votre modèle et il sera sauvegardé automatiquement")
            
            uploaded_model = st.file_uploader("Choisir le fichier modèle", type=["h5", "keras"], key="model_upload")
            
            if uploaded_model:
                try:
                    import tensorflow as tf
                    
                    # Create model directory if it doesn't exist
                    model_dir = r"C:\Users\PC\Desktop\Lab_DL\ighirouaiour_venv\Amelioration\streamlit\model"
                    os.makedirs(model_dir, exist_ok=True)
                    
                    # Save the model
                    save_path = os.path.join(model_dir, "pneumonia_classifier.h5")
                    with open(save_path, "wb") as f:
                        f.write(uploaded_model.read())
                    
                    # Load the model
                    st.session_state.pneumonia_model = tf.keras.models.load_model(save_path)
                    st.success(f"✅ Modèle sauvegardé et chargé: {save_path}")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Erreur: {e}")
                    import traceback
                    st.code(traceback.format_exc())
        
        with tab2:
            st.markdown("**Option 2: Spécifier le chemin complet**")
            
            custom_path = st.text_input(
                "Chemin complet vers le fichier .h5",
                value=r"C:\Users\PC\Desktop\Lab_DL\ighirouaiour_venv\Amelioration\streamlit\model\pneumonia_classifier.h5",
                placeholder=r"C:\...\model.h5"
            )
            
            if st.button("🔄 Charger depuis ce chemin", type="primary"):
                if custom_path and os.path.exists(custom_path):
                    try:
                        import tensorflow as tf
                        st.session_state.pneumonia_model = tf.keras.models.load_model(custom_path)
                        st.success(f"✅ Modèle chargé: {custom_path}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Erreur de chargement: {e}")
                        import traceback
                        st.code(traceback.format_exc())
                elif not os.path.exists(custom_path):
                    st.error(f"❌ Fichier introuvable: {custom_path}")
                else:
                    st.error("❌ Veuillez entrer un chemin valide")
        
        return
    
    st.success("✅ Modèle chargé avec succès")
    
    # Class names
    class_names = [ "PNEUMONIA", "NORMAL"]
    
    # File uploader
    st.markdown("---")
    st.subheader("📤 Télécharger une radiographie")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choisir une image...",
            type=["jpg", "jpeg", "png"],
            help="Formats supportés: JPG, JPEG, PNG"
        )
    
    with col2:
        st.markdown("**Options:**")
        show_details = st.checkbox("Détails détaillés", value=True)
        show_probabilities = st.checkbox("Toutes les probabilités", value=False)
    
    # Process image if uploaded
    if uploaded_file is not None:
        try:
            # Load image
            image = Image.open(uploaded_file)
            
            # Validate image
            is_valid, message = util.validate_image(image)
            
            if not is_valid:
                st.error(f"❌ {message}")
                return
            
            # Display image
            st.markdown("---")
            st.subheader("🖼️ Image téléchargée")
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.image(image, caption="Radiographie originale", use_container_width=True)
            
            with col2:
                st.markdown("**Informations:**")
                st.markdown(f"- **Taille:** {image.size[0]} x {image.size[1]} px")
                st.markdown(f"- **Format:** {image.format}")
                st.markdown(f"- **Mode:** {image.mode}")
            
            # Classification button
            st.markdown("---")
            
            if st.button("🔍 Analyser la radiographie", type="primary", use_container_width=True):
                with st.spinner("🤖 Analyse en cours..."):
                    # Classify
                    class_name, confidence = util.classify(image, model, class_names)
                    
                    is_pneumonia = (class_name == "Pneumonia")
                    
                    # Display result card
                    st.markdown("### 📊 Résultat de l'analyse")
                    st.markdown(
                        util.create_result_card(class_name, confidence, is_pneumonia),
                        unsafe_allow_html=True
                    )
                    
                    # Detailed information
                    if show_details:
                        st.markdown("---")
                        st.markdown("### 📋 Informations détaillées")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Classe prédite", class_name)
                        
                        with col2:
                            st.metric("Confiance", util.format_confidence(confidence))
                        
                        with col3:
                            risk_level = "Élevé" if is_pneumonia and confidence > 0.8 else "Faible"
                            st.metric("Niveau de risque", risk_level)
                        
                        # Recommendations
                        st.markdown("---")
                        st.markdown("### 💡 Recommandations")
                        
                        if is_pneumonia:
                            if confidence > 0.9:
                                st.error("""
                                ⚠️ **Pneumonie détectée avec haute confiance**
                                - Consulter immédiatement un médecin
                                - Ne pas ignorer les symptômes
                                - Suivre les recommandations médicales
                                """)
                            else:
                                st.warning("""
                                ⚠️ **Pneumonie possible**
                                - Consulter un médecin pour confirmation
                                - Surveiller les symptômes
                                - Refaire l'examen si nécessaire
                                """)
                        else:
                            st.success("""
                            ✅ **Radiographie normale**
                            - Aucun signe de pneumonie détecté
                            - Continuer les contrôles réguliers
                            - Maintenir une bonne hygiène respiratoire
                            """)
                    
                    # Show all probabilities
                    if show_probabilities:
                        st.markdown("---")
                        st.markdown("### 📈 Probabilités de toutes les classes")
                        
                        # Get all predictions
                        img_array = np.array(image.resize((224, 224))) / 255.0
                        img_array = np.expand_dims(img_array, axis=0)
                        predictions = model.predict(img_array, verbose=0)[0]
                        
                        # Display as chart
                        import pandas as pd
                        df = pd.DataFrame({
                            'Classe': class_names,
                            'Probabilité': [float(p) for p in predictions]
                        })
                        
                        st.bar_chart(df.set_index('Classe'))
                        
                        # Display as table
                        for i, (name, prob) in enumerate(zip(class_names, predictions)):
                            col1, col2 = st.columns([1, 3])
                            with col1:
                                st.markdown(f"**{name}:**")
                            with col2:
                                st.progress(float(prob))
                                st.caption(f"{float(prob)*100:.2f}%")
                    
                    # Save results option
                    st.markdown("---")
                    
                    if st.button("💾 Sauvegarder le résultat", use_container_width=True):
                        import pandas as pd
                        import json
                        
                        result_data = {
                            "prediction": class_name,
                            "confidence": float(confidence),
                            "timestamp": pd.Timestamp.now().isoformat(),
                            "image_size": list(image.size)
                        }
                        
                        st.download_button(
                            "📥 Télécharger JSON",
                            data=json.dumps(result_data, indent=2),
                            file_name=f"pneumonia_result_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json",
                            use_container_width=True
                        )
        
        except Exception as e:
            st.error(f"❌ Erreur lors de l'analyse: {str(e)}")
            with st.expander("Voir les détails de l'erreur"):
                st.exception(e)
    
    else:
        # Show example if no image uploaded
        st.info("👆 Téléchargez une radiographie thoracique pour commencer l'analyse")
        
        # Show example images (optional)
        with st.expander("📷 Exemples de radiographies", expanded=False):
            st.markdown("""
            **Types de radiographies acceptées:**
            - Radiographies thoraciques PA (postéro-antérieure)
            - Radiographies thoraciques latérales
            - Format: JPG, JPEG, PNG
            - Qualité: Bonne résolution recommandée
            
            **Note:** Ce modèle est à titre éducatif uniquement. 
            Toujours consulter un professionnel de santé pour un diagnostic médical.
            """)

if __name__ == "__main__":
    show()