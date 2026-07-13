"""
Reconnaissance Alimentaire & Estimation Nutritionnelle
"""
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image
import gradio as gr
# Chargement du modèle et des données (fichiers dans le même dossier)
# ============================================================
MODEL_PATH = "best_model.keras"
NUTRITION_PATH = "nutrition_table.json"
model = tf.keras.models.load_model(MODEL_PATH)
with open(NUTRITION_PATH, "r", encoding="utf-8") as f:
    NUTRITION_TABLE = json.load(f)
# Ordre IDENTIQUE à celui utilisé pendant l'entraînement
SELECTED_CLASSES = [
    'pizza', 'hamburger', 'sushi', 'ramen', 'tacos', 'french_fries',
    'caesar_salad', 'greek_salad', 'spaghetti_bolognese', 'spaghetti_carbonara',
    'lasagna', 'fried_rice', 'pad_thai', 'dumplings', 'spring_rolls',
    'chicken_curry', 'chicken_wings', 'steak', 'grilled_salmon', 'fish_and_chips',
    'hot_dog', 'club_sandwich', 'pancakes', 'waffles', 'omelette',
    'donuts', 'ice_cream', 'cheesecake', 'chocolate_cake', 'apple_pie'
]
IMG_SIZE = (224, 224)
# Prédiction Top-3
# ============================================================
def predict_top3(img_path):
    """Retourne les 3 classes les plus probables avec leur score de confiance."""
    img = keras_image.load_img(img_path, target_size=IMG_SIZE)
    img_array = keras_image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    # Pas de division par 255 : EfficientNetB0 a sa normalisation intégrée
    predictions = model.predict(img_array, verbose=0)[0]
    top3_idx = np.argsort(predictions)[-3:][::-1]
    return [
        {"classe": SELECTED_CLASSES[i], "confiance_pct": float(predictions[i] * 100)}
        for i in top3_idx
    ]
def get_predictions_with_nutrition(img_path):
    """Enrichit le Top-3 avec les données nutritionnelles Open Food Facts."""
    top3 = predict_top3(img_path)
    resultats_enrichis = []
    for pred in top3:
        nutrition = NUTRITION_TABLE.get(pred["classe"])
        resultats_enrichis.append({
            **pred,
            "nutrition": nutrition if nutrition else {
                "calories": None, "proteines_g": None,
                "glucides_g": None, "lipides_g": None
            }
        })
    return resultats_enrichis
# Interface Gradio
def interface_prediction(img):
    temp_path = "/tmp/temp_upload.jpg"
    keras_image.array_to_img(img).save(temp_path)
    resultats = get_predictions_with_nutrition(temp_path)
    sortie = ""
    for i, r in enumerate(resultats, 1):
        n = r["nutrition"]
        sortie += f"### {i}. {r['classe'].replace('_', ' ').title()} — {r['confiance_pct']:.1f}%\n"
        if n["calories"] is not None:
            sortie += (
                f"- Calories : {n['calories']} kcal / 100g\n"
                f"- Protéines : {n['proteines_g']} g\n"
                f"- Glucides : {n['glucides_g']} g\n"
                f"- Lipides : {n['lipides_g']} g\n\n"
            )
        else:
            sortie += "- Données nutritionnelles indisponibles\n\n"
    return sortie
demo = gr.Interface(
    fn=interface_prediction,
    inputs=gr.Image(type="numpy", label="Téléversez une photo de plat"),
    outputs=gr.Markdown(label="Résultats"),
    title="🍽️ Reconnaissance Alimentaire & Estimation Nutritionnelle",
    description=(
        "Modèle EfficientNetB0 entraîné par transfer learning sur Food-101 (30 classes). "
        "Les prédictions sont associées à des données nutritionnelles réelles d'Open Food Facts."
    ),
)
if __name__ == "__main__":
    demo.launch()