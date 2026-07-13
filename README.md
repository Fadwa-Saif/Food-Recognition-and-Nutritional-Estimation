# Food Recognition & Nutritional Estimation

Machine learning  project comparing transfer learning architectures for food image classification, paired with an interactive nutritional estimation demo.

**Live Demo:** [Hugging Face Space](https://huggingface.co/spaces/Fadwa-Saif/Food-Recognition-and-Nutritional-Estimation)

> Notebooks, comments, and technical documentation are in **French**. This README is in English for accessibility.

---

## Overview

This project builds an image classification pipeline that recognizes food items from photos and estimates their nutritional content. It uses a 30-class subset of the [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) dataset and compares three transfer learning architectures to select the best-performing model for deployment.

**Pipeline:**
1. Data preparation from Food-101 (30 selected classes)
2. Exploratory data analysis
3. Baseline CNN for reference performance
4. Transfer learning with three pretrained architectures
5. Model comparison and selection
6. Nutritional data integration (Open Food Facts API)
7. Deployment as an interactive Gradio demo on Hugging Face Spaces

---

## Results

Three architectures were trained and evaluated under identical conditions (same data splits, no data augmentation, same training budget) for a fair, controlled comparison.

| Model          | Accuracy | F1-score |
|----------------|----------|----------|
| MobileNetV2    | —        | —        |
| ResNet50       | —        | —        |
| **EfficientNetB0** ✅ | **78.61%** | **78.55%** |

**EfficientNetB0** was selected as the final model and deployed in the demo. Full metrics, confusion matrices, and training curves are available in [`notebooks/04_Comparaison.ipynb`](notebooks/04_Comparaison.ipynb).

> *Fill in the MobileNetV2 / ResNet50 rows with your exact figures from the comparison notebook before publishing.*

---

## Repository Structure

```
food-recognition-nutrition-estimation/
├── README.md
├── requirements.txt          # dependencies for running the notebooks
├── notebooks/
│   ├── 00_Setup.ipynb
│   ├── 01_EDA.ipynb
│   ├── 02_Baseline_CNN.ipynb
│   ├── 03_MobileNetV2.ipynb
│   ├── 03_ResNet50.ipynb
│   ├── 03_EfficientNetB0.ipynb
│   ├── 04_Comparaison.ipynb
│   └── 05_Nutrition_Demo.ipynb
├── demo/                     # mirrors the deployed Hugging Face Space
│   ├── app.py
│   ├── best_model.keras
│   ├── best_model_info.json
│   ├── nutrition_table.json
│   └── requirements.txt

```

---

## Dataset

- **Source:** Food-101 (ETH Zürich), downloaded directly from the official archive
- **Classes:** 30 selected out of 101, chosen thematically (order matters — see [Notes](#notes--lessons-learned))
- **Size:** ~5,000 images total (166 images/class) — scaled down from an initial 1,000/class plan for Colab feasibility
- **Splits:** Train 3,160 · Validation 558 · Test 1,262

The raw dataset (`food-101.tar.gz`) is **not included in this repository** due to size. To reproduce:
1. Download from the [official ETH Zürich source](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)
2. Run `notebooks/00_Setup.ipynb` to extract and prepare the 30-class subset

---

## Methodology Notes

- **InceptionV3 was excluded** from the comparison since it requires 299×299 input, while MobileNetV2, ResNet50, and EfficientNetB0 all use a uniform 224×224 input — simplifying the pipeline.
- **Nutritional data** for 26 of the 30 classes was sourced from the [Open Food Facts API](https://world.openfoodfacts.org/). The remaining 4 classes (`fried_rice`, `steak`, `omelette`, `chicken_curry`) use manually curated reference values, documented explicitly as fallbacks in `nutrition_table.json`.

---

## Try the Demo

The deployed Gradio app lets you upload a food photo and get:
- Predicted class with confidence score
- Estimated nutritional breakdown (calories, macros)

👉 **[Open the live demo](https://huggingface.co/spaces/Fadwa-Saif/Food-Recognition-and-Nutritional-Estimation)**

To run it locally:
```bash
cd demo
pip install -r requirements.txt
python app.py
```

---

## Limitations & Future Work

- **Domain shift:** the model is trained on Food-101's standardized images and can misclassify real-world photos with different lighting, angles, or plating (e.g. a home-cooked omelette predicted as apple pie). This is a genuine generalization limitation, compounded by the absence of data augmentation.
- **Dataset scale:** 166 images/class is modest; a larger, more diverse training set (and augmentation) would likely improve real-world robustness.
- **Manual nutrition fallbacks:** 4 of 30 classes rely on manually entered nutritional values rather than API data, introducing a small consistency risk.
- **Possible improvements:** add data augmentation as a follow-up experiment (separate from the fair-comparison baseline), fine-tune on a broader real-world image sample, or ensemble the three trained models.

---
*This project was completed as an academic capstone and represents an early step in my machine learning journey. It may contain mistakes, suboptimal practices, or design choices that a more experienced practitioner would approach differently .*
