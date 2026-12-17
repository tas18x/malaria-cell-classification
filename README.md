# Malaria Cell Classification: MSD-CBAM-Net

**AIC380: Artificial Neural Networks & Deep Learning · COMSATS University Islamabad, Attock Campus**

Classifies a single thin-smear blood cell image as **Parasitized** or **Uninfected**, with Grad-CAM explanations.
Educational project only, not a medical diagnosis tool.

| Release | Content |
|---|---|
| `v1.0-lab3` | 4 pretrained baselines: ResNet50, MobileNetV2, DenseNet121, EfficientNetB0 |
| `v2.0-lab4` | Proposed **MSD-CBAM-Net**, ablation study, master comparison, standalone inference, web app |

## Proposed model (Lab 4)
EfficientNetB0 backbone (ImageNet, last 30 layers fine-tuned) plus:
1. **Multi-scale dilated residual block**: dilation 1, 2, 3 for parasites of different sizes, with a skip connection.
2. **CBAM attention**: channel attention (which features) and spatial attention (where to look).
3. **Focal loss** (gamma = 2, alpha = 0.6): focuses on hard cells and missed infections.

Head: global average + max pooling → Dense(64) → Dropout(0.4) → sigmoid.

## Project structure
```
app.py                        Streamlit web app
src/
  data_pipeline.py            locked 70/15/15 split (seed 42)
  metrics.py                  shared evaluation (same for all models)
  baselines/                  Lab 3 model factory + trainer
  proposed_model.py           MSD-CBAM-Net + focal loss
  train_proposed.py           trains the proposed model
  ablation_study.py           variants A-D + delta table/plot
  inference.py                ModelPredictor (saved weights only, Grad-CAM)
saved_models/
  baselines/  proposed/  ablations/  preprocessors/  weights_manifest.json
experiments/                  CSV tables and figures from the run
samples/                      6 held-out test cells for the demo
Malaria_Lab4_Easy_Viva.ipynb  full training + evaluation notebook
```

## 1. Install
```
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## 2. Train (GPU, about 2 hours)
Run `Malaria_Lab4_Easy_Viva.ipynb` top to bottom on Colab (T4 GPU) or Kaggle.
It creates `saved_models/` and `experiments/`.

## 3. Inference from the command line (no training code)
```
python src/inference.py samples/parasitized_1.png overlay.png
```
Prints prediction, confidence and latency, and saves a Grad-CAM overlay.

## 4. Web app
```
streamlit run app.py
```
Opens http://localhost:8501. Features: image upload with invalid-file handling, sample images,
proposed/baseline model selector, confidence + low-confidence warning, latency, Grad-CAM,
compare-all-models table, and a results dashboard (comparison, ablation, bootstrap test, failure audit).

## 5. Push to GitHub (model files need Git LFS)
```
git lfs install
git init
git add .gitattributes
git add .
git commit -m "Lab 4: proposed MSD-CBAM-Net, ablation, comparison, inference and web app"
git branch -M main
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
git tag -a v2.0-lab4 -m "Lab Assignment 4"
git push origin v2.0-lab4
```

## Limitations
Image-level (not patient-level) split, single seed, one dataset, no clinical validation, uncalibrated confidence.

Dataset: NIH Malaria cell images (27,558 cells).
