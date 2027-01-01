# Cassava Leaf Disease Classification

Deep learning image classification of cassava leaves into five classes, with a Streamlit dashboard for real-time inference.

**Dashboard:** https://cassava-leaf-classification-fhnuzvrfsunxyzywmanbd8.streamlit.app/

## Models
1. Custom CNN (baseline, trained from scratch)
2. MobileNetV2 (transfer learning)
3. EfficientNetB0 (transfer learning, selected model)

## Test set results (3,210 images)

| Model | Accuracy | Macro-F1 | Inference (Colab T4 GPU) | Size |
|---|---|---|---|---|
| Custom CNN | 59.4% | 0.411 | 2.0 ms | 1.6 MB |
| MobileNetV2 | 74.3% | 0.628 | 6.1 ms | 9.7 MB |
| **EfficientNetB0** | **78.5%** | **0.680** | 9.0 ms | 17.1 MB |

## Tuning experiments (validation set)

| Experiment | Accuracy | Macro-F1 |
|---|---|---|
| Custom CNN, learning rate 1e-3 (kept) | 58.7% | 0.418 |
| Custom CNN, learning rate 3e-4 | 64.0% | 0.408 |
| MobileNetV2, 30 layers fine-tuned, balanced weights | 63.2% | 0.494 |
| MobileNetV2, 100 layers fine-tuned, square-root weights (kept) | 74.2% | 0.627 |

Note: the Custom CNN uses balanced class weights, while the transfer learning models use square-root class weights.

## Project structure
```
app.py                  Streamlit dashboard
requirements.txt        dashboard dependencies
requirements-train.txt  training dependencies
data/README.md          dataset source and download
models/                 trained models
src/                    data preparation, training and evaluation
```

## How to run
```bash
pip install -r requirements-train.txt
python src/prepare_data.py --data cassava
python src/train.py --model custom_cnn --data cassava
python src/train.py --model mobilenetv2 --data cassava
python src/train.py --model efficientnetb0 --data cassava
python src/evaluate.py --data cassava --models outputs/custom_cnn.keras outputs/mobilenetv2_v2.keras outputs/efficientnetb0.keras
```

Dashboard:
```bash
pip install -r requirements.txt
streamlit run app.py
```

The models were trained in Google Colab; these scripts are the notebook code reorganised. Results may differ slightly between runs on a GPU.

## Limitations
- The dataset is imbalanced (about 61% CMD).
- The Healthy class is often over-predicted.
- Images that are not cassava leaves are still assigned to one of the five classes.
