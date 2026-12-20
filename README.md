# MadRacer

**Topology-oriented road graph extraction from satellite imagery**

Pipeline for automatic extraction of road networks from high-resolution satellite images.  
Based on **D-LinkNet34** + combined loss (clDice + Tversky + Focal) + CatBoost post-processing for gap closing and noise removal.

---

## Features

- Multi-scale patch inference with road-mimicking border padding
- Topology-aware loss function (clDice + Tversky + Focal)
- CatBoost models for:
  - Removing small noisy components
  - Detecting and closing road gaps
- Full pipeline: satellite image → segmentation mask → skeleton → road graph
- Export to mask, skeleton and graph visualization

---

## Pipeline

1. Input GeoTIFF is tiled into overlapping / non-overlapping patches
2. Each patch is preprocessed (resize + road-mimicking border + normalization)
3. D-LinkNet34 predicts road probability map
4. Patches are stitched into a full-resolution mask
5. Morphological post-processing
6. Skeletonization + graph construction (`sknw`)
7. CatBoost removes noise components
8. CatBoost detects and closes gaps
9. Final outputs: `mask.png`, `skeleton.png`, `graph.png`

---

## Installation

git clone https://github.com/BrudkovNK/MadRacer.git
cd MadRacer

# Recommended: create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/macOS
# or
venv\Scripts\activate      # Windows

pip install -r requirements.txt

## Зависимости
`numpy`, `opencv-python`, `onnxruntime` (или `onnxruntime-gpu`), `rasterio`, `scikit-image`, `sknw`

## Запуск
python main.py
В папке validation должны быть tif файлы.

python main.py

