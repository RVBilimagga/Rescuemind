# 🌪️ RescueMind — Disaster Scene Intelligence System

RescueMind is a deep learning pipeline for **automated disaster detection and spatial analysis** from aerial or satellite imagery. It classifies scenes into five disaster categories, generates grid-based disaster maps, and produces heatmap visualizations for large-scale situational awareness.

---

## 📂 Project Structure

```
Rescuemind/
├── code/
│   ├── cnn.ipynb               # Primary CNN model training
│   ├── cnn extra train.ipynb   # Extended / fine-tuning training runs
│   ├── confusio.ipynb          # Confusion matrix evaluation
│   ├── generator3.py           # Grid image generator (30×30 disaster scene grids)
│   ├── final.ipynb             # Full inference pipeline + heatmap generation
│   ├── blurred_matrix.csv      # Intermediate blurred prediction matrix data
│   ├── disaster_cnn.pth        # Saved model checkpoint (v1)
│   └── disaster_cnn2.pth       # Saved model checkpoint (v2)
│
└── data/
    ├── dataset/
    │   ├── train_set/          # Training images per class
    │   ├── val_set/            # Validation images per class
    │   └── test_set/           # Test images per class
    │       ├── Cyclone/
    │       ├── Earthquake/
    │       ├── Flood/
    │       ├── Normal/
    │       └── Wildfire/
    └── matrix/
        ├── grid1/              # Generated 30×30 grid images
        ├── grid2/
        ├── grid3/
        ├── grid4/
        └── grid5/
```

---

## 🧠 Model & Classes

The CNN model classifies disaster scenes into **5 categories**:

| Class        | Description                          |
|--------------|--------------------------------------|
| 🌀 Cyclone   | Aerial imagery of cyclone-affected areas |
| 🏚️ Earthquake | Post-earthquake damage scenes        |
| 🌊 Flood     | Flood-inundated regions              |
| 🌿 Normal    | Non-disaster baseline scenes         |
| 🔥 Wildfire  | Active or post-wildfire areas        |

---

## 🔁 Pipeline Overview

```
[Dataset]
    │
    ▼
[cnn.ipynb / cnn extra train.ipynb]   ← Train CNN classifier
    │
    ▼
[disaster_cnn.pth / disaster_cnn2.pth]  ← Saved model weights
    │
    ▼
[confusio.ipynb]   ← Evaluate model with confusion matrix
    │
    ▼
[generator3.py]    ← Sample test images → assemble 30×30 grid (900 scenes)
    │
    ▼
[final.ipynb]      ← Run inference on 900-image grid → generate heatmap
```

---

## 📓 Notebook & Script Reference

### `cnn.ipynb` — Primary Training
Trains the core CNN model on the disaster image dataset. Covers data loading, augmentation, model architecture definition, training loop, and saving the model checkpoint.

### `cnn extra train.ipynb` — Extended Training
Used for fine-tuning or running additional training epochs on top of a previously saved checkpoint. Useful for improving accuracy without retraining from scratch.

### `confusio.ipynb` — Confusion Matrix Evaluation
Loads a saved model and runs it against the test set. Visualizes the confusion matrix to identify which disaster classes are being confused with one another.

### `generator3.py` — Grid Image Generator
Takes individual images from the test set and assembles them into a **30×30 grid of 900 disaster scene images**. These composite grids are saved to the `data/matrix/` directories and serve as the input for spatial analysis in `final.ipynb`.

```
# Example usage
python generator3.py
# Output: grid images saved to data/matrix/grid1/, grid2/, ...
```

### `final.ipynb` — Inference + Heatmap Generation
The core analysis notebook. Loads a composite grid image and:
- Runs the CNN model on all **900 individual patches**
- Records predictions spatially across the grid
- Generates a **heatmap overlay** showing the geographic distribution of disaster types across the scene

### `disaster_cnn.pth` / `disaster_cnn2.pth` — Model Weights
Saved PyTorch model checkpoints. `disaster_cnn2.pth` is the more recent / refined version. Load these to skip training and go directly to evaluation or inference.

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install torch torchvision matplotlib seaborn scikit-learn numpy pillow jupyter
```

### 2. Train the Model
Open and run `cnn.ipynb`. The trained model will be saved as `disaster_cnn.pth`.

### 3. Evaluate
Open `confusio.ipynb` to generate the confusion matrix on the test set.

### 4. Generate Grid Images
```bash
python generator3.py
```
This populates the `data/matrix/` folders with 30×30 composite grids.

### 5. Run Spatial Analysis
Open `final.ipynb`, load a grid image, and run all cells to produce the prediction heatmap.

## Dataset
Download from Kaggle: [https://kaggle.com/datasets/buisnesrv/rescuemind-dataset](https://www.kaggle.com/datasets/buisnesrv/rescue-mind)
Place it at: Rescuemind/

---

## 📊 Output

- **Confusion Matrix** — Per-class accuracy breakdown across all 5 disaster types
- **Prediction Heatmap** — Spatial visualization of disaster distribution across a 30×30 scene grid (900 predictions)
- **blurred_matrix.csv** — Intermediate smoothed prediction scores used for heatmap rendering

---

## 🛠️ Tech Stack

- **PyTorch** — Model training and inference
- **torchvision** — Data loading, transforms, pretrained backbones
- **Matplotlib / Seaborn** — Visualization
- **scikit-learn** — Metrics and confusion matrix
- **NumPy / Pillow** — Image processing

---

## 📌 Notes

- Both `.pth` files are included for comparison. Use `disaster_cnn2.pth` for best results.
- The grid generator (`generator3.py`) randomly samples from the test set, so each run produces a different spatial arrangement.
- `blurred_matrix.csv` is an intermediate artifact generated during `final.ipynb` execution.

---

## 📄 License

This project is for research and educational purposes.
