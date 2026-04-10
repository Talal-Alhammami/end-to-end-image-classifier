# Image Classifier – End‑to‑End Deep Learning Pipeline (PyTorch)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Completed-success.svg)
``

This project implements an end‑to‑end image classification pipeline using PyTorch and transfer learning.  
A pretrained **VGG** network (ImageNet) is used as a frozen feature extractor, 
while a custom classifier is trained to recognize **102 flower categories** from the **Oxford 102 Flowers** dataset.

The project is designed as a **production‑style command‑line application** with separate scripts for training and inference.

---

## Project Structure
```text
Image-Classifier-Project/
├── Image Classifier Project.ipynb   # Exploration & experimentation
├── Image Classifier Project.html    # Static report (no execution required)
├── train.py                         # Training CLI
├── predict.py                       # Inference CLI
├── utils.py                         # Shared utilities (load, preprocess, predict)
├── cat_to_name.json                 # Class label → flower name mapping
├── requirements.txt                 # Python dependencies
└── README.md
```
---

##  Requirements

This project depends on the following Python packages:

- `torch` – deep learning framework used for training and inference
- `torchvision` – pretrained models, image datasets, and transforms
- `numpy` – numerical operations and array handling
- `matplotlib` – training and inference visualizations
- `Pillow` – image loading and preprocessing

All dependencies can be installed using:

```bash
pip install -r requirements.txt
```
---

##  How to Run the Project

This project can be executed entirely from the **command line**.

### Step 1: Prepare the Dataset

Download the **Oxford 102 Flowers** dataset and ensure the following directory structure:
```text
flowers/
├── train/
├── valid/
└── test/
```
Each subdirectory must contain one folder per class, where the folder name represents the class label.

> **Note:** The dataset is not included in this repository due to size constraints.


---

### Step 2: Train the Model

Run the training script from the project root directory:

```bash
python train.py flowers \
--arch vgg16 \
--epochs 5 \
--gpu \
--save_dir saved_models
```
This command will:

Load a pretrained VGG network
Freeze convolutional layers (feature extractor)
Train a custom classifier
Save the trained model as a checkpoint

Available Options
```bash
--arch : vgg16 or vgg13
--epochs : number of training epochs
--gpu : enable GPU training if available
--save_dir : directory to save the trained checkpoint
```
### Step 3: Run Inference
Use the trained checkpoint to classify a new image:
```bash
python predict.py flowers/test/87/image_05485.jpg \
saved_models/checkpoint.pth \
--top_k 5
```

Example Output:
1: magnolia (0.934)
2: siam tulip (0.030)
3: spring crocus (0.016)
4: cyclamen (0.010)
5: columbine (0.004)

---

## Model & Design Decisions

Backbone: VGG16 / VGG13 pretrained on ImageNet
Training Strategy: Transfer Learning (frozen convolutional layers)
Classifier: Fully connected layers with ReLU and Dropout
Loss Function: Negative Log Likelihood (NLLLoss)
Optimizer: Adam
Classes: 102 flower categories
Evaluation: Validation loss and accuracy monitoring

## Dataset Notes

Dataset: Oxford 102 Flowers
Real‑world images with varying:

Lighting conditions
Background clutter
Image resolution and scale


Moderate class imbalance across categories
Data augmentation is applied only to the training set
Validation and test sets use deterministic preprocessing

The dataset is intentionally excluded from the repository.
Users must download it separately and provide the dataset path via the CLI.


## Key Features

End‑to‑end ML pipeline (training → inference)
Command‑line interface (CLI) for production‑style usage
Transfer learning with pretrained CNNs
Reproducible and modular project structure
Clear separation between training, inference, and utilities

## License
This project is licensed under the MIT License.
 
## Author
```
Talal Alhammami
Machine Learning Engineer
10.04.2026
```
