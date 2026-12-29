# Epileptic Seizure Detection Using Hybrid Deep Learning

## Overview

This project presents an EEG-based epileptic seizure detection system using a hybrid CNN-BiLSTM-Transformer architecture. The system combines spatial feature extraction, temporal sequence learning, and attention mechanisms to distinguish between seizure and non-seizure EEG signals.

The project explores multiple EEG datasets, traditional machine learning baselines, deep learning architectures, explainable AI techniques, and hardware-based validation.

## Key Features

- EEG signal preprocessing and segmentation.
- Exploratory data analysis across multiple EEG datasets.
- Hybrid CNN-BiLSTM-Transformer architecture.
- CNN and Transformer-based model implementations.
- Random Forest baseline classification.
- Cross-dataset evaluation.
- Explainable AI for model interpretation.
- EEG acquisition and hardware-based validation.
- EEG visualization and seizure prediction application.

## Datasets

| Dataset | Description |
|---|---|
| Bonn EEG | EEG recordings representing different neurological conditions. |
| CHB-MIT | Scalp EEG recordings containing epileptic seizure events. |
| Siena Scalp EEG | Clinical EEG recordings from patients with epilepsy. |

Raw EEG datasets and personal EEG recordings are not included in this repository. Public datasets can be obtained from their respective official sources, subject to their usage terms.

## System Architecture

```text
EEG Signal Acquisition
          |
          v
Signal Preprocessing
          |
          v
EEG Segmentation
          |
          v
CNN Feature Extraction
          |
          v
BiLSTM Temporal Learning
          |
          v
Transformer Attention
          |
          v
Classification
          |
          v
Seizure / Non-Seizure Prediction
```

### Model Components

- **CNN:** Extracts local patterns and features from EEG signals.
- **BiLSTM:** Captures temporal dependencies in both forward and backward directions.
- **Transformer:** Uses attention mechanisms to capture relevant relationships within EEG sequences.
- **Classification Layer:** Produces seizure or non-seizure predictions.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Development | Jupyter Notebook |
| Hardware Validation | Mitsar EEG recordings |
| Explainability | Explainable AI and channel ablation analysis |

## Project Structure

```text
EEG-Seizure-Detection/
│
├── DL models/
│   ├── Hybrid.ipynb
│   ├── cnn-model.ipynb
│   ├── cnn_model.py
│   ├── cross-dataset.ipynb
│   └── transformers.py
│
├── Exploratory Data Analysis/
│   ├── eda-bonn.ipynb
│   ├── eda-chb-mit.ipynb
│   └── eda-sienna.ipynb
│
├── Preprocessing/
│   ├── bonn_preprocessing.py
│   ├── bonn_split.py
│   ├── chbmit_pre_processing.py
│   ├── siena_preprocessing.py
│   └── validate_bonn.py
│
├── RF baselines/
│
├── Explainability/
│   └── results_demo/
│
├── EEG_Signal_Studio_Mitsar/
│   └── openbci_seizure_demo/
│       ├── checkpoints/
│       ├── acquisition.py
│       ├── eeg_app.py
│       ├── inference.py
│       ├── model_definition.py
│       ├── preprocessing.py
│       ├── xai_hybrid.py
│       ├── xai_out/
│       ├── xai_out_full/
│       └── requirements.txt
│
├── .gitignore
└── README.md
```

## Explainable AI

Explainability techniques are incorporated to improve the interpretability of seizure predictions.

The project includes:

- EEG signal explanation visualizations.
- Channel importance and ablation analysis.
- Frequency band analysis.
- Deletion tests.
- Window-level explainability results.

Generated visualizations and experimental results are available in the explainability output directories.

## Hardware Validation

The project includes a hardware validation module for processing independently acquired EEG recordings.

The module supports EEG acquisition, preprocessing, trained model inference, signal visualization, and seizure classification.

Pretrained hybrid model checkpoints for the Bonn, CHB-MIT, and Siena datasets are included.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/EEG-Seizure-Detection.git
cd EEG-Seizure-Detection
```

### 2. Navigate to the application directory

```bash
cd EEG_Signal_Studio_Mitsar/openbci_seizure_demo
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the EEG application

```bash
python eeg_app.py
```

Additional configuration, compatible EEG recordings, or locally generated test samples may be required.

## Evaluation

The models are evaluated using classification metrics such as:

- Accuracy
- Precision
- Recall (Sensitivity)
- Specificity
- F1-score
- Confusion matrix
- ROC curve

Random Forest baselines and deep learning implementations are included for comparative analysis.

## Future Enhancements

- Improved cross-dataset generalization.
- Real-time EEG monitoring and seizure alerts.
- Optimization for portable and wearable EEG devices.
- Further clinical validation.
- Improved model interpretability and computational efficiency.

## Disclaimer

This project was developed for academic and research purposes. It is not a clinically approved medical device and should not be used as a substitute for professional medical diagnosis or treatment.
