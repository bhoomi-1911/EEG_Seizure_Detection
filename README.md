# Epileptic Seizure Detection Using Hybrid CNN-BiLSTM-Transformer

## Overview

An end-to-end EEG-based epileptic seizure detection system that integrates deep learning, signal processing, domain adaptation, explainable artificial intelligence (XAI), and hardware-based EEG testing.

The project implements a hybrid CNN-BiLSTM-Transformer architecture to capture local signal characteristics, temporal dependencies, and long-range relationships in EEG signals for binary classification of seizure and non-seizure activity.

The system is evaluated across three heterogeneous EEG datasets and incorporates cross-dataset transfer learning, comparative model evaluation, independent EEG hardware testing, and an interactive EEG visualization and prediction application.

## Key Features

- End-to-end EEG signal processing and classification pipeline.
- Hybrid CNN-BiLSTM-Transformer architecture.
- Comparative evaluation of five machine learning and deep learning architectures.
- Evaluation across Bonn, CHB-MIT, and Siena EEG datasets.
- Cross-dataset generalization using domain adaptation.
- Batch Normalization recalibration for cross-dataset transfer.
- Explainable AI for interpreting model predictions.
- Channel importance and channel ablation analysis.
- EEG frequency band analysis.
- Explainability deletion tests.
- Hardware-based testing using the Mitsar EEG system.
- Interactive EEG visualization and seizure prediction application.
- Dataset-specific pretrained model checkpoints.

## Datasets

| Dataset | Description |
|---|---|
| Bonn EEG | Single-channel EEG recordings representing different neurological conditions, including epileptic seizure activity. |
| CHB-MIT Scalp EEG | Multichannel scalp EEG recordings containing seizure and non-seizure activity from pediatric patients. |
| Siena Scalp EEG | Multichannel clinical EEG recordings from patients with epilepsy. |

The datasets represent different recording environments, channel configurations, sampling characteristics, and patient populations, enabling evaluation across heterogeneous EEG conditions.

## System Workflow

```mermaid
flowchart TD
    A[EEG Datasets / Hardware Recordings] --> B[EEG Preprocessing]
    B --> C[Signal Segmentation]
    C --> D[Model Training and Inference]
    D --> E[CNN Feature Extraction]
    E --> F[BiLSTM Temporal Learning]
    F --> G[Transformer Attention]
    G --> H[Binary Classification]
    H --> I[Seizure / Non-Seizure Prediction]
    H --> J[Performance Evaluation]
    H --> K[Explainable AI]
    H --> L[EEG Visualization Application]
```

## Hybrid Model Architecture

The proposed architecture combines three complementary deep learning components.

### Convolutional Neural Network (CNN)

- Extracts local features from EEG signals.
- Identifies waveform patterns and signal variations associated with seizure activity.
- Generates feature representations for subsequent temporal processing.

### Bidirectional Long Short-Term Memory (BiLSTM)

- Captures sequential dependencies within EEG signals.
- Processes temporal information in both forward and backward directions.
- Learns relationships between successive signal features.

### Transformer

- Utilizes attention mechanisms to identify relevant signal features.
- Captures long-range dependencies within EEG sequences.
- Enhances contextual representation for classification.

### Classification Layer

Processes the learned feature representations to classify EEG windows into:

- Seizure
- Non-seizure

## Comparative Model Evaluation

The project investigates the following architectures:

| Model | Purpose |
|---|---|
| Random Forest | Traditional machine learning baseline using extracted EEG features. |
| CNN | Local EEG feature extraction and classification. |
| BiLSTM | Temporal sequence modeling. |
| Transformer | Attention-based EEG classification. |
| CNN-BiLSTM-Transformer | Integrated spatial, temporal, and attention-based feature learning. |

The comparative analysis examines the performance of individual architectures and the hybrid model across different EEG datasets.

## EEG Preprocessing

Dataset-specific preprocessing pipelines prepare heterogeneous EEG recordings for model training and inference.

The preprocessing workflow includes:

- EEG signal loading.
- Signal filtering.
- Sampling rate standardization.
- Signal normalization.
- EEG segmentation into four-second windows.
- Seizure and non-seizure labeling.
- Dataset preparation for model training and evaluation.

Separate preprocessing scripts are provided for Bonn, CHB-MIT, and Siena datasets.

## Cross-Dataset Evaluation and Domain Adaptation

The project investigates model generalization beyond the dataset used for training.

Cross-dataset experiments include:

- CHB-MIT to Siena transfer.
- Siena to CHB-MIT transfer.
- Unsupervised domain adaptation using Batch Normalization recalibration.
- Evaluation of model performance under different EEG recording conditions.

Batch Normalization recalibration adapts normalization statistics using unlabeled target-domain EEG samples, addressing differences in data distributions between recording environments.

## Explainable Artificial Intelligence (XAI)

Explainability is integrated into the seizure detection pipeline to investigate the EEG features influencing model predictions.

Implemented analyses include:

- **Window-level explanations:** Visualization of relevant EEG regions contributing to individual predictions.
- **Channel importance analysis:** Identification of EEG channels influencing classification.
- **Channel ablation:** Investigation of prediction changes when individual channel information is removed.
- **Frequency band analysis:** Examination of the contribution of different EEG frequency components.
- **Deletion tests:** Evaluation of prediction changes after removing influential signal information.

Explainability visualizations and experimental results are included for seizure and non-seizure samples across the Bonn, CHB-MIT, and Siena datasets.

### Sample Explainability Results

| CHB-MIT | Siena |
|---|---|
| ![CHB-MIT Explanation](Explainability/results_demo/chb-mit_seizure_004.png) | ![Siena Explanation](Explainability/results_demo/siena_seizure_004.png) |

Additional visualizations, channel ablation results, frequency band summaries, and deletion test results are available in the XAI output directories.

## Hardware-Based EEG Testing

The trained seizure detection pipeline is tested using independently acquired EEG recordings from a Mitsar EEG system.

The hardware testing module integrates:

- EEG signal acquisition.
- Processing of independently recorded EEG signals.
- EEG window generation.
- Pretrained model loading.
- EEG signal classification.
- Signal and prediction visualization.
- Prediction logging.
- Explainability analysis.

The hardware experiment demonstrates the feasibility of applying the trained EEG processing and inference pipeline to independently acquired recordings.

## EEG Visualization and Prediction Application

The project includes an interactive EEG application that integrates the preprocessing and trained model inference pipeline.

The application provides functionality for:

- EEG signal visualization.
- Processing EEG recordings.
- Loading dataset-specific trained models.
- Window-based seizure and non-seizure classification.
- Displaying model predictions.
- Recording prediction outputs.

Pretrained hybrid model checkpoints are provided for all three datasets.

## Performance Evaluation

Model performance is assessed using multiple classification metrics:

- Accuracy
- Precision
- Recall (Sensitivity)
- Specificity
- F1-score
- Area Under the Receiver Operating Characteristic Curve (AUROC)
- Area Under the Precision-Recall Curve (AUPRC)
- Confusion matrix

The evaluation considers both within-dataset classification and cross-dataset generalization.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Machine Learning | Scikit-learn |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Signal Processing | EEG signal processing and feature extraction |
| Visualization | Matplotlib |
| Model Architectures | CNN, BiLSTM, Transformer, Random Forest |
| Domain Adaptation | Batch Normalization recalibration |
| Explainability | Channel ablation, frequency band analysis, deletion tests |
| Development Environment | Jupyter Notebook |
| EEG Hardware | Mitsar EEG System |

## Repository Structure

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
│   ├── EEG feature extraction scripts
│   ├── Random Forest implementations
│   ├── Trained model files
│   └── Evaluation visualizations
│
├── Explainability/
│   └── results_demo/
│
├── EEG_Signal_Studio_Mitsar/
│   └── openbci_seizure_demo/
│       ├── checkpoints/
│       ├── xai_out/
│       ├── xai_out_full/
│       ├── acquisition.py
│       ├── eeg_app.py
│       ├── inference.py
│       ├── model_definition.py
│       ├── preprocessing.py
│       ├── export_test_windows.py
│       ├── make_test_samples.py
│       ├── verify_checkpoints.py
│       ├── xai_hybrid.py
│       ├── requirements.txt
│       └── README.md
│
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/EEG-Seizure-Detection.git
cd EEG-Seizure-Detection
```

### 2. Navigate to the EEG application directory

```bash
cd EEG_Signal_Studio_Mitsar/openbci_seizure_demo
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the EEG application

```bash
python eeg_app.py
```

Compatible EEG recordings and appropriate local configuration may be required.

### 5. Model Training and Evaluation

The notebooks and Python scripts in the `DL models`, `Preprocessing`, `Exploratory Data Analysis`, and `RF baselines` directories provide the implementation for data preparation, model training, comparative evaluation, and cross-dataset experiments.

## Dataset Availability and Privacy

Raw EEG datasets, personal EEG recordings, extracted test windows, and personal prediction logs are excluded from this repository.

The original datasets can be obtained from their respective sources:

- [Bonn EEG Dataset](https://www.ukbonn.de/epileptologie/)
- [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/)
- [Siena Scalp EEG Database](https://physionet.org/content/siena-scalp-eeg/1.0.0/)

Dataset usage and redistribution are subject to their respective terms and conditions.

## Project Contributions

- Integration of convolutional, recurrent, and attention-based deep learning architectures for EEG classification.
- Comparative analysis of traditional machine learning and deep learning approaches.
- Evaluation across three heterogeneous EEG datasets.
- Cross-dataset transfer through unsupervised domain adaptation.
- Integration of explainable AI techniques into the seizure detection pipeline.
- Hardware-based testing using independently acquired EEG recordings.
- Development of an integrated EEG visualization and prediction application.

## Disclaimer

This project was developed for academic and research purposes. It is not a clinically approved medical device and is not intended to replace professional medical diagnosis, monitoring, or treatment.
