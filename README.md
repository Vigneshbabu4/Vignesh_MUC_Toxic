# Toxic Comment Classification Using NLP and DistilBERT

An AI-powered Natural Language Processing (NLP) project that identifies and classifies toxic online comments using machine learning and transformer-based deep learning techniques.

## Overview

Online platforms receive millions of user-generated comments every day. Identifying harmful, offensive, and toxic content is important for maintaining safe digital communities.

This project focuses on building a Toxic Comment Classification system that analyzes text and predicts whether a comment contains toxic language. It explores NLP preprocessing, machine learning workflows, model evaluation, and transformer-based classification using DistilBERT.

## Key Features

- Text preprocessing and NLP analysis
- Toxic comment classification
- DistilBERT transformer-based model
- Model training and evaluation
- Prediction probability generation
- Validation and test dataset analysis
- Classification threshold configuration

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| NLP | Natural Language Processing |
| Deep Learning | PyTorch / Transformers |
| Pretrained Model | DistilBERT |
| Data Processing | Pandas, NumPy |
| Model Evaluation | Scikit-learn |
| Model Format | Safetensors |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Project Structure

```text
Vignesh_MUC_Toxic/
│
├── data/
│   ├── train_subset.parquet
│   ├── test_subset.parquet
│   ├── val_subset.parquet
│   ├── best_p1_test_probs.npy
│   ├── best_p1_val_probs.npy
│   ├── best_p1_name.txt
│   └── results_phase1.csv
│
├── saved_distilbert_toxic/
│   ├── config.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── decision_threshold.json
│
├── VIgnesh_Phase1Toxic_Com.ipynb
├── Vignesh_Phase_2Toxic.ipynb
├── index .html
├── .gitignore
└── README.md
```

**Note:** The trained `model.safetensors` file (approximately 255 MB) is excluded from this GitHub repository because of its size. The model weights must be obtained separately to run inference using the trained model.

## Project Workflow

1. **Data Collection:** Load and inspect the toxic comment dataset.
2. **Text Preprocessing:** Prepare raw comments for NLP processing.
3. **Feature Representation:** Convert text into representations suitable for classification.
4. **Model Development:** Develop and evaluate the classification pipeline.
5. **DistilBERT Fine-Tuning:** Use a pretrained transformer model for contextual text classification.
6. **Model Evaluation:** Evaluate predictions using appropriate classification metrics.
7. **Prediction:** Generate toxic comment predictions and probability scores.

## Model

The project uses DistilBERT, a lightweight transformer-based language model derived from BERT.

DistilBERT captures contextual relationships between words and helps identify toxic language based on the meaning of the complete comment rather than individual keywords.

The trained model weights are stored separately and are not included in this repository.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Vigneshbabu4/Vignesh_MUC_Toxic.git
cd Vignesh_MUC_Toxic
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
pip install torch transformers safetensors pyarrow jupyter
```

### 4. Run the Notebooks

```bash
jupyter notebook
```

Open the Phase 1 or Phase 2 notebook to explore the implementation.

**Important:** To load the trained DistilBERT model, obtain the corresponding model weights and place `model.safetensors` inside `saved_distilbert_toxic/`.

## Applications

- Social media content moderation
- Online community safety
- Toxic language detection
- Automated comment filtering
- Digital platform moderation systems

## Future Enhancements

- Deploy the classifier through a REST API.
- Build a real-time toxic comment detection interface.
- Extend classification to multiple toxicity categories.
- Improve performance through hyperparameter optimization.
- Integrate the model into social media moderation workflows.

## Author

**Vignesh Babu Guthi**

B.Tech – Computer Science and Engineering (AI & ML)

- GitHub: [Vigneshbabu4](https://github.com/Vigneshbabu4)
- Portfolio: [gvignesh.in](https://gvignesh.in)

---

⭐ If you find this project useful, consider giving this repository a star.

**Built with Python, NLP, and Transformer-based Deep Learning.**
