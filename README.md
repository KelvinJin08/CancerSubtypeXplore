# CancerSubtypeXplore
A Modular Platform for Multi-Omics Cancer Subtype Prediction and Biomarker Consensus Discovery



## 🧩 Overview

**CancerSubtypeXplore** is a modular, user-friendly platform designed for **multi-omics cancer subtype prediction** and **biomarker discovery**.  
It integrates standardized TCGA datasets with both classical and deep learning models in a unified, no-code environment.  
The system is composed of four functional modules:

1. **Dataset Module** – Curated and standardized TCGA multi-omics datasets (mRNA, DNA methylation, miRNA) across 17 cancer types.  
2. **Machine Learning Module** – Automated benchmarking using classical classifiers (SVM, Random Forest, etc.).  
3. **Disign Your Deep Learning Module** – Interactive interface for designing and training custom neural networks without coding.  
4. **Biomarker Analysis Module** – Extraction and cross-model comparison of top-ranked biomarkers to identify robust pan-cancer signatures.  



## 🪢  Workflow

<img width="832" height="544" alt="image" src="https://github.com/user-attachments/assets/d70bfd75-d95c-41cb-a29c-f87daac15298" />


**Figure:** Overview of the CancerSubtypeXplore workflow
**a. Dataset preprocessing** – Curated TCGA multi-omics datasets (mRNA, DNA-methylation, miRNA) are presented after prior download, filtering, and normalization, ensuring consistent feature dimensions across projects. **b. Machine-learning baseline** – Classical algorithms (e.g., Logistic Regression, SVM, Random Forest) are benchmarked to establish baseline performance across cancers. **c. Deep-learning model design** – Users can interactively define or customize neural architectures without coding to explore model configurations beyond ML baselines. **d. Cross-model and cross-cancer biomarker discovery** – Contribution-based feature-ranking and frequency aggregation identify stable biomarkers reproducibly highlighted by multiple deep-learning models.



## 📂 Repository Structure

```
CancerSubtypeXplore/
├── data/
│   ├── independent/        # 10 independent TCGA datasets
│   └── cross_cancer/          # 7 cross-cancer TCGA datasets
│
├── static/                          # Frontend static assets served by FastAPI
│   ├── index.html                   # Web interface for CancerSubtypeXplore
│   ├── script.js                    # Frontend logic (user interaction, requests)
│   └── style.css                    # Styling for the web interface
│
├── __init__.py                      # Package initialization
├── config.py                        # Configuration file (dataset paths, constants)
├── main.py                          # FastAPI application entry point
├── make_ensembl_to_symbol.py        # Utility script for converting Ensembl IDs to gene symbols
├── models_nn.py                     # Neural network architecture definitions (DIY deep learning module)
│
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```
---

## 🚀 Quick Start

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu             # You can also download the GPU version that matches your computer
```

### 2️⃣ Launch the FastAPI backend
```bash
uvicorn main:app --reload
```
Then open http://127.0.0.1:8000 to explore the API.

## 🐳Or Run with Docker

### 1️⃣ Build the Docker image
```bash
docker build -t cancersubtypexplore:cpu .
```

### 2️⃣ Run the container
```bash
docker run --rm -p 8000:8000 cancersubtypexplore:cpu
```

Then open http://127.0.0.1:8000 to access the application.

### 3️⃣ Run with a local data directory mounted
If you want to use your own local dataset directory, mount it into the container:

```bash
docker run --rm -p 8000:8000 \
  -v "/path/to/your/local/data:/app/data" \
  cancersubtypexplore:cpu
```

For example, on Windows PowerShell:

```powershell
docker run --rm -p 8000:8000 `
  -v "D:\path\to\your\data:/app/data" `
  cancersubtypexplore:cpu
```

Then open http://127.0.0.1:8000 in your browser.

## 🖥️ Web Tool Preview

<img width="832" height="990" alt="image" src="https://github.com/user-attachments/assets/e1cd16df-8127-44d0-baab-7d835a45c599" />
<img width="832" height="990" alt="image" src="https://github.com/user-attachments/assets/5725132c-1274-4108-b274-58f423cfe83f" />




<img width="832" height="328" alt="image" src="https://github.com/user-attachments/assets/09735ebe-6ba2-49a2-a465-687d3d441621" />

**Figure:** ROC curve for binary classification (TCGA-UCS).



<img width="832" height="276" alt="image" src="https://github.com/user-attachments/assets/0156e2a4-c7ad-4185-9635-16e799580ebb" />

**Figure:** Loss curve and early stop (TCGA-BRCA).



<img width="832" height="315" alt="image" src="https://github.com/user-attachments/assets/14fcd2d0-d55f-4def-bcfd-a8bb2f0c5e16" />

**Figure:** PCA using only Top-50 biomarkers · Explained Variance Ratio (EVR) = 0.088, 0.065 · KMeans K=5 (TCGA-BRCA)









