# Predicting Liver Disease Using Machine Learning: An End-to-End Classification Project

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)
![Status](https://img.shields.io/badge/Status-Completed-success)

An end-to-end machine learning project that investigates the use of clinical biomarkers to identify patients with liver disease using supervised classification models.

The project follows a complete data science workflow, including exploratory data analysis, data quality assessment, preprocessing, hyperparameter optimization, model comparison, and unbiased evaluation on an independent test set.

Two tree-based ensemble methods - **Random Forest** and **Gradient Boosting** - are evaluated under different preprocessing strategies. Their performance is compared using recall, a metric chosen to prioritize the correct identification of patients with liver disease.

This repository was developed as a portfolio project to demonstrate practical machine learning skills and the complete development process of a supervised classification problem using Python and the scikit-learn ecosystem.

## Highlights

* Developed an end-to-end machine learning workflow for liver disease classification.
* Investigated potential data quality issues by identifying suspicious observations and making evidence-based preprocessing decisions before model training.
* Performed exploratory data analysis (EDA) to investigate variable distributions, relationships, and class imbalance.
* Compared multiple preprocessing strategies, including **Robust Scaling**, **logarithmic transformation**, and **Quantile Transformer**.
* Optimized model hyperparameters using **GridSearchCV** combined with **stratified cross-validation**.
* Evaluated and compared **Random Forest** and **Gradient Boosting** classifiers using **recall** as the primary performance metric.
* Performed an unbiased evaluation on an independent test set to assess the model's generalization capability.
* Documented every stage of the project with explanations, visualizations, and interpretation of the results.

## Technologies

The project was developed using the following libraries and tools:

- Python 3.12
- NumPy: numerical computing
- Pandas: data manipulation and analysis
- Matplotlib: data visualization
- Seaborn: statistical data visualization
- Scikit-learn: machine learning models, preprocessing, and model evaluation
- Statsmodels: statistical analysis
- Jupyter Notebook: interactive analysis and documentation

## Dataset

This project uses the **Indian Liver Patient Dataset (ILPD)**, a publicly available dataset containing clinical records collected from patients in the northeastern region of Andhra Pradesh, India.

The dataset consists of **583 patient records**, each described by demographic information and laboratory biomarkers commonly used in liver disease assessment. The objective is to predict whether a patient suffers from liver disease based on these clinical measurements.

### Dataset Summary

| Item       | Description                                  |
| ---------- | -------------------------------------------- |
| Records    | 583 patients                                 |
| Predictors | 10 predictor variables                       |
| Target     | Liver disease classification                 |
| Source     | Kaggle (Indian Liver Patient Dataset – ILPD) |

The predictor variables include demographic information (age and gender) and several biochemical markers, such as total bilirubin, direct bilirubin, alkaline phosphatase, alanine aminotransferase (SGPT), aspartate aminotransferase (SGOT), total protein, albumin, and the albumin/globulin ratio.

Before model development, the dataset was explored to identify class imbalance, investigate possible data quality issues, analyze variable distributions, and examine relationships between the clinical attributes.

**Dataset Source**

- [Indian Liver Patient Dataset (ILPD) – Kaggle](https://www.kaggle.com/datasets/fatemehmehrparvar/liver-disorders/data)

## Project Workflow

The project follows a complete supervised machine learning workflow, from data exploration to the evaluation of the final model.

```text
Dataset
        ↓
Exploratory Data Analysis
        ↓
Data Quality Investigation
        ↓
Data Preprocessing
        ↓
Model Training & Hyperparameter Tuning
        ↓
Model Comparison
        ↓
Independent Test Set Evaluation
```

Model selection was performed using *GridSearchCV* with *five-fold stratified cross-validation*, optimizing the *recall* metric. The best-performing configuration was then evaluated on an independent test set to assess its generalization performance.

## Key Findings

The exploratory data analysis provided important insights into the characteristics of the dataset before model development.

* The dataset is **imbalanced**, with most patients belonging to the liver disease class.
* Most biochemical markers exhibit **positively skewed distributions** and contain **extreme values**, motivating the evaluation of different preprocessing strategies.
* Strong correlations were observed between some biochemical markers, particularly **Total Bilirubin (TB)** and **Direct Bilirubin (DB)**, which is consistent with their physiological relationship.

<p align="center">
  <img src="images/heatmap.png" width="700">
</p>

***Figure 1**. Spearman correlation matrix showing strong relationships among several biochemical markers, particularly between total and direct bilirubin.*


* A detailed investigation of a suspicious observation demonstrated the importance of **evidence-based data quality assessment** before model development.
* Four different data representations (original, Robust Scaling, logarithmic transformation, and Quantile Transformer) were compared to evaluate their impact on model performance.

## Results

The table below summarizes the best-performing configuration for each evaluated algorithm.

| Model             | Best Preprocessing                     | Cross-Validation Recall | Independent Test Recall |
| :---------------- | :------------------------------------- | ----------------------: | ----------------------: |
| Random Forest     | Robust Scaling                         |                  0.9033 |                  0.9157 |
| Gradient Boosting | All evaluated preprocessing strategies |                  0.9879 |                  0.9880 |

<p align="center">
  <img src="images/results.png" width="700">
</p>

***Figure 2**. Comparison of recall obtained during cross-validation and on the independent test set for the best-performing Random Forest and Gradient Boosting models.*

*Gradient Boosting* achieved the highest recall while maintaining nearly identical performance on the independent test set, indicating good generalization. In contrast, *Random Forest* showed only minor sensitivity to the evaluated preprocessing strategies, consistent with the robustness of tree-based methods to feature scaling and monotonic transformations.

### Summary

- **Gradient Boosting** achieved the highest **recall** during cross-validation and maintained virtually identical performance on the independent test set, indicating good generalization to unseen data.
- **Random Forest** also produced strong results, although its **recall** was consistently lower than that of **Gradient Boosting**.
- Different preprocessing strategies had **little influence** on the performance of either model, suggesting that these tree-based ensemble methods were robust to the evaluated data transformations.

## Repository Structure

```text
.
├── README.md
├── README.pt-BR.md
├── notebooks/
│   ├── liver_disease_classification_en.ipynb
│   └── liver_disease_classification_pt_BR.ipynb
├── data/
│   └── indian_liver_patient.csv
├── images/
├── requirements.txt
└── LICENSE
```

| Item                 | Description                                                                       |
| -------------------- | --------------------------------------------------------------------------------- |
| **README.md**        | Project documentation in English.                                                 |
| **README.pt-BR.md**  | Project documentation in Brazilian Portuguese.                                    |
| **notebooks/**       | Jupyter notebooks containing the complete project in both English and Portuguese. |
| **data/**            | Dataset used throughout the project.                                              |
| **images/**          | Figures and illustrations used in the documentation.                              |
| **requirements.txt** | Python packages required to reproduce the project.                                |
| **LICENSE**          | Project license.                                                                  |


## Getting Started

Developed and tested with **Python 3.12**.

### Clone the repository

```bash
git clone https://github.com/saito-keiji/liver-disease-classification.git
```

### Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate the virtual environment:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### Install the dependencies

The required packages are listed in `requirements.txt`.

```bash
pip install -r requirements.txt
```

This installs all libraries required to reproduce the analysis.

### Start Jupyter

```bash
jupyter notebook
```

or

```bash
jupyter lab
```

Then open the notebook corresponding to your preferred language:

* `notebooks/liver_disease_classification_en.ipynb`
* `notebooks/liver_disease_classification_pt_BR.ipynb`


## Future Improvements

Several extensions could be explored to further improve this project, including:

* evaluating additional machine learning algorithms, such as **XGBoost**, **LightGBM**, and **CatBoost**;
* applying Bayesian optimization for hyperparameter tuning;
* investigating feature selection techniques;
* evaluating **additional** performance metrics, such as **ROC AUC** and **Precision-Recall AUC**;
* validating the models on independent datasets (*external validation*).

## Author

**Marcelo Keiji Saito**

- **GitHub:** https://github.com/saito-keiji
- **ORCID:** https://orcid.org/0009-0006-6069-2549

## License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.

## Final Remarks

Thank you for visiting this repository. I hope this project is useful for learning, discussion, or inspiration. Suggestions and constructive feedback are always welcome.
