# MachineGuard – Predictive Maintenance Using Machine Learning

A beginner-friendly machine learning project that predicts potential machine failures using industrial sensor data. The project includes data cleaning, exploratory data analysis, model training, evaluation and an interactive Streamlit dashboard.

## Project Overview

Predictive maintenance uses machine data to identify possible equipment failures before they happen. This project uses sensor readings such as temperature, rotational speed, torque and tool wear to predict whether a machine is likely to fail.

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- Records: 10,000
- Input features: 6
- Target: Machine Failure
- Dataset type: Industrial predictive maintenance data

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Project Workflow

1. Dataset collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature preparation and train-test splitting
5. Model training and comparison
6. Model evaluation
7. Machine failure prediction
8. Interactive Streamlit dashboard

## Machine Learning Models

Three classification models were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest

**Selected Model:** Random Forest Classifier

## Model Performance

Final test-set results:

| Metric | Score |
|---|---:|
| Accuracy | 97.90% |
| Precision | 70.97% |
| Recall | 64.71% |
| F1-Score | 67.69% |
| ROC-AUC | 95.96% |

These results are based on the held-out test dataset. The model can still miss some actual machine failures, so predictions should be treated as decision-support information rather than guaranteed warnings.

## Dashboard Features

- Project overview and dataset statistics
- Dataset analysis and visualizations
- Machine failure analysis
- Model performance evaluation
- Manual sensor-based failure prediction
- Dataset sample-based prediction
- Prediction report download
- Light and dark appearance modes

## Project Structure

```text
MachineGuard/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── best_model.joblib
│
├── notebooks/
│
├── reports/
│   ├── figures/
│   ├── confusion_matrix.png
│   └── model_comparison_validation.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── prepare_data.py
│   ├── train_model.py
│   └── predict.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/MachineGuard.git
cd MachineGuard
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment**

Windows PowerShell:

```powershell
.venv\Scripts\Activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the Streamlit dashboard**

```bash
streamlit run dashboard/app.py
```

## Troubleshooting

### 1. PowerShell Script Execution Error

If you get an error stating that script execution is disabled, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the virtual environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Python or Pip Not Recognized

Check whether Python is installed and available:

```powershell
python --version
pip --version
```

If Python is not recognized, install Python and ensure it is added to your system PATH.

### 3. Required Module Not Found

If you encounter a `ModuleNotFoundError`, activate the virtual environment and reinstall dependencies:

```powershell
pip install -r requirements.txt
```

### 4. Streamlit Command Not Found

Run Streamlit through Python:

```powershell
python -m streamlit run dashboard/app.py
```

### 5. Model File Not Found

Ensure the trained model exists at:

```text
models/best_model.joblib
```

The dashboard requires this saved model file to generate predictions.

### 6. Port Already in Use

If port 8501 is already occupied, run the dashboard using another port:

```powershell
streamlit run dashboard/app.py --server.port 8502
```

Open the local URL displayed in the terminal.

## Learning Outcomes

- Understanding a real-world predictive maintenance problem
- Cleaning and preparing industrial datasets
- Performing exploratory data analysis
- Training and comparing classification models
- Evaluating machine learning performance
- Building an interactive ML dashboard

## Project Type

Mini Project | AI & Machine Learning

**Note:** This is an educational project based on a historical dataset, not a live industrial monitoring system.
