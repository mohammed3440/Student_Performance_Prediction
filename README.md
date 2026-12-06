
# Student Success Predictor

## Project Overview

Student Success Predictor is an AI-based application developed for the ARTI303 Programming for Artificial Intelligence course.

The application predicts students' final mathematics grades using machine learning and provides visualizations to help users understand academic performance.

## Features

- Data loading, validation and cleaning.
- Exploratory data analysis and visualization.
- Student grade prediction using machine learning.
- Comparison of Linear Regression and Random Forest.
- Interactive Streamlit interface.
- Input validation and exception handling.
- Logging and configuration management.
- Automated testing.

## Dataset

The project uses the Student Performance dataset from the UCI Machine Learning Repository.

- Dataset file: student-mat.csv
- Student records: 395
- Original columns: 33
- Selected input features: 5
- Target variable: G3
- License: CC BY 4.0

Source: https://archive.ics.uci.edu/dataset/320/student-performance

The processed dataset contains only the five selected input features and the target variable.

## Input Features

| Feature | Description |
|---|---|
| studytime | Weekly study time category |
| failures | Previous class failures |
| absences | Number of school absences |
| G1 | First period grade |
| G2 | Second period grade |

The output is the predicted final grade (G3) out of 20.

## Data Processing Workflow

Load → Validate → Clean → Explore → Visualize → Transform → Export → Summary

## AI Models

Two machine learning models were trained:

- Linear Regression
- Random Forest Regression

The dataset was divided into 80% training data and 20% testing data.

Five-fold cross-validation was used to select the model with the lowest Mean Absolute Error.

Random Forest was selected as the best model.

## Model Evaluation

| Metric | Result |
|---|---:|
| MAE | 1.05 |
| RMSE | 1.62 |
| R² | 0.8725 |

## Project Structure

```text
Student_Performance_Prediction/
├── data/
│   ├── student-mat.csv
│   └── processed_students.csv
├── models/
│   └── student_model.pkl
├── tests/
│   └── test_project.py
├── app.py
├── config.py
├── data_processing.py
├── logger.py
├── model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

The project was developed using Python 3.14.

Open a terminal in the main project directory.

Create a virtual environment:

```powershell
py -3.14 -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required libraries:

```powershell
python -m pip install -r requirements.txt
```

## Running the Project

### 1. Data Processing

```powershell
python data_processing.py
```

Close each visualization window to continue the workflow.

### 2. Model Training

```powershell
python model.py
```

This trains, evaluates and saves the selected model.

### 3. Streamlit Application

```powershell
python -m streamlit run app.py
```

Open the local application at:

http://localhost:8501

## Example Prediction

| Input | Value |
|---|---:|
| Study time category | 2 |
| Previous failures | 0 |
| Absences | 4 |
| First period grade | 14 |
| Second period grade | 16 |

Expected predicted final grade: 15.90/20.

## Testing

After completing data processing and model training, run:

```powershell
python -m pytest tests -v
```

All seven automated tests passed during development.

## Limitations

- The dataset contains a limited number of students from two Portuguese secondary schools.
- The model relies on previous academic grades.
- Predictions may not generalize to other schools or educational systems.
- The timing of recorded absences is not established for prospective prediction.
- Predicted grades are estimates and should not replace educators' judgment.

## Data Ethics

The project uses publicly available educational data. The model uses only the five selected academic and behavioral features.

Users should not enter confidential student information.

## AI Usage

Generative AI assisted with development, explanations, debugging and documentation. Details are provided in the separate AI Usage Report.

## Course Information

- Course: ARTI303 - Programming for Artificial Intelligence
- University: Imam Abdulrahman Bin Faisal University
- Project: AI Data Processing and Intelligent Application
