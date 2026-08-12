# Titanic Survival Prediction 🚢

A beginner machine learning project using the Titanic dataset from Kaggle.

The goal is to predict whether a passenger survived the Titanic disaster based on features such as passenger class, sex, age, family size, fare, and port of embarkation.

## Workflow

* Exploratory Data Analysis
* Feature selection
* Train/validation split
* Missing value handling
* Categorical feature encoding
* Feature scaling
* Model training and evaluation
* Final model training
* Kaggle submissionubmission

## Models

The following classification models were tested:

* Logistic Regression
* K-Nearest Neighbors
* Decision Tree
* Random Forest

## Kaggle Result

**Score: 0.76794**

## Project Structure

```text
kaggle-titanic/
├── data/
├── images/
├── main.py
├── submission.csv
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Run

bash
python main.py


The script trains and evaluates the models, trains the final model, and creates `submission.csv`.