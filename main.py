# =======================
# Imports
# =======================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# =======================
# Data Loading
# =======================

train = pd.read_csv("data\\train.csv")
test = pd.read_csv("data\\test.csv")

# =======================
# Data Exploration
# =======================

print(train.describe(), "\n")
train.info()
print("\n", train.select_dtypes(exclude="number").head())

plt.figure(figsize=(5, 4))
sns.countplot(train["Embarked"])
plt.title("Number of passengers by Embarked")
plt.savefig("images\\Embarked_distribution", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(5, 4))
sns.boxplot(train["Fare"])
plt.title("Checking for outliers in the Fare column")
plt.savefig("images\\Fare_outliers", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(5, 4))
sns.boxplot(train["Age"])
plt.title("Checking for outliers in the Age column")
plt.savefig("images\\Age_outliers", dpi=300, bbox_inches="tight")
plt.show()

# =======================
# Features Selection
# =======================

X = train[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]
y = train["Survived"]

# =======================
# Train-Test-Split
# =======================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =======================
# Data Cleaning
# =======================

print(X_train.isna().sum())
print(X_test.isna().sum())

median_age = X_train["Age"].median()

X_train["Age"] = X_train["Age"].fillna(median_age)
X_test["Age"] = X_test["Age"].fillna(median_age)

X_train["Embarked"] = X_train["Embarked"].fillna(X_train["Embarked"].mode()[0])

# =======================
# Encoding
# =======================


def encode(df: pd.DataFrame) -> pd.DataFrame:

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    df["Embarked"] = df["Embarked"].map({"C": 0, "Q": 1, "S": 2})

    return df


X_train = encode(X_train)
X_test = encode(X_test)

# =======================
# Scaling
# =======================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =======================
# Model Selection
# =======================

log_reg = LogisticRegression()
dec_tree = DecisionTreeClassifier(random_state=42)
ran_for = RandomForestClassifier(random_state=42)
knn = KNeighborsClassifier()

# =======================
# Model Training
# =======================

# Models that benefit from scaling
log_reg.fit(X_train_scaled, y_train)
knn.fit(X_train_scaled, y_train)

# Tree-based models
dec_tree.fit(X_train, y_train)
ran_for.fit(X_train, y_train)

# =======================
# Model Prediction
# =======================

# Models using scaled features
y_pred_logistic = log_reg.predict(X_test_scaled)
y_pred_knn = knn.predict(X_test_scaled)

# Tree-based models
y_pred_tree = dec_tree.predict(X_test)
y_pred_forest = ran_for.predict(X_test)

# =======================
# Model Evaluation
# =======================

print("=" * 42)
print(f"Logistic Regression Accuracy: {accuracy_score(y_test, y_pred_logistic)}")
print("=" * 42, "\n")

print("=" * 42)
print(f"KNN Accuracy: {accuracy_score(y_test, y_pred_knn)}")
print("=" * 42, "\n")

print("=" * 42)
print(f"Decision Tree Accuracy: {accuracy_score(y_test, y_pred_tree)}")
print("=" * 42, "\n")

print("=" * 42)
print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred_forest)}")
print("=" * 42)


# =======================
# Final Training Data
# =======================

# Prepare X and y
X_final = train[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]
y_final = train["Survived"]

# Fill missing values
print(X_final.isna().sum())

final_age_median = X_final["Age"].median()
X_final["Age"] = X_final["Age"].fillna(final_age_median)

final_embarked_mode = X_final["Embarked"].mode()[0]
X_final["Embarked"] = X_final["Embarked"].fillna(final_embarked_mode)

# Encode
X_final = encode(X_final)

# Scale
scaler = StandardScaler()

X_final_scaled = scaler.fit_transform(X_final)

# =======================
# Kaggle Test Data
# =======================

# Prepare final test
final_test = test[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]].copy()

# Explore data
plt.figure(figsize=(5, 4))
sns.boxplot(final_test["Age"])
plt.title("Age Outliers - Kaggle Test Data")
plt.savefig("images\\Age_outliers_test", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(5, 4))
sns.boxplot(final_test["Fare"])
plt.title("Fare Outliers - Kaggle Test Data")
plt.savefig("images\\Fare_outliers_test", dpi=300, bbox_inches="tight")
plt.show()

# Fill missing values
print(final_test.isna().sum())

final_age_median = X_final["Age"].median()
final_test["Age"] = final_test["Age"].fillna(final_age_median)

final_test["Fare"] = final_test["Fare"].fillna(X_final["Fare"].median())

# Encode
final_test = encode(final_test)

# Scale
final_test_scaled = scaler.transform(final_test)

# =======================
# Final Model Training
# =======================

# Select final model
final_model = LogisticRegression()

final_model.fit(X_final_scaled, y_final)

# =======================
# Final Model Prediction
# =======================

y_pred_final = final_model.predict(final_test_scaled)

# =======================
# Create Submission
# =======================

submission = pd.DataFrame(
    {"PassengerId": test["PassengerId"], "Survived": y_pred_final}
)
submission.to_csv("submission.csv", index=False)
