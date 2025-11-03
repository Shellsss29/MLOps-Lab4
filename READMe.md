#  Diabetes Risk Prediction using Logistic Regression & MLflow

This project demonstrates a complete end-to-end machine learning workflow for **predicting diabetes risk** using the **Pima Indians Diabetes Dataset**.  
It walks through data preprocessing, model training, experiment tracking, model registry, and deployment with **MLflow** — all within a Jupyter Notebook.

---

##  Project Overview

The goal of this project is to build a binary classification model that predicts whether a person is likely to have diabetes based on diagnostic health measurements such as glucose level, BMI, age, and insulin concentration.

We use **Logistic Regression** as our baseline model, wrapped inside an **MLflow** pipeline for tracking experiments, registering models, and serving real-time predictions.

---

##  Dataset

**Source:** [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

**File:** `data/diabetes.csv`

| Column | Description |
|:-------|:-------------|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-Hour serum insulin (mu U/ml) |
| BMI | Body mass index (weight/height²) |
| DiabetesPedigreeFunction | Genetic relationship score |
| Age | Age (years) |
| Outcome | 1 = diabetes, 0 = no diabetes |

---

##  Technologies Used

- **Python 3.x**
- **Jupyter Notebook**
- **Pandas / NumPy**
- **Scikit-learn**
- **Seaborn / Matplotlib**
- **MLflow**
- **Cloudpickle**

---

##  How to Run

### 1️ Clone the Repository
```bash
git clone https://github.com/<your-username>/diabetes-risk-prediction.git
cd diabetes-risk-prediction
```

### 2️ Run the Notebook
```bash
diabetes_lab.ipynb
```
Make sure your dataset is located at:
```bash
data/diabetes.csv
```


##  Workflow Summary

###  Step 1. Data Preprocessing
- Replaces invalid zero values (e.g., Glucose, BloodPressure, BMI, Insulin, SkinThickness) with NaN.
- Imputes missing values using the **median** of each column.
- Standardizes numerical features using **`StandardScaler`** for better convergence in Logistic Regression.
- Splits the dataset into **Train (60%)**, **Validation (20%)**, and **Test (20%)** sets.

---

###  Step 2. Model Training
- Constructs a **Pipeline** combining feature scaling and a **Logistic Regression** model.
- Uses **`class_weight='balanced'`** to handle class imbalance.
- Trains the model on the training data and evaluates it on the validation set.
- Logs key metrics and parameters with **MLflow**, including:
  - Validation AUC
  - Accuracy
  - F1 Score
  - Solver type and model configuration

---

###  Step 3. Model Registry & Versioning
- Registers the trained model in the **MLflow Model Registry** under the name `diabetes_risk`.
- Enables version tracking for future model updates and retraining experiments.
- Promotes the model to the **Production** stage using the MLflow Client API:
  ```python
  client.transition_model_version_stage(
        name="diabetes_risk",
        version=model_version.version,
        stage="Production"
    )
  ```

###  Step 4. Evaluation
- Loads the production model directly from the registry:
  ```python
  prod_model = mlflow.pyfunc.load_model("models:/diabetes_risk/production")
  ```
- Evaluates performance on the test set using:
- **AUC (Area Under the ROC Curve)** — measures how well the model distinguishes between diabetic and non-diabetic cases.  
- **Accuracy** — the overall percentage of correct predictions.  
- **F1-score** — the harmonic mean of precision and recall, useful for imbalanced datasets.

The evaluation confirms that the model generalizes well from validation to test data, maintaining stable performance across both sets.

---

###  Step 5. Serving & Real-time Inference

After registering and promoting the model to **Production** in MLflow, you can deploy it for real-time inference using MLflow’s built-in model serving functionality.

####  Serve the model locally
Run the following command in your terminal:


```bash
mlflow models serve -m models:/diabetes_risk/production -h 0.0.0.0 -p 5001
```

This command launches a local REST API endpoint at:
```bash
http://localhost:5001/invocations
```
The endpoint will accept HTTP POST requests containing input data and return predicted probabilities.

####  Send sample prediction requests

You can use Python to send input data to the deployed model endpoint and get real-time predictions:

```python
import requests, json

# Take a few samples from the test dataset
data = {"dataframe_split": X_test.head(5).to_dict(orient="split")}
url = "http://localhost:5001/invocations"

response = requests.post(url, json=data)
print(response.json())
```
Each response contains a list of predicted probabilities (values between 0 and 1),
indicating how likely each patient is to have diabetes.
You can apply a threshold (for example, ≥ 0.5 → diabetic) to convert probabilities into binary class labels.