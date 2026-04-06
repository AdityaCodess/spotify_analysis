````markdown
# 🎧 Spotify Mental Health Analyzer

An interactive, data-driven web dashboard built with Python and Streamlit. This application applies advanced statistical modeling and machine learning techniques to the Kaggle "Mental Health and Music" dataset to explore the relationship between music listening habits and mental health outcomes.

## 🚀 Project Overview

This project satisfies comprehensive mathematical and statistical requirements by breaking down complex analyses into an intuitive, modular 6-tab interface.

### Key Statistical Features Implemented:

- **Simple Linear Regression:** Least Squares Method and trendline analysis.
- **Multivariate Analysis:** Multiple Linear Regression, Partial Correlation concepts, and Residual Assumption diagnostics.
- **Non-Linear Models:** Polynomial (Degree 2), Cubic (Degree 3), Exponential, and Cosine curve fitting.
- **Classification Models:** Binomial and Multinomial Logistic Regression utilizing the Sigmoid Function.
- **Regularization Techniques:** L1 (Lasso), L2 (Ridge), and Elastic Net optimization for feature selection.
- **Time-Series Analysis:** Seasonality simulation and forecasting (Naive vs. Moving Average methods).

---

## 📂 Folder Architecture

The project follows a clean, decoupled architecture separating the data pipeline, mathematical engine, and UI components:

```text
spotify-mental-health-ui/
├── data/
│   └── raw/                 # PLACE KAGGLE CSV HERE
├── src/                     # Backend Math Engine
│   ├── data_loader.py       # Data cleaning and caching
│   ├── linear_models.py     # Simple/Multiple Regression
│   ├── logistic_models.py   # Classification
│   ├── nonlinear_models.py  # Curve Fitting
│   ├── regularization.py    # L1, L2, Elastic Net
│   └── time_series.py       # Forecasting Simulation
├── ui/                      # Frontend Application
│   ├── tabs/                # Individual dashboard views
│   └── main.py              # Application router
├── requirements.txt         # Dependencies
└── README.md
```
````

---

## ⚙️ Installation & Setup

Follow these steps to run the dashboard locally.

### 1. Prerequisites

Ensure you have Python 3.8+ installed on your machine.

### 2. Install Dependencies

Open your terminal in the root project folder and run:

```bash
pip install -r requirements.txt
```

If you haven't created a `requirements.txt` yet, simply run:

```bash
pip install streamlit pandas numpy scikit-learn plotly scipy
```

### 3. Add the Dataset

This application requires the Kaggle dataset to function.

- Download the dataset from Kaggle: **Mental Health and Music Relationship Analysis**
- Ensure the downloaded file is named `mxmh_survey_results.csv`
- Place the file exactly in this directory:

```text
data/raw/mxmh_survey_results.csv
```

### 4. Launch the Dashboard

Run the following command in your terminal from the root folder:

```bash
streamlit run ui/main.py
```

A browser window will automatically open at:
[http://localhost:8501](http://localhost:8501)

---

## 📊 Dashboard Modules (How to Use)

### Tab 1: The Vibe Check

Select a mental health metric to view its direct correlation with daily listening hours. Toggle the Least Squares trendline to view the mathematical slope and intercept.

### Tab 2: Complexity Engine

Select multiple variables to run a Multiple Linear Regression. Observe how adding noise variables affects the R-Squared vs. Adjusted R-Squared metrics, and check the Residual Plot for regression assumptions.

### Tab 3: Curve Fitter

Compare straight-line models against Polynomial, Cubic, Exponential, and Cosine curves to see which model best fits human behavioral data.

### Tab 4: The Categorizer

Use Logistic Regression to categorize users into risk brackets. View the mathematical Sigmoid curve that bends continuous data into 0-to-1 probabilities.

### Tab 5: The Optimizer

Apply L1 (Lasso) or L2 (Ridge) penalties to a noisy dataset. Watch the dynamic bar chart as the algorithm mathematically deletes useless variables to prevent overfitting.

### Tab 6: The Timeline

Since the dataset is cross-sectional, this tab mathematically simulates a 365-day timeline based on user stats, injecting seasonality to compare Naive vs. Moving Average forecasting methods.

```

```
