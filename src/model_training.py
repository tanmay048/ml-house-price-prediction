import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------------
# LOAD DATA
# -----------------------------------

df = pd.read_csv("data/processed/cleaned_data.csv")

print("\nDATA LOADED SUCCESSFULLY!")

# -----------------------------------
# DROP UNUSED COLUMNS
# -----------------------------------

df = df.drop(columns=["date", "street", "country"])

# -----------------------------------
# FEATURES & TARGET
# -----------------------------------

X = df.drop("price", axis=1)
y = df["price"]

# -----------------------------------
# NUMERIC & CATEGORICAL COLUMNS
# -----------------------------------

numeric_features = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated"
]

categorical_features = [
    "city",
    "statezip"
]

# -----------------------------------
# PREPROCESSING
# -----------------------------------

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# MODELS
# -----------------------------------

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_score = 0

print("\nMODEL PERFORMANCE:\n")

# -----------------------------------
# TRAIN & EVALUATE
# -----------------------------------

for name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"{name}")
    print(f"MAE: {mae:.2f}")
    print(f"R2 Score: {r2:.4f}")
    print("-" * 40)

    if r2 > best_score:
        best_score = r2
        best_model = pipeline

# -----------------------------------
# SAVE BEST MODEL
# -----------------------------------

with open("models/model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("\nBEST MODEL SAVED SUCCESSFULLY!")