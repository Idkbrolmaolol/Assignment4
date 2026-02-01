import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

raw = {
    "age": [25, "N/A", 40, 33, "?"],
    "income": [50000, 60000, None, "unknown", 80000],
    "churned": [0, 1, 0, 1, 0],
}

df_raw = pd.DataFrame(raw)

df = df_raw.replace(["N/A", "NA", "not reported", "unknown", "?"], np.nan)
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["income"] = pd.to_numeric(df["income"], errors="coerce")

def missing_summary(df):
    return df.isna().mean() * 100, df.isna().mean(axis=1) * 100

col_missing, row_missing = missing_summary(df)

df_A = df.dropna(subset=["age", "income"])
X_A = df_A[["age", "income"]]
y_A = df_A["churned"]

df_B = df.copy()
df_B["age_missing"] = df_B["age"].isna().astype(int)
df_B["income_missing"] = df_B["income"].isna().astype(int)

imputer = SimpleImputer(strategy="median")
df_B[["age", "income"]] = imputer.fit_transform(df_B[["age", "income"]])

X_B = df_B[["age", "income", "age_missing", "income_missing"]]
y_B = df_B["churned"]

model_A = LogisticRegression()
model_A.fit(X_A, y_A)
acc_A = accuracy_score(y_A, model_A.predict(X_A))

model_B = LogisticRegression()
model_B.fit(X_B, y_B)
acc_B = accuracy_score(y_B, model_B.predict(X_B))

print(col_missing)
print(row_missing)
print({
    "rows_A": len(df_A),
    "rows_B": len(df_B),
    "accuracy_A": acc_A,
    "accuracy_B": acc_B
})