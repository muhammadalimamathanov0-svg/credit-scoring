import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# 1. Ma'lumotni yuklash
df = pd.read_csv("cs-training.csv", index_col=0)

# 2. Bo'sh qiymatlarni to'ldirish
df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)

# 3. Maxsus kodlar (96, 98) ni tozalash
late_cols = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]
df["SpecialCode"] = (df[late_cols] >= 90).any(axis=1).astype(int)
for c in late_cols:
    df.loc[df[c] >= 90, c] = 0

# 4. Outlierlarni kesish (clip)
df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=1.5)
df["DebtRatio"] = df["DebtRatio"].clip(upper=df["DebtRatio"].quantile(0.99))

# 5. Train va test ga bo'lish
X = df.drop("SeriousDlqin2yrs", axis=1)
y = df["SeriousDlqin2yrs"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Logistic regression
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
model.fit(X_train, y_train)
auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

# 7. Gradient Boosting
gb = HistGradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)
auc_gb = roc_auc_score(y_test, gb.predict_proba(X_test)[:, 1])

# 8. Natijalar (eng oxirida chiqadi)
coefs = pd.Series(model[-1].coef_[0], index=X.columns).sort_values()
print("Omillar ta'siri:")
print(coefs)
print("\n===== NATIJA =====")
print("Logistic Regression ROC-AUC:", round(auc, 4))
print("Logistic Regression Gini:", round(2 * auc - 1, 4))
print("Gradient Boosting ROC-AUC:", round(auc_gb, 4))
print("Gradient Boosting Gini:", round(2 * auc_gb - 1, 4))