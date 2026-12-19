import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Ma'lumotni tayyorlash (skoring.py dagi bilan bir xil)
df = pd.read_csv("cs-training.csv", index_col=0)
df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)

late_cols = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]
df["SpecialCode"] = (df[late_cols] >= 90).any(axis=1).astype(int)
for c in late_cols:
    df.loc[df[c] >= 90, c] = 0

df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=1.5)
df["DebtRatio"] = df["DebtRatio"].clip(upper=df["DebtRatio"].quantile(0.99))

X = df.drop("SeriousDlqin2yrs", axis=1)
y = df["SeriousDlqin2yrs"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Modelni o'qitish
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
model.fit(X_train, y_train)

# 3. SHAP: modelga masshtablangan ma'lumot beriladi
scaler, lr = model[0], model[-1]
X_train_s = pd.DataFrame(scaler.transform(X_train), columns=X.columns)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

explainer = shap.LinearExplainer(lr, X_train_s)
sample = X_test_s.iloc[:2000]
shap_values = explainer.shap_values(sample)

# 4. Umumiy rasm: qaysi omil qanchalik muhim
shap.summary_plot(shap_values, sample, show=False)
plt.savefig("shap_summary.png", bbox_inches="tight", dpi=150)
plt.close()
print("shap_summary.png saqlandi")

# 5. Bitta mijoz: eng xavfli deb baholangan mijozning sabablari
proba = model.predict_proba(X_test.iloc[:2000])[:, 1]
i = int(proba.argmax())
print("\nEng xavfli mijoz, kechiktirish ehtimoli:", round(float(proba[i]), 3))
contrib = pd.Series(shap_values[i], index=X.columns).sort_values(ascending=False)
print("\nXavfni oshirgan omillar (+) va kamaytirganlar (-):")
print(contrib.round(3))