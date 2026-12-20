# Credit Scoring: Give Me Some Credit

Mijoz 2 yil ichida qarzni jiddiy kechiktiradimi, shuni bashorat qiluvchi model.

## Ma'lumot
Kaggle: "Give Me Some Credit" (150 000 mijoz, 11 ustun).
Fayl `cs-training.csv` bu yerga yuklanmagan, Kaggle'dan yuklab, `skoring.py` bilan bir papkaga qo'ying.

## Modellar va natijalar
| Model | ROC-AUC | Gini |
|---|---|---|
| Logistic Regression | 0.8606 | 0.7211 |
| Gradient Boosting | 0.8671 | 0.7343 |

## Model tushuntirishi (SHAP)
![SHAP summary](shap_summary.png)

- Eng muhim omil: kredit limitidan foydalanish darajasi.
- Yosh va daromad oshgani sari xavf kamayadi.
- Kechikish soni kam uchraydi, lekin uchraganda ta'siri juda katta.

## Ma'lumotni tozalash
Dastlabki Logistic Regression Gini 0.60 edi. Quyidagilar uni 0.72 ga oshirdi:
- `RevolvingUtilization` va `DebtRatio` dagi outlierlar kesildi (clip).
- Kechikish ustunlaridagi maxsus kodlar (96, 98) nolga almashtirilib, alohida `SpecialCode` belgisi qo'shildi.
- Natijada barcha kechikish omillari mantiqiy (musbat) ta'sir ko'rsatdi.

## Xulosa
Tozalashdan keyin Logistic Regression va Gradient Boosting natijalari deyarli teng.
Bank sharoitida tushuntirish oson bo'lgani uchun Logistic Regression afzal.

## Ishga tushirish
```bash
pip install -r requirements.txt
python skoring.py
```

## Takrorlash (reproducibility)
- Train/test bo'linishi: 80/20, `stratify=y`, `random_state=42`
- Logistic Regression: `StandardScaler`, `max_iter=1000`, `class_weight="balanced"`
- Gradient Boosting: `HistGradientBoostingClassifier` (standart giperparametrlar), `random_state=42`
- Python 3.14, pandas, scikit-learn

## English summary
Predicts the probability of serious delinquency within 2 years (Kaggle "Give Me Some Credit", 150,000 customers).
Compares Logistic Regression and Gradient Boosting. After cleaning outliers and special codes (96/98),
Logistic Regression Gini rose from 0.60 to 0.72 (Gradient Boosting: 0.73). Model explained with SHAP.
To run: download `cs-training.csv` from Kaggle, put it next to `skoring.py`, then `pip install -r requirements.txt` and `python skoring.py`.
