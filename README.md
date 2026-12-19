
# Credit Scoring: Give Me Some Credit

Mijoz 2 yil ichida qarzni jiddiy kechiktiradimi, shuni bashorat qiluvchi model.

## Ma'lumot
Kaggle: "Give Me Some Credit" (150 000 mijoz, 11 ustun).
Fayl `cs-training.csv` bu yerga yuklanmagan, Kaggle'dan yuklab, `skoring.py` bilan bir papkaga qo'ying.

## Modellar va natijalar
| Model | ROC-AUC | Gini |
|---|---|---|
| Logistic Regression | 0.8021 | 0.6043 |
| Gradient Boosting | 0.8674 | 0.7349 |

## Xulosa
Gradient Boosting aniqroq, chunki outlierlarga chidamli va omillar orasidagi murakkab bog'liqliklarni topadi.
Logistic Regression esa tushuntirish uchun qulay.

## Ishga tushirish
pip install pandas scikit-learn
python skoring.py
