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
pip install pandas scikit-learn
python skoring.py
