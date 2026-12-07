# Energy Consumption Optimization (Convex -> Non-Convex -> Restored Convex)

## هيكل المشروع
```
Convex_project-main/
├── main.py                          # بيشغّل المشروع كله
├── requirements.txt
├── README.md
├── data/
│   ├── hourly_energy.csv            # الداتا الساعية (Person 1)
│   └── energy_day_24h.csv           # اليوم النموذجي 24 ساعة (Person 1)
├── src/
│   ├── common.py                    # تحميل الداتا والقيود (c, p, L, U, E)
│   ├── data_processing/
│   │   ├── preprocessing.py         # Person 1: raw -> ساعي -> يوم نموذجي
│   │   └── data_check.py            # فحص الداتا
│   ├── original_convex/
│   │   └── original_model.py        # Person 2: minimize sum(p*x)
│   ├── convexity_analysis/
│   │   └── convexity_check.py       # Person 3: إثبات الـ convexity بالـ Hessian
│   ├── non_convex/
│   │   └── non_convex_model.py      # Person 4: sum(p*sqrt(x))
│   ├── restored_convex/
│   │   └── restored_model.py        # Person 5: استعادة الـ convexity بالوتر (secant)
│   └── visualization/
│       ├── plots.py                 # Person 6: الرسومات
│       └── convex_hull.py           # Person 6: الـ convex hull
├── results/                         # results.csv + hourly_results.csv + 14 رسمة
├── report/                          # التقارير والعرض
├── original_convex/  non_convex/  restored_convex/   # الـ notebooks الأصلية للفريق (زي ما هي)
```

## التشغيل
```
pip install -r requirements.txt
python main.py
```
لتشغيل مرحلة لوحدها (من فولدر المشروع):
```
python -m src.original_convex.original_model
python -m src.non_convex.non_convex_model
python -m src.restored_convex.restored_model
python -m src.convexity_analysis.convexity_check
```
الرسومات 1-7 و 12-13 مطابقة لرسومات الـ notebooks.
