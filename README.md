# tabular-ml-churn

Учебный DS-проект: предсказание оттока (churn) на табличных данных.

Показывает полный цикл, который ждут от junior Data Science Engineer:

1. данные и пропуски  
2. train / test split без утечек  
3. baseline (Logistic Regression)  
4. основная модель (CatBoost)  
5. метрики (ROC-AUC, F1), подбор порога  
6. feature importance  
7. сохранение модели и **инференс** на новых строках  

Датасет синтетический (edtech-like), но схема признаков похожа на реальную операционку: филиал, посещаемость, пропуски занятий, оценки, тикеты поддержки, задержки оплаты, тариф, канал привлечения.

## Результаты (seed=42)

| Модель | ROC-AUC | F1 |
|---|---:|---:|
| Logistic Regression (baseline) | ~0.85 | ~0.51 |
| **CatBoost** (порог подобран по F1) | ~0.82 | **~0.56** |

Точные цифры после прогона лежат в `artifacts/metrics.json`.

Сильнее всего на отток влияют: `lessons_attended`, `lessons_missed`, `plan`, `tenure_months` (см. `artifacts/feature_importance.csv`).

## Как запустить

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) данные
python -m src.generate_data

# 2) обучение + метрики + модель
python -m src.train

# 3) инференс на новых данных (тот же формат признаков)
python -m src.infer --input data/customers.csv --output artifacts/predictions.csv
```

## Структура

```
data/customers.csv          # признаки + churned
src/generate_data.py        # генерация синтетики
src/train.py                # обучение, валидация, артефакты
src/infer.py                # загрузка модели → вероятности
artifacts/
  metrics.json
  catboost_model.cbm
  feature_importance.csv
  inference_sample.csv
  classification_report.txt
```

## Зачем этот репозиторий в резюме

Показывает не только SQL/воронки, а DS-цикл: **обучение → метрики → инференс**.  
Это как раз то, чего не хватает, если в опыте в основном аналитика.

Автор: [suvorovKraker](https://github.com/suvorovKraker)
