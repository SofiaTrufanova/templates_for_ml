"""
baseline_models.py — Быстрое тестирование моделей на табличных данных.
Включает:
- Линейная регрессия (для регрессии)
- Логистическая регрессия (для классификации)
- KNN
- Случайный лес
- CatBoost, XGBoost, LightGBM
- Бэггинг (BaggingClassifier/Regressor)
- Стекинг (StackingClassifier/Regressor)
- Voting (голосование)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Попробуем импортировать бустинги, если они установлены
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except ImportError:
    CatBoostClassifier = CatBoostRegressor = None
try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:
    XGBClassifier = XGBRegressor = None
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except ImportError:
    LGBMClassifier = LGBMRegressor = None


def run_baseline_models(X, y, problem_type='classification', test_size=0.2, random_state=42):
    """
    Обучает несколько моделей и возвращает таблицу с метриками.
    X: признаки (DataFrame или numpy)
    y: целевая переменная
    problem_type: 'classification' или 'regression'
    test_size: доля тестовой выборки
    random_state: для воспроизводимости
    """
    # Разделение
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if problem_type=='classification' else None
    )

    # Масштабирование (для моделей, чувствительных к масштабу)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = []

    # ----- БАЗОВЫЕ МОДЕЛИ -----
    if problem_type == 'classification':
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=random_state),
            'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
            'Random Forest (100)': RandomForestClassifier(n_estimators=100, random_state=random_state),
        }
        # Добавляем бустинги, если доступны
        if CatBoostClassifier is not None:
            models['CatBoost'] = CatBoostClassifier(iterations=100, verbose=0, random_state=random_state)
        if XGBClassifier is not None:
            models['XGBoost'] = XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=random_state)
        if LGBMClassifier is not None:
            models['LightGBM'] = LGBMClassifier(n_estimators=100, random_state=random_state)

        metric_names = ['Accuracy', 'F1 (weighted)']
        metric_funcs = [accuracy_score, lambda y, p: f1_score(y, p, average='weighted')]

        for name, model in models.items():
            # Для моделей, требующих масштабирования (логистическая регрессия, KNN) используем scaled
            if name in ['Logistic Regression', 'KNN (k=5)']:
                model.fit(X_train_scaled, y_train)
                preds = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

            scores = [f'{(func(y_test, preds)*100):.2f}%' for func in metric_funcs]
            results.append([name] + scores)

    else:  # регрессия
        models = {
            'Linear Regression': LinearRegression(),
            'KNN (k=5)': KNeighborsRegressor(n_neighbors=5),
            'Random Forest (100)': RandomForestRegressor(n_estimators=100, random_state=random_state),
        }
        if CatBoostRegressor is not None:
            models['CatBoost'] = CatBoostRegressor(iterations=100, verbose=0, random_state=random_state)
        if XGBRegressor is not None:
            models['XGBoost'] = XGBRegressor(n_estimators=100, random_state=random_state)
        if LGBMRegressor is not None:
            models['LightGBM'] = LGBMRegressor(n_estimators=100, random_state=random_state)

        metric_names = ['RMSE', 'R²']
        metric_funcs = [lambda y, p: np.sqrt(mean_squared_error(y, p)), r2_score]

        for name, model in models.items():
            if name in ['Linear Regression', 'KNN (k=5)']:
                model.fit(X_train_scaled, y_train)
                preds = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

            scores = [f'{func(y_test, preds):.4f}' for func in metric_funcs]
            results.append([name] + scores)

    # ----- АНСАМБЛЕВЫЕ МЕТОДЫ (бэггинг, стекинг, голосование) -----
    # Бэггинг на основе дерева решений
    if problem_type == 'classification':
        base_estimator = RandomForestClassifier(n_estimators=50, random_state=random_state)
        bagging = BaggingClassifier(estimator=base_estimator, n_estimators=10, random_state=random_state)
        # Стекинг: используем несколько базовых моделей
        estimators = [
            ('rf', RandomForestClassifier(n_estimators=50, random_state=random_state)),
            ('knn', KNeighborsClassifier(n_neighbors=5)),
            ('lr', LogisticRegression(max_iter=1000, random_state=random_state))
        ]
        stacking = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
        # Голосование
        voting = VotingClassifier(estimators=estimators, voting='soft')

        ensemble_models = [('Bagging (RF)', bagging),
                           ('Stacking (RF+KNN+LR)', stacking),
                           ('Voting (RF+KNN+LR)', voting)]
    else:
        base_estimator = RandomForestRegressor(n_estimators=50, random_state=random_state)
        bagging = BaggingRegressor(estimator=base_estimator, n_estimators=10, random_state=random_state)
        estimators = [
            ('rf', RandomForestRegressor(n_estimators=50, random_state=random_state)),
            ('knn', KNeighborsRegressor(n_neighbors=5)),
            ('lr', LinearRegression())
        ]
        stacking = StackingRegressor(estimators=estimators, final_estimator=LinearRegression())
        voting = VotingRegressor(estimators=estimators)

        ensemble_models = [('Bagging (RF)', bagging),
                           ('Stacking (RF+KNN+LR)', stacking),
                           ('Voting (RF+KNN+LR)', voting)]

    for name, model in ensemble_models:
        # Для ансамблей, содержащих KNN/линейные, используем scaled
        if any(x in name for x in ['KNN', 'LR', 'Linear']):
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        scores = [f'{(func(y_test, preds)*100):.2f}%' if problem_type=='classification' else f'{func(y_test, preds):.4f}' 
                  for func in metric_funcs]
        results.append([name] + scores)

    # Вывод результатов
    df_results = pd.DataFrame(results, columns=['Model'] + metric_names)
    print("\n" + "="*80)
    print(f"РЕЗУЛЬТАТЫ БАЗОВЫХ МОДЕЛЕЙ И АНСАМБЛЕЙ ({problem_type})")
    print(df_results.to_string(index=False))
    return df_results


# Пример использования (раскомментируйте при необходимости):
# if __name__ == "__main__":
#     # Загрузка данных
#     df = pd.read_csv('your_data.csv')
#     X = df.drop('target', axis=1)
#     y = df['target']
#     # Если целевая переменная текстовая — кодируем
#     if y.dtype == 'object':
#         le = LabelEncoder()
#         y = le.fit_transform(y)
#     run_baseline_models(X, y, problem_type='classification')
