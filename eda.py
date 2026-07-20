"""
eda.py — Разведочный анализ табличных данных
Содержит функции для быстрого получения информации о датасете:
- размер, типы колонок
- пропуски
- основные статистики
- распределение целевой переменной
- корреляционная матрица
- визуализация (гистограммы, boxplot, pairplot)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties
from typing import Optional, Callable, List


# ---------- ВСПОМОГАТЕЛЬНАЯ ФУНКЦИЯ ДЛЯ ОТОБРАЖЕНИЯ ТЕНЗОРА ----------
def imshow_tensor(tensor, title=None, ax=None):
    """
    Отображает тензор изображения (C, H, W) с нормализацией.
    Предполагается, что тензор нормализован средним и std ImageNet.
    """
    if ax is None:
        ax = plt.gca()
    # Делаем копию на CPU и меняем порядок осей
    img = tensor.cpu().numpy().transpose((1, 2, 0))
    # Обратная нормализация (средние и std ImageNet)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    img = np.clip(img, 0, 1)
    ax.imshow(img)
    if title:
        ax.set_title(title)
    ax.axis('off')

# ---------- ФУНКЦИИ ДЛЯ ПРОСМОТРА ДАННЫХ ----------
def show_random_images(dataset, label_encoder=None, n_rows=3, n_cols=5, figsize=(20, 12)):
    """
    Показывает случайные изображения из датасета с подписями классов.
    dataset: объект Dataset PyTorch, возвращающий (image, label)
    label_encoder: объект с методом inverse_transform (например, LabelEncoder)
    n_rows, n_cols: размер сетки
    """
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    for ax in axes.flatten():
        idx = np.random.randint(0, len(dataset))
        img, label = dataset[idx]
        # Получаем текстовую метку
        if label_encoder is not None:
            label_text = label_encoder.inverse_transform([label])[0]
        else:
            label_text = str(label)
        imshow_tensor(img, title=label_text, ax=ax)
    plt.tight_layout()
    plt.show()

def show_predictions(dataset, model, label_encoder, device, n_rows=3, n_cols=5, figsize=(20, 12)):
    """
    Показывает случайные изображения с предсказаниями модели и вероятностями.
    """
    model.eval()
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    for ax in axes.flatten():
        idx = np.random.randint(0, len(dataset))
        img, true_label = dataset[idx]
        # Получаем предсказание
        with torch.no_grad():
            img_tensor = img.unsqueeze(0).to(device)
            logits = model(img_tensor)
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
            pred_class = np.argmax(probs)
            confidence = probs[pred_class] * 100

        # Текстовые метки
        if label_encoder is not None:
            true_text = label_encoder.inverse_transform([true_label])[0]
            pred_text = label_encoder.inverse_transform([pred_class])[0]
        else:
            true_text = str(true_label)
            pred_text = str(pred_class)

        # Отображение изображения
        imshow_tensor(img, ax=ax)
        # Подпись с предсказанием и вероятностью
        ax.add_patch(patches.Rectangle((2, 2), 100, 30, color='white', alpha=0.8))
        ax.text(5, 10, f"Pred: {pred_text} ({confidence:.1f}%)", 
                fontsize=9, color='black', weight='bold')
        ax.add_patch(patches.Rectangle((2, 30), 100, 20, color='white', alpha=0.8))
        ax.text(5, 38, f"True: {true_text}", fontsize=9, color='black')
    plt.tight_layout()
    plt.show()

def quick_eda(df: pd.DataFrame, target_col: Optional[str] = None, figsize=(15, 10)):
    """
    Выполняет базовый анализ датафрейма.
    df: pandas DataFrame
    target_col: имя целевой переменной (если есть)
    """
    print("="*80)
    print("1. РАЗМЕР ДАННЫХ")
    print(f"Количество строк: {df.shape[0]}, количество столбцов: {df.shape[1]}")
    print("\n")

    print("2. ТИПЫ ДАННЫХ И ПРОПУСКИ")
    print(df.dtypes.to_frame('dtype').join(df.isnull().sum().to_frame('nulls')))
    print("\n")

    print("3. СТАТИСТИЧЕСКОЕ ОПИСАНИЕ ЧИСЛОВЫХ ПРИЗНАКОВ")
    display(df.describe())
    print("\n")

    if target_col:
        print("4. ЦЕЛЕВАЯ ПЕРЕМЕННАЯ")
        if df[target_col].dtype == 'object' or df[target_col].dtype.name == 'category':
            print("Распределение категорий:")
            print(df[target_col].value_counts())
            print("\n")
        else:
            print(f"Статистика целевой переменной:")
            print(df[target_col].describe())
            print("\n")

    print("5. КОРРЕЛЯЦИЯ (для числовых признаков)")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr()
        if target_col in corr.columns:
            print("Корреляция признаков с целевой переменной:")
            print(corr[target_col].sort_values(ascending=False))
        # тепловая карта
        plt.figure(figsize=figsize)
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=True)
        plt.title('Корреляционная матрица')
        plt.show()
    else:
        print("Недостаточно числовых признаков для построения корреляционной матрицы.")

    print("\n6. ВИЗУАЛИЗАЦИЯ РАСПРЕДЕЛЕНИЙ")
    # гистограммы для числовых признаков
    if len(numeric_cols) > 0:
        df[numeric_cols].hist(bins=20, figsize=figsize)
        plt.suptitle('Гистограммы числовых признаков')
        plt.show()

    # boxplot для числовых признаков (выбросы)
    if len(numeric_cols) > 0 and len(numeric_cols) <= 10:
        plt.figure(figsize=(12, 6))
        df[numeric_cols].boxplot()
        plt.title('Boxplot числовых признаков')
        plt.show()

    # если целевая переменная категориальная — график распределения
    if target_col and (df[target_col].dtype == 'object' or df[target_col].dtype.name == 'category'):
        plt.figure(figsize=(8, 5))
        df[target_col].value_counts().plot(kind='bar')
        plt.title('Распределение целевой переменной')
        plt.xlabel(target_col)
        plt.ylabel('Частота')
        plt.show()

    # Pairplot (только для небольшого числа признаков)
    if len(numeric_cols) <= 6 and target_col:
        sns.pairplot(df[numeric_cols + [target_col]], hue=target_col, diag_kind='kde')
        plt.show()
    elif len(numeric_cols) <= 6:
        sns.pairplot(df[numeric_cols])
        plt.show()


def detect_outliers_iqr(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Возвращает DataFrame с количеством выбросов для указанных колонок (по методу IQR).
    """
    outlier_counts = {}
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        outlier_counts[col] = outliers
    return pd.DataFrame.from_dict(outlier_counts, orient='index', columns=['outliers'])


# Пример использования (раскомментируйте при необходимости):
# if __name__ == "__main__":
#     df = pd.read_csv('your_data.csv')
#     quick_eda(df, target_col='target')
