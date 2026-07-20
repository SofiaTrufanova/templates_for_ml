"""
prediction_analysis.py — Анализ предсказаний модели на изображениях.
Включает:
- гистограмму уверенности
- матрицу ошибок
- отображение ошибочных примеров
- анализ вероятностей по классам
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

def get_all_predictions(model, dataloader, device, label_encoder=None):
    """
    Возвращает истинные метки, предсказанные метки и вероятности для всего даталоадера.
    """
    model.eval()
    all_true = []
    all_pred = []
    all_probs = []
    with torch.no_grad():
        for x_batch, y_batch in tqdm(dataloader, desc="Collecting predictions"):
            x_batch = x_batch.to(device)
            logits = model(x_batch)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            all_true.extend(y_batch.cpu().numpy())
            all_pred.extend(preds)
            all_probs.extend(probs)
    return np.array(all_true), np.array(all_pred), np.array(all_probs)

def plot_confidence_histogram(all_probs, all_pred, all_true, bins=20):
    """
    Гистограмма уверенности модели (максимальная вероятность для каждого предсказания).
    """
    confidences = np.max(all_probs, axis=1)
    correct = (all_pred == all_true)
    plt.figure(figsize=(10, 6))
    plt.hist(confidences[correct], bins=bins, alpha=0.7, label='Correct', color='green')
    plt.hist(confidences[~correct], bins=bins, alpha=0.7, label='Incorrect', color='red')
    plt.xlabel('Confidence')
    plt.ylabel('Frequency')
    plt.title('Confidence Histogram')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_confusion_matrix(all_true, all_pred, label_encoder=None, normalize=True, figsize=(12, 10)):
    """
    Матрица ошибок (confusion matrix) с отображением меток классов.
    """
    cm = confusion_matrix(all_true, all_pred)
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=figsize)
    if label_encoder is not None:
        class_names = label_encoder.classes_
    else:
        class_names = [str(i) for i in range(cm.shape[0])]
    
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', 
                xticklabels=class_names, yticklabels=class_names,
                cmap='Blues', square=True)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

def show_misclassified(dataset, model, label_encoder, device, n=10, figsize=(15, 8)):
    """
    Показывает n случайных ошибочных примеров с истинной и предсказанной метками.
    """
    model.eval()
    # Собираем ошибочные индексы
    misclassified = []
    for idx in range(len(dataset)):
        img, true_label = dataset[idx]
        with torch.no_grad():
            img_tensor = img.unsqueeze(0).to(device)
            logits = model(img_tensor)
            pred = torch.argmax(logits, dim=1).cpu().item()
        if pred != true_label:
            misclassified.append((idx, true_label, pred))
        if len(misclassified) >= n * 3:  # набираем с запасом
            break
    # Выбираем случайные n из них
    if len(misclassified) == 0:
        print("Нет ошибочных примеров!")
        return
    selected = np.random.choice(len(misclassified), size=min(n, len(misclassified)), replace=False)
    selected = [misclassified[i] for i in selected]
    
    rows = (len(selected) + 4) // 5
    fig, axes = plt.subplots(rows, 5, figsize=figsize)
    axes = axes.flatten()
    for i, (idx, true_label, pred_label) in enumerate(selected):
        img, _ = dataset[idx]
        if label_encoder is not None:
            true_text = label_encoder.inverse_transform([true_label])[0]
            pred_text = label_encoder.inverse_transform([pred_label])[0]
        else:
            true_text = str(true_label)
            pred_text = str(pred_label)
        imshow_tensor(img, ax=axes[i])
        axes[i].set_title(f"True: {true_text}\nPred: {pred_text}", color='red')
    # Скрываем лишние оси
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    plt.show()

# Чтобы использовать imshow_tensor из eda.py, импортируем её
# from eda import imshow_tensor  # если eda.py в том же каталоге
