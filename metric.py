# metric.py
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def accuracy(pred, true):
    """Accuracy для многоклассовой классификации."""
    return accuracy_score(true, pred)

def f1(pred, true, average='weighted'):
    """F1-мера. По умолчанию weighted (учитывает дисбаланс классов)."""
    return f1_score(true, pred, average=average)

def precision(pred, true, average='weighted'):
    """Precision."""
    return precision_score(true, pred, average=average)

def recall(pred, true, average='weighted'):
    """Recall."""
    return recall_score(true, pred, average=average)

# Можно добавить и другие метрики, например, для мультилейбла