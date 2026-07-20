import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from typing import Dict, Optional, Callable, Tuple
import os


class Trainer:
    """
    Универсальный класс для обучения моделей PyTorch.
    Поддерживает:
    - обучение и валидацию
    - сохранение лучшей модели по метрике
    - раннюю остановку
    - прогресс-бары
    - логирование в TensorBoard (опционально)
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader] = None,
        optimizer: torch.optim.Optimizer = None,
        criterion: nn.Module = None,
        metrics: Callable = None,  # сигнатура: (y_pred, y_test) -> float
        device: torch.device = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        early_stopping_patience: Optional[int] = None,
        save_best: bool = True,
        checkpoint_dir: str = "checkpoints",
        use_tensorboard: bool = False,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.metrics = metrics
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scheduler = scheduler
        self.early_stopping_patience = early_stopping_patience
        self.save_best = save_best
        self.checkpoint_dir = checkpoint_dir
        self.use_tensorboard = use_tensorboard

        # История метрик
        self.history = {
            'train_loss': [],
            'train_metric': [],
            'val_loss': [],
            'val_metric': [],
        }

        # Лучшая метрика и счётчик early stopping
        self.best_val_metric = -float('inf') if metrics else float('inf')
        self.best_epoch = -1
        self.early_stop_counter = 0

        # Создаём папку для чекпоинтов
        if self.save_best and not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)

        # TensorBoard
        if self.use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter()

    def _train_one_epoch(self) -> Tuple[float, float]:
        """Обучение на одной эпохе. Возвращает среднюю потерю и метрику."""
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        metric_values = []

        loop = tqdm(self.train_loader, desc="Training", leave=False)
        for x_batch, y_batch in loop:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            batch_size = x_batch.size(0)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(x_batch)
            loss = self.criterion(outputs, y_batch)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Статистика
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            # Метрика (если задана)
            if self.metrics is not None:
                preds = outputs.argmax(dim=-1).cpu().numpy()
                y_true = y_batch.cpu().numpy()
                metric_value = self.metrics(preds, y_true)
                metric_values.append(metric_value)

            loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        avg_metric = np.mean(metric_values) if metric_values else 0.0
        return avg_loss, avg_metric

    @torch.no_grad()
    def _eval_one_epoch(self, loader: torch.utils.data.DataLoader, desc: str = "Validation") -> Tuple[float, float]:
        """Оценка модели на даталоадере. Возвращает среднюю потерю и метрику."""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        metric_values = []

        loop = tqdm(loader, desc=desc, leave=False)
        for x_batch, y_batch in loop:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            batch_size = x_batch.size(0)

            outputs = self.model(x_batch)
            loss = self.criterion(outputs, y_batch)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            if self.metrics is not None:
                preds = outputs.argmax(dim=-1).cpu().numpy()
                y_true = y_batch.cpu().numpy()
                metric_value = self.metrics(preds, y_true)
                metric_values.append(metric_value)

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        avg_metric = np.mean(metric_values) if metric_values else 0.0
        return avg_loss, avg_metric

    def fit(self, epochs: int, log_interval: int = 1):
        """Запускает процесс обучения на заданное число эпох."""
        for epoch in range(1, epochs + 1):
            # Обучение
            train_loss, train_metric = self._train_one_epoch()
            self.history['train_loss'].append(train_loss)
            self.history['train_metric'].append(train_metric)

            # Валидация (если есть)
            val_loss, val_metric = None, None
            if self.val_loader is not None:
                val_loss, val_metric = self._eval_one_epoch(self.val_loader, desc="Validation")
                self.history['val_loss'].append(val_loss)
                self.history['val_metric'].append(val_metric)

            # Шаг планировщика (если есть)
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    # ReduceLROnPlateau требует значение потерь
                    metric_to_use = val_loss if val_loss is not None else train_loss
                    self.scheduler.step(metric_to_use)
                else:
                    self.scheduler.step()

            # TensorBoard логирование
            if self.use_tensorboard:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Metric/train', train_metric, epoch)
                if self.val_loader is not None:
                    self.writer.add_scalar('Loss/val', val_loss, epoch)
                    self.writer.add_scalar('Metric/val', val_metric, epoch)

            # Вывод информации
            if epoch % log_interval == 0:
                log_msg = f"Epoch {epoch}/{epochs} - Train Loss: {train_loss:.4f}, Train Metric: {train_metric:.4f}"
                if self.val_loader is not None:
                    log_msg += f", Val Loss: {val_loss:.4f}, Val Metric: {val_metric:.4f}"
                print(log_msg)

            # Сохранение лучшей модели и Early Stopping
            if self.save_best and self.val_loader is not None:
                if self.metrics is not None:
                    # Сохраняем по максимуму метрики
                    if val_metric > self.best_val_metric:
                        self.best_val_metric = val_metric
                        self.best_epoch = epoch
                        self._save_checkpoint(epoch, val_metric)
                        self.early_stop_counter = 0
                    else:
                        self.early_stop_counter += 1
                else:
                    # Если метрика не задана, используем loss (чем меньше, тем лучше)
                    if val_loss < self.best_val_metric:
                        self.best_val_metric = val_loss
                        self.best_epoch = epoch
                        self._save_checkpoint(epoch, val_loss)
                        self.early_stop_counter = 0
                    else:
                        self.early_stop_counter += 1

                # Early Stopping
                if self.early_stopping_patience is not None and self.early_stop_counter >= self.early_stopping_patience:
                    print(f"Early stopping triggered at epoch {epoch}")
                    break

        if self.use_tensorboard:
            self.writer.close()

        print(f"Training finished. Best model from epoch {self.best_epoch} with val metric {self.best_val_metric:.4f}")
        return self.history

    def _save_checkpoint(self, epoch: int, metric: float):
        """Сохраняет чекпоинт модели."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metric': metric,
            'history': self.history,
        }
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        path = os.path.join(self.checkpoint_dir, f"best_model_epoch_{epoch}.pth")
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")

    def load_best_model(self):
        """Загружает лучшую сохранённую модель."""
        if self.best_epoch == -1:
            print("No best model saved yet.")
            return
        best_path = os.path.join(self.checkpoint_dir, f"best_model_epoch_{self.best_epoch}.pth")
        if os.path.exists(best_path):
            checkpoint = torch.load(best_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best model from {best_path}")
        else:
            print(f"Checkpoint {best_path} not found.")
