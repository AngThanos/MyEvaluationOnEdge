from pathlib import Path

from numpy import ndarray
import pandas as pd
import torch
import torch.nn as nn


class EarlyStopping:
    def __init__(
        self,
        dataset_name: str,
        model_name: str,
        fold: int,
        patience=10,
        delta=0,
        save_each_fold=False,
    ):
        self.dataset_name = dataset_name
        self.model_name = model_name

        self.fold = fold
        self.patience = patience
        self.delta = delta
        self.counter = 0

        self.best_loss = None
        self.best_acc = None
        self.best_precision = None
        self.best_recall = None
        self.best_f1 = None
        self.best_epoch = None
        self.report = None
        self.report_dict = None
        self.conf_matrix = None

        self.stop = False
        self.save_each_fold = save_each_fold

        self.checkpoint = Path(
            f"src/checkpoints/{self.model_name}_{self.dataset_name}_fold{self.fold}.pt"
        )
        self.report_txt = Path(
            f"src/checkpoints/{self.model_name}_{self.dataset_name}_fold{self.fold}_classification_report.txt"
        )
        self.report_csv = Path(
            f"src/checkpoints/{self.model_name}_{self.dataset_name}_fold{self.fold}_classification_report.csv"
        )
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    def save_report_files(self):
        if self.report is not None:
            self.report_txt.write_text(self.report, encoding="utf-8")

        if self.report_dict is None:
            return

        rows = []
        for class_name, metrics in self.report_dict.items():
            if class_name == "accuracy":
                rows.append(
                    {
                        "row_type": "aggregate",
                        "label": class_name,
                        "precision": None,
                        "recall": None,
                        "f1_score": None,
                        "support": None,
                        "accuracy": 100.0 * metrics,
                    }
                )
                continue

            row_type = "aggregate" if class_name.endswith("avg") else "class"
            rows.append(
                {
                    "row_type": row_type,
                    "label": class_name,
                    "precision": 100.0 * metrics["precision"],
                    "recall": 100.0 * metrics["recall"],
                    "f1_score": 100.0 * metrics["f1-score"],
                    "support": metrics["support"],
                    "accuracy": None,
                }
            )

        pd.DataFrame(rows).to_csv(self.report_csv, index=False)

    def save_checkpoint(self, model, optimizer=None, scheduler=None, scaler=None):
        if self.save_each_fold:
            self.save_report_files()
            torch.save(
                {
                    "dataset": self.dataset_name,
                    "model_name": self.model_name,
                    "fold": self.fold,
                    "model_state_dict": model.state_dict(),
                    "checkpoint_path": str(self.checkpoint),
                    "best_loss": self.best_loss,
                    "best_acc": self.best_acc,
                    "best_precision": self.best_precision,
                    "best_recall": self.best_recall,
                    "best_f1": self.best_f1,
                    "best_epoch": self.best_epoch,
                    "report": self.report,
                    "report_dict": self.report_dict,
                    "report_txt_path": str(self.report_txt),
                    "report_csv_path": str(self.report_csv),
                    "conf_matrix": self.conf_matrix,
                    "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                },
                self.checkpoint,
            )

    def save_metrics(
        self,
        valid_loss: float,
        valid_acc: float,
        valid_precision: float,
        valid_recall: float,
        valid_f1: float,
        epoch: int,
        report: str,
        report_dict: dict,
        conf_matrix: ndarray,
    ):
        self.best_loss = valid_loss
        self.best_acc = valid_acc
        self.best_precision = valid_precision
        self.best_recall = valid_recall
        self.best_f1 = valid_f1
        self.best_epoch = epoch
        self.report = report
        self.report_dict = report_dict
        self.conf_matrix = conf_matrix

    def is_improvement(self, valid_loss: float, valid_acc: float):
        if self.best_loss is None:
            return True

        if valid_loss < self.best_loss - self.delta:
            return True

        if abs(valid_loss - self.best_loss) <= self.delta and (
            self.best_acc is None or valid_acc > self.best_acc
        ):
            return True

        return False

    def check(
        self,
        valid_loss: float,
        valid_acc: float,
        valid_precision: float,
        valid_recall: float,
        valid_f1: float,
        epoch: int,
        model: nn.Module,
        optimizer,
        scheduler,
        scaler,
        report: str,
        report_dict: dict,
        conf_matrix: ndarray,
    ):
        if self.is_improvement(valid_loss, valid_acc):
            self.save_metrics(
                valid_loss,
                valid_acc,
                valid_precision,
                valid_recall,
                valid_f1,
                epoch,
                report,
                report_dict,
                conf_matrix,
            )
            self.save_checkpoint(model, optimizer, scheduler, scaler)
            self.counter = 0
            return

        self.counter += 1
        print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
        print(f"Best loss of fold {self.fold} is: {self.best_loss}")
        print(f"Best accuracy of fold {self.fold} is: {self.best_acc}")
        print(f"Best precision of fold {self.fold} is: {self.best_precision}")
        print(f"Best recall of fold {self.fold} is: {self.best_recall}")
        print(f"Best F1 of fold {self.fold} is: {self.best_f1}")

        if self.counter >= self.patience:
            self.stop = True
