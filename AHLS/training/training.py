from ..utils import accuracy, TotalMeter, count_params, isfloat
from functools import cached_property
from scipy.stats import entropy as stats_entropy
import torch
import numpy as np
from pathlib import Path
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support, classification_report
from ..utils import continus_mixup_data
import wandb
from omegaconf import DictConfig
from typing import List
import torch.utils.data as utils
from ..components import LRScheduler
import logging
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import datetime


def plot_tsne(features, labels, predictions, save_dir="T-SNE/AHLS", dataset_name="test"):

    uid = datetime.datetime.now().strftime("%m-%d-%H-%M-%S")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)


    np.savez(save_dir / f"{uid}_{dataset_name}_tsne_data.npz",
             features=features, labels=labels, predictions=predictions)


    perplexity = min(30, len(features) - 1)
    features_2d = TSNE(n_components=2, random_state=42, perplexity=perplexity, n_iter=1000).fit_transform(features)


    np.savez(save_dir / f"{uid}_{dataset_name}_tsne_result.npz",
             features_2d=features_2d, labels=labels, predictions=predictions)


    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    unique_labels = np.unique(labels)


    for label in unique_labels:
        mask = labels == label
        axes[0].scatter(features_2d[mask, 0], features_2d[mask, 1],
                      c=[colors[int(label)]], label=f'Class {int(label)}', alpha=0.6, s=50)
    axes[0].set_title(f't-SNE (True Labels)\nAHLS - {dataset_name}')
    axes[0].legend()

    for label in unique_labels:
        mask = predictions == label
        axes[1].scatter(features_2d[mask, 0], features_2d[mask, 1],
                      c=[colors[int(label)]], label=f'Class {int(label)}', alpha=0.6, s=50)
    axes[1].set_title(f't-SNE (Predicted Labels)\nAHLS - {dataset_name}')
    axes[1].legend()

    plt.tight_layout()
    pdf_path = save_dir / f"{uid}_{dataset_name}_tsne.pdf"
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"t-SNE saved to {save_dir}")
    print(f"t-SNE file: {pdf_path.name}")


    cm = confusion_matrix(labels, predictions)


    cm_data_path = save_dir / f"{uid}_{dataset_name}_confusion_matrix.npz"
    np.savez(cm_data_path, confusion_matrix=cm, labels=labels, predictions=predictions)


    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=[f'Class {i}' for i in range(cm.shape[0])],
               yticklabels=[f'Class {i}' for i in range(cm.shape[1])],
               ax=ax, cbar_kws={'label': 'Count'})
    ax.set_title(f'Confusion Matrix\nAHLS - {dataset_name}', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

    cm_pdf_path = save_dir / f"{uid}_{dataset_name}_confusion_matrix.pdf"
    plt.savefig(cm_pdf_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_dir}")
    print(f"Confusion matrix file: {cm_pdf_path.name}")


class Train:

    def __init__(self, cfg: DictConfig,
                 model: torch.nn.Module,
                 optimizers: List[torch.optim.Optimizer],
                 lr_schedulers: List[LRScheduler],
                 dataloaders: List[utils.DataLoader],
                 logger: logging.Logger,subject_id_test:torch.tensor,subject_id_val:torch.tensor,
                 final_pearson: torch.tensor = None) -> None:

        self.config = cfg
        self.logger = logger
        self.model = model
        self.logger.info(f'#model params: {count_params(self.model)}')
        self.logger.info(f'#dataset: {cfg.dataset.node_sz}')
        self.subject_id_test = subject_id_test
        self.subject_id_val = subject_id_val
        self.final_pearson = final_pearson
        self.train_dataloader, self.val_dataloader, self.test_dataloader = dataloaders
        self.epochs = cfg.training.epochs
        self.total_steps = cfg.total_steps
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        self.loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')  # Changed from 'sum' to 'mean' for better gradient scaling
        self.save_path = Path(cfg.log_path) / cfg.unique_id
        self.save_learnable_graph = cfg.save_learnable_graph

        self.init_meters()

    def init_meters(self):
        self.train_loss, self.val_loss,\
            self.test_loss, self.train_accuracy,\
            self.val_accuracy, self.test_accuracy = [
                TotalMeter() for _ in range(6)]

    def reset_meters(self):
        for meter in [self.train_accuracy, self.val_accuracy,
                      self.test_accuracy, self.train_loss,
                      self.val_loss, self.test_loss]:
            meter.reset()

    def train_per_epoch(self, optimizer, lr_scheduler):
        self.model.train()

        for time_series, node_feature, label in self.train_dataloader:
            label = label.float()
            self.current_step += 1

            lr_scheduler.update(optimizer=optimizer, step=self.current_step)

            time_series, node_feature, label = time_series.cuda(), node_feature.cuda(), label.cuda()

            if self.config.preprocess.continus:
                time_series, node_feature, label = continus_mixup_data(
                    time_series, node_feature, y=label)
            predict, mask, mask_logits = self.model(time_series, node_feature)
            degrees = torch.sum(mask, dim=0)  # 形状为 [n_nodes]
            squared_errors = (degrees - 1) ** 2
            mse_sum = torch.sqrt(torch.sum(squared_errors))

            node_entropy = torch.tensor(self.entropy, dtype=torch.float32, device=node_feature.device)
            min_term = (torch.sigmoid(mask_logits) * node_entropy.unsqueeze(0)).mean()
            beta = self.config.model.get("beta", 0.8)
            alpha = self.config.model.get("alpha", 0.4)

            train_target = torch.argmax(label, dim=1) if label.dim() > 1 and label.size(1) > 1 else label.long().squeeze()
            loss = self.loss_fn(predict, train_target) + alpha * mse_sum + beta * min_term

            self.train_loss.update_with_weight(loss.item(), label.shape[0])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            top1 = accuracy(predict, label[:, 1])[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])
            # wandb.log({"LR": lr_scheduler.lr,
            #            "Iter loss": loss.item()})

    def test_per_epoch(self, dataloader, loss_meter, acc_meter, extract_features=False):
        labels = []
        result = []
        all_features = []  # 用于t-SNE

        self.model.eval()

        for time_series, node_feature, label in dataloader:
            time_series, node_feature, label = time_series.cuda(), node_feature.cuda(), label.cuda()
            output, mask, _ = self.model(time_series, node_feature)

            label = label.float()

            loss = self.loss_fn(output, label[:, 1].long())
            loss_meter.update_with_weight(
                loss.item(), label.shape[0])
            top1 = accuracy(output, label[:, 1])[0]
            acc_meter.update_with_weight(top1, label.shape[0])
            result += F.softmax(output, dim=1)[:, 1].tolist()
            labels += label[:, 1].tolist()


            if extract_features:
                all_features.append(output.detach().cpu().numpy())

        auc = roc_auc_score(labels, result)
        result, labels = np.array(result), np.array(labels)
        predictions = (result > 0.5).astype(int)
        result[result > 0.5] = 1
        result[result <= 0.5] = 0
        metric = precision_recall_fscore_support(
            labels, result, average='micro')

        report = classification_report(
            labels, result, output_dict=True, zero_division=0)

        recall = [0, 0]
        for k in report:
            if isfloat(k):
                recall[int(float(k))] = report[k]['recall']


        if extract_features:
            return [auc] + list(metric) + recall, np.vstack(all_features), labels.astype(int), predictions
        else:
            return [auc] + list(metric) + recall

    @cached_property
    def entropy(self) -> np.ndarray:
        x = self.final_pearson
        if x is None:
            x = self.train_dataloader.dataset.tensors[1]
        x = x.detach().cpu() if torch.is_tensor(x) else torch.as_tensor(x)
        x = x.permute(1, 0, 2).reshape(x.shape[1], -1).numpy()
        bins = np.linspace(-1.0, 1.0, 100)
        entropies = []
        for x_node in x:
            hist = np.histogram(x_node, bins=bins, density=True)[0]
            entropies.append(stats_entropy(hist))
        return np.asarray(entropies)

    def generate_save_learnable_matrix(self):

        # wandb.log({'heatmap_with_text': wandb.plots.HeatMap(x_labels, y_labels, matrix_values, show_text=False)})
        learable_matrixs = []

        labels = []

        for time_series, node_feature, label in self.test_dataloader:
            label = label.long()
            time_series, node_feature, label = time_series.cuda(), node_feature.cuda(), label.cuda()
            _, learable_matrix, _ = self.model(time_series, node_feature)

            learable_matrixs.append(learable_matrix.cpu().detach().numpy())
            labels += label.tolist()

        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path/"learnable_matrix.npy", {'matrix': np.vstack(
            learable_matrixs), "label": np.array(labels)}, allow_pickle=True)

    def save_result(self, results: torch.Tensor):
        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path/"training_process.npy",
                results, allow_pickle=True)

        torch.save(self.model.state_dict(), self.save_path/"model.pt")

    def train(self):
        training_process = []
        self.current_step = 0
        self.logger.info(f'subject_id_test: {self.subject_id_test}')
        self.logger.info(f'subject_id_val: {self.subject_id_val}')

        last_auc, last_acc, last_spe, last_sen = 0.0, 0.0, 0.0, 0.0
        last_features, last_labels, last_predictions = None, None, None

        for epoch in range(self.epochs):
            self.reset_meters()
            self.train_per_epoch(self.optimizers[0], self.lr_schedulers[0])


            train_result = self.test_per_epoch(self.train_dataloader,
                                             self.train_loss, self.train_accuracy)
            val_result = self.test_per_epoch(self.val_dataloader,
                                             self.val_loss, self.val_accuracy)


            test_result_tuple = self.test_per_epoch(self.test_dataloader,
                                              self.test_loss, self.test_accuracy, extract_features=True)
            test_result, test_features, test_labels, test_predictions = test_result_tuple


            train_auc, train_pre, train_re, train_f1, train_sup, train_spe, train_sen = train_result
            val_auc, val_pre, val_re, val_f1, val_sup, val_spe, val_sen = val_result
            test_auc, test_pre, test_re, test_f1, test_sup, test_spe, test_sen = test_result

            self.logger.info("=" * 100)
            self.logger.info(f"Epoch [{epoch}/{self.epochs}] | LR: {self.lr_schedulers[0].lr:.4f}")
            self.logger.info("-" * 100)
            self.logger.info(f"TRAIN | Loss: {self.train_loss.avg:.3f} | ACC: {self.train_accuracy.avg:.3f}% | "
                           f"AUC: {train_auc:.4f} | PRE: {train_pre:.4f} | RE: {train_re:.4f} | "
                           f"SPE: {train_spe:.4f} | SEN: {train_sen:.4f}")
            self.logger.info(f"VAL   | Loss: {self.val_loss.avg:.3f} | ACC: {self.val_accuracy.avg:.3f}% | "
                           f"AUC: {val_auc:.4f} | PRE: {val_pre:.4f} | RE: {val_re:.4f} | "
                           f"SPE: {val_spe:.4f} | SEN: {val_sen:.4f}")
            self.logger.info(f"TEST  | Loss: {self.test_loss.avg:.3f} | ACC: {self.test_accuracy.avg:.3f}% | "
                           f"AUC: {test_auc:.4f} | PRE: {test_pre:.4f} | RE: {test_re:.4f} | "
                           f"SPE: {test_spe:.4f} | SEN: {test_sen:.4f}")
            self.logger.info("=" * 100)

            wandb.log({
                "Epoch": epoch,
                "Train Loss": self.train_loss.avg,
                "Train Accuracy": self.train_accuracy.avg,
                "Train AUC": train_auc,
                "Train Precision": train_pre,
                "Train Recall": train_re,
                "Train Specificity": train_spe,
                "Train Sensitivity": train_sen,
                "Train F1": train_f1,

                "Val Loss": self.val_loss.avg,
                "Val Accuracy": self.val_accuracy.avg,
                "Val AUC": val_auc,
                "Val Precision": val_pre,
                "Val Recall": val_re,
                "Val Specificity": val_spe,
                "Val Sensitivity": val_sen,
                "Val F1": val_f1,

                "Test Loss": self.test_loss.avg,
                "Test Accuracy": self.test_accuracy.avg,
                "Test AUC": test_auc,
                "Test Precision": test_pre,
                "Test Recall": test_re,
                "Test Specificity": test_spe,
                "Test Sensitivity": test_sen,
                "Test F1": test_f1,

                "LR": self.lr_schedulers[0].lr,
            })

            training_process.append({
                "Epoch": epoch,
                "Train Loss": self.train_loss.avg,
                "Train Accuracy": self.train_accuracy.avg,
                "Train AUC": train_auc,
                "Train Precision": train_pre,
                "Train Recall": train_re,
                "Train Specificity": train_spe,
                "Train Sensitivity": train_sen,
                "Train F1": train_f1,

                "Val Loss": self.val_loss.avg,
                "Val Accuracy": self.val_accuracy.avg,
                "Val AUC": val_auc,
                "Val Precision": val_pre,
                "Val Recall": val_re,
                "Val Specificity": val_spe,
                "Val Sensitivity": val_sen,
                "Val F1": val_f1,

                "Test Loss": self.test_loss.avg,
                "Test Accuracy": self.test_accuracy.avg,
                "Test AUC": test_auc,
                "Test Precision": test_pre,
                "Test Recall": test_re,
                "Test Specificity": test_spe,
                "Test Sensitivity": test_sen,
                "Test F1": test_f1,
            })

            last_auc = test_auc
            last_acc = self.test_accuracy.avg / 100.0
            last_spe = test_spe
            last_sen = test_sen
            last_features, last_labels, last_predictions = test_features, test_labels, test_predictions

        if self.save_learnable_graph:
            self.generate_save_learnable_matrix()
        if last_features is not None:
            plot_tsne(last_features, last_labels, last_predictions, dataset_name=self.config.dataset.name)
        self.save_result(training_process)
        return last_auc, last_acc, last_spe, last_sen
