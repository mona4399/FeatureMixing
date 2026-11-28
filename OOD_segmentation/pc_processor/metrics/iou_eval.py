#!/usr/bin/env python3

# This file is covered by the LICENSE file in the root of this project.

import numpy as np
import torch
from sklearn import metrics

def auc_and_fpr_recall(conf, label, tpr_th):
    # following convention in ML we treat OOD as positive
    ood_indicator = np.zeros_like(label)
    ood_indicator[label == -1] = 1

    # in the postprocessor we assume ID samples will have larger
    # "conf" values than OOD samples
    # therefore here we need to negate the "conf" values
    fpr_list, tpr_list, thresholds = metrics.roc_curve(ood_indicator, -conf)
    fpr = fpr_list[np.argmax(tpr_list >= tpr_th)]

    precision_in, recall_in, thresholds_in \
        = metrics.precision_recall_curve(1 - ood_indicator, conf)

    precision_out, recall_out, thresholds_out \
        = metrics.precision_recall_curve(ood_indicator, -conf)

    auroc = metrics.auc(fpr_list, tpr_list)
    aupr_in = metrics.auc(recall_in, precision_in)
    aupr_out = metrics.auc(recall_out, precision_out)

    return auroc, aupr_in, aupr_out, fpr

def compute_all_metrics(conf, label):
    np.set_printoptions(precision=3)
    recall = 0.95
    auroc, aupr_in, aupr_out, fpr = auc_and_fpr_recall(conf, label, recall)

    results = [fpr, auroc, aupr_in, aupr_out]

    return results

class IOUEval:
    def __init__(self, n_classes, device=torch.device("cpu"), dataset='SemanticKitti', ignore=None, is_distributed=False):
        self.n_classes = n_classes
        self.device = torch.device("cpu")
        # if ignore is larger than n_classes, consider no ignoreIndex
        self.unknown_class = ignore[1:]
        print("unknown_class: ", self.unknown_class)
        self.ignore = torch.tensor(ignore).long()
        self.include = torch.tensor(
            [n for n in range(self.n_classes) if n not in self.ignore]).long()
        print("[IOU EVAL] IGNORE: ", self.ignore)
        print("[IOU EVAL] INCLUDE: ", self.include)
        self.is_distributed = is_distributed
        self.ood_conf = np.array([])
        self.ood_label = np.array([])
        self.dataset = dataset
        self.reset()

    def num_classes(self):
        return self.n_classes

    def reset(self):
        if self.dataset == 'SemanticKitti':
            self.conf_matrix = torch.zeros(
                (self.n_classes, self.n_classes), device=self.device).long()
        else:
            self.conf_matrix = torch.zeros(
                (self.n_classes+1, self.n_classes+1), device=self.device).long()
        self.ones = None
        self.last_scan_size = None  # for when variable scan size is used
        self.ood_conf = np.array([])
        self.ood_label = np.array([])

    def addBatch(self, x, y):  # x=preds, y=targets, c=conf
        # if numpy, pass to pytorch
        # to tensor
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(np.array(x)).long().to(self.device)
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(np.array(y)).long().to(self.device)

        # sizes should be "batch_size x H x W"
        x_row = x.reshape(-1)  # de-batchify
        y_row = y.reshape(-1)  # de-batchify

        # idxs are labels and predictions
        idxs = torch.stack([x_row, y_row], dim=0)

        # ones is what I want to add to conf when I
        if self.ones is None or self.last_scan_size != idxs.shape[-1]:
            self.ones = torch.ones((idxs.shape[-1]), device=self.device).long()
            self.last_scan_size = idxs.shape[-1]

        # make confusion matrix (cols = gt, rows = pred)
        self.conf_matrix = self.conf_matrix.index_put_(
            tuple(idxs), self.ones, accumulate=True)

    def addBatchEval(self, x, y, c):  # x=preds, y=targets, c=conf
        # if numpy, pass to pytorch
        # to tensor
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(np.array(x)).long().to(self.device)
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(np.array(y)).long().to(self.device)
        if isinstance(c, np.ndarray):
            c = torch.from_numpy(np.array(c)).to(self.device)

        # sizes should be "batch_size x H x W"
        x_row = x.reshape(-1)  # de-batchify
        y_row = y.reshape(-1)  # de-batchify

        # idxs are labels and predictions
        idxs = torch.stack([x_row, y_row], dim=0)

        # ones is what I want to add to conf when I
        if self.ones is None or self.last_scan_size != idxs.shape[-1]:
            self.ones = torch.ones((idxs.shape[-1]), device=self.device).long()
            self.last_scan_size = idxs.shape[-1]

        # make confusion matrix (cols = gt, rows = pred)
        self.conf_matrix = self.conf_matrix.index_put_(
            tuple(idxs), self.ones, accumulate=True)

        # save ood pred
        conf = c.reshape(-1)  # de-batchify
        mask = y_row != 0
        conf = conf[mask]
        label = y_row[mask]

        for unknown_cls in self.unknown_class:
            label[label == unknown_cls] = -1
        # label[label == 5] = -1
        self.ood_conf = np.append(self.ood_conf, conf.detach().cpu().numpy())
        self.ood_label = np.append(self.ood_label, label.detach().cpu().numpy())

    def getOOD(self):
        ood_metrics = compute_all_metrics(self.ood_conf, self.ood_label)
        return ood_metrics[0], ood_metrics[1], ood_metrics[2], ood_metrics[3]  # fpr, auroc, aupr_in, aupr_out

    def getStats(self):
        # remove fp and fn from confusion on the ignore classes cols and rows
        conf = self.conf_matrix.clone().double()
        if self.is_distributed:
            conf = conf.cuda()
            torch.distributed.barrier()
            torch.distributed.all_reduce(conf)
            conf = conf.to(self.conf_matrix)
        conf[self.ignore] = 0
        conf[:, self.ignore] = 0

        # get the clean stats
        tp = conf.diag()
        fp = conf.sum(dim=1) - tp
        fn = conf.sum(dim=0) - tp
        return tp, fp, fn

    def getIoU(self):
        tp, fp, fn = self.getStats()
        intersection = tp
        union = tp + fp + fn + 1e-15
        iou = intersection / union
        iou_mean = (intersection[self.include] / union[self.include]).mean()
        return iou_mean, iou  # returns "iou mean", "iou per class" ALL CLASSES

    def getacc(self):
        print("getacc() will be deprecated, please use getAcc INSTEAD")
        tp, fp, fn = self.getStats()
        total_tp = tp.sum()
        total = tp[self.include].sum() + fp[self.include].sum() + 1e-15
        acc_mean = total_tp / total
        return acc_mean  # returns "acc mean"

    def getAcc(self):
        tp, fp, fn = self.getStats()
        total = tp+ fp + 1e-15
        acc = tp / total 
        acc_mean = acc[self.include].mean()
        return acc_mean, acc
    
    def getRecall(self):
        tp, fp, fn = self.getStats()
        total = tp + fn + 1e-15
        recall = tp / total
        recall_mean = recall[self.include].mean()
        return recall_mean, recall
