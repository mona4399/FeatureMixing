# inference and save result to file, report pointwise result

import torch
from option import Option
import argparse
import torch.nn as nn
import datetime
import pc_processor
from pc_processor.checkpoint import Recorder
import numpy as np
import os
import time
import math
from prettytable import PrettyTable
import torch.nn.functional as F


def generalized_entropy(softmax_id_val, gamma=0.1, M=20):
        probs =  softmax_id_val
        probs_sorted = np.sort(probs, axis=1)[:,-M:]
        scores = np.sum(probs_sorted**gamma * (1 - probs_sorted)**(gamma), axis=1)
        return -scores


def compute_ood_score(pred_output, score, n_classes):
    """pred_output: [1, C, H, W] logits of the fusion head. Returns the ID score [H, W] (higher = more in-distribution)."""
    if score == "maxlogit":
        pred_conf, _ = torch.max(pred_output[0], dim=0)
    elif score == "msp":
        pred_output = F.softmax(pred_output, dim=1)
        pred_conf, _ = torch.max(pred_output[0], dim=0)
    elif score == "energy":
        temperature = 1.0
        pred_conf = temperature * torch.logsumexp(pred_output / temperature, dim=1)
        pred_conf = pred_conf[0]
    elif score == "gen":
        pred_output = F.softmax(pred_output, dim=1).cpu().numpy()
        pred_conf = generalized_entropy(pred_output, M=20)
        pred_conf = pred_conf[0]
        pred_conf = torch.from_numpy(np.array(pred_conf)).cuda()
    elif score == "entropy":
        pred_output = F.softmax(pred_output, dim=1)
        pred_log = torch.log(pred_output.clamp(min=1e-8))
        pred_conf = -(pred_output * pred_log).sum(1) / \
            math.log(n_classes)
        pred_conf = pred_conf[0]
        pred_conf = -pred_conf
    else:
        raise ValueError("invalid ood score: {}".format(score))
    return pred_conf


class Inference(object):
    def __init__(self, settings: Option, model: nn.Module, recorder: Recorder):
        self.settings = settings
        self.model = model.cuda()
        self.recorder = recorder
        self.knn_flag = settings.config["post"]["KNN"]["use"]

        self.knn_post = pc_processor.postproc.KNN(
            params=settings.config["post"]["KNN"]["params"],
            nclasses=self.settings.n_classes)

        # the OOD classes (label config) and the classes ignored for the closed-set metrics (0 + OOD classes)
        if self.settings.ignore_class == "structure":
            self.data_config_path = "../../pc_processor/dataset/semantic_kitti/semantic-kitti-structure.yaml"
            self.ignore = [0, 13]
        elif self.settings.ignore_class == "ground":
            self.data_config_path = "../../pc_processor/dataset/semantic_kitti/semantic-kitti-ground.yaml"
            self.ignore = [0, 9, 10, 11, 12]
        elif self.settings.ignore_class == "nature":
            self.data_config_path = "../../pc_processor/dataset/semantic_kitti/semantic-kitti-nature.yaml"
            self.ignore = [0, 15, 16, 17]
        else:
            self.data_config_path = "../../pc_processor/dataset/semantic_kitti/semantic-kitti.yaml"
            self.ignore = [0, 1, 2, 3, 4, 5]

        self.val_loader, self.salsa_loader = self._initDataloader()
        self.prediction_path = os.path.join(self.settings.save_path, "preds")

        self.evaluator = pc_processor.metrics.IOUEval(
            n_classes=self.settings.n_classes, device=torch.device("cpu"), ignore=self.ignore)
        self.pixel_eval = pc_processor.metrics.IOUEval(
            n_classes=self.settings.n_classes, device=torch.device("cpu"), ignore=self.ignore)
        if self.knn_flag:
            self.recorder.logger.info("using KNN Post Process")

    def _initDataloader(self):
        if self.settings.dataset == "SemanticKitti":
            valset = pc_processor.dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=[8],
                config_path=self.data_config_path,
                has_label=self.settings.has_label,
                has_image=True
            )
        else:
            raise ValueError(
                "invalid dataset: {}".format(self.settings.dataset))

        val_perspective_loader = pc_processor.dataset.PerspectiveViewLoader(
            dataset=valset,
            config=self.settings.config,
            is_train=False,
            return_uproj=True)

        val_loader = torch.utils.data.DataLoader(
            val_perspective_loader,
            batch_size=1,
            num_workers=self.settings.n_threads,
            shuffle=False,
            drop_last=False
        )

        return val_loader, val_perspective_loader

    def run(self):
        self.model.eval()
        self.evaluator.reset()
        self.pixel_eval.reset()

        with torch.no_grad():
            t_start = time.time()
            feature_mean = torch.Tensor(self.settings.config["sensor"]["img_mean"]).unsqueeze(
                0).unsqueeze(2).unsqueeze(2).cuda()
            feature_std = torch.Tensor(self.settings.config["sensor"]["img_stds"]).unsqueeze(
                0).unsqueeze(2).unsqueeze(2).cuda()
            for i, (input_feature, input_mask, input_label, uproj_x_idx, uproj_y_idx, uproj_depth, pcd_orig, label_origin) in enumerate(self.val_loader):

                t_process_start = time.time()
                uproj_x_idx = uproj_x_idx[0].long().cuda()
                uproj_y_idx = uproj_y_idx[0].long().cuda()
                uproj_depth = uproj_depth[0].cuda()

                input_feature = input_feature.cuda()
                proj_depth = input_feature[0, 0, ...].clone()
                proj_depth = proj_depth - proj_depth.eq(0).float()
                # padding
                h_pad = self.settings.config["sensor"]["h_pad"]
                w_pad = self.settings.config["sensor"]["w_pad"]
                padding_layer = torch.nn.ZeroPad2d(
                    (w_pad, w_pad, h_pad, h_pad))

                input_feature = padding_layer(input_feature)
                input_mask = input_mask.cuda()
                input_mask = padding_layer(input_mask)
                input_feature[:, 0:5] = (
                    input_feature[:, 0:5] - feature_mean) / feature_std * \
                    input_mask.unsqueeze(1).expand_as(input_feature[:, 0:5])
                pcd_feature = input_feature[:, 0:5]
                img_feature = input_feature[:, 5:8]

                input_label = input_label.long().cuda()
                # do post process
                _, _, pred_output, _, _ = self.model(pcd_feature, img_feature)

                # do crop
                pred_output = pred_output[:, :, h_pad: h_pad +
                                        input_label.size(1), w_pad:w_pad+input_label.size(2)]
                pred_argmax = pred_output[0].argmax(dim=0)
                argmax = pred_output.argmax(dim=1)

                pred_conf = compute_ood_score(pred_output, self.settings.ood_score, self.settings.n_classes)

                if self.settings.has_label:
                    self.pixel_eval.addBatchEval(argmax, input_label, pred_conf)
                    iter_miou, _ = self.pixel_eval.getIoU()
                if self.knn_flag:
                    # knn post process
                    unproj_argmax = self.knn_post(
                        proj_depth,
                        uproj_depth,
                        pred_argmax,
                        uproj_y_idx,
                        uproj_x_idx,
                    )
                    unproj_conf = pred_conf[uproj_x_idx, uproj_y_idx]
                else:
                    unproj_argmax = pred_argmax[uproj_x_idx, uproj_y_idx]
                    unproj_conf = pred_conf[uproj_x_idx, uproj_y_idx]

                pred_np = unproj_argmax.cpu().numpy()
                pred_np = pred_np.reshape((-1)).astype(np.int32)

                pred_np_conf = unproj_conf.cpu().numpy()
                pred_np_conf = pred_np_conf.reshape((-1))

                if self.settings.has_label:
                    sem_label, _ = self.salsa_loader.dataset.loadLabelByIndex(
                        i)
                    self.evaluator.addBatchEval(
                        pred_np, self.salsa_loader.dataset.class_map_lut[sem_label], pred_np_conf)

                t_proces_end = time.time()
                process_time = t_proces_end-t_process_start
                data_time = t_process_start - t_start
                t_start = time.time()
                log_str = "Iter [{:04d}|{:04d}] Datatime: {:0.3f} ProcessTime: {:0.3f}".format(
                    i, len(self.val_loader), data_time, process_time)
                if self.settings.has_label:
                    log_str += " meanIOU {:0.4f}".format(
                        iter_miou.cpu().item())
                print(log_str)

                if self.settings.is_debug:
                    break

        #########################################################################################
        #########################################################################################
        if not self.settings.has_label:
            return

        self._logResults(self.evaluator, self.salsa_loader.dataset.mapped_cls_name,
                         "============== Point-wise Evaluation Results (3D eval) ===================")
        self._logResults(self.pixel_eval, self.salsa_loader.dataset.mapped_cls_name,
                         "============== Pixel-wise Evaluation Results (2D eval) ===================")

    def _logResults(self, evaluator, mapped_cls_name, title):
        # show results
        # get result
        m_acc, cls_acc = evaluator.getAcc()
        m_recall, cls_recall = evaluator.getRecall()
        m_iou, cls_iou = evaluator.getIoU()
        fpr, auroc, aupr_in, aupr_out = evaluator.getOOD()

        self.recorder.logger.info(title)
        log_str = "Acc avg: {:.4f}, IOU avg: {:.4f}, Recall avg: {:.4f}".format(
            m_acc.item(), m_iou.item(), m_recall.item())
        self.recorder.logger.info(log_str)

        log_str = "OOD score: {} | fpr: {:.4f}, auroc: {:.4f}, aupr_in: {:.4f}, aupr_out: {:.4f}".format(
            self.settings.ood_score, fpr, auroc, aupr_in, aupr_out)
        self.recorder.logger.info(log_str)

        cls_eval_table = PrettyTable(
            ["ClassIdx", "class_name", "IOU", "Acc", "Recall"])
        latext_str = ""
        for i, iou in enumerate(cls_iou.cpu()):
            if i not in self.ignore:
                cls_eval_table.add_row([i, mapped_cls_name[i], iou.item(), cls_acc[i].cpu(
                ).item(), cls_recall[i].cpu().item()])
                latext_str += " & {:0.1f}".format(iou * 100)
        latext_str += " & {:0.1f}".format(m_iou.cpu().item() * 100)
        self.recorder.logger.info(cls_eval_table)
        self.recorder.logger.info("---- Latext Format String -----")
        self.recorder.logger.info(latext_str)

        conf_matrix = evaluator.conf_matrix.clone().cpu()
        conf_matrix[self.ignore] = 0
        conf_matrix[:, self.ignore] = 0
        distribution_table = PrettyTable(["Class Name", "Number of points", "Percentage"])
        dist_data = conf_matrix.sum(0)
        for i in range(self.settings.n_classes):
            distribution_table.add_row([mapped_cls_name[i], dist_data[i].item(), (dist_data[i]/dist_data.sum()).item()])
        self.recorder.logger.info("---- Data Distribution -----")
        self.recorder.logger.info(distribution_table)
        # compute fwIoU
        freqw = dist_data[1:] / dist_data[1:].sum()
        freq_iou = (cls_iou[1:] * freqw).sum()
        self.recorder.logger.info("fwIoU: {}".format(freq_iou.item()))


class Experiment(object):
    def __init__(self, settings: Option):
        self.settings = settings
        # init gpu
        os.environ["CUDA_VISIBLE_DEVICES"] = self.settings.gpu
        self.settings.check_path()
        # set random seed
        torch.manual_seed(self.settings.seed)
        torch.cuda.manual_seed(self.settings.seed)
        torch.cuda.set_device(0)
        torch.backends.cudnn.benchmark = True
        self.recorder = pc_processor.checkpoint.Recorder(
            self.settings, self.settings.save_path, use_tensorboard=False)
        # init model
        self.model = self._initModel()

        # load checkpoint
        self._loadCheckpoint()

        # init inference
        self.inference = Inference(self.settings, self.model, self.recorder)

    def _initModel(self):
        model = pc_processor.models.PMFNet(
            pcd_channels=5,
            img_channels=3,
            nclasses=self.settings.n_classes,
            base_channels=self.settings.base_channels,
            image_backbone=self.settings.img_backbone,
            imagenet_pretrained=self.settings.imagenet_pretrained, softmax=self.settings.softmax,
            late_fusion=self.settings.late_fusion,
            late_fusion_xmuda=self.settings.late_fusion_xmuda,
        )
        return model

    def _loadCheckpoint(self):
        if self.settings.pretrained_model is not None:
            if not os.path.isfile(self.settings.pretrained_model):
                raise FileNotFoundError("pretrained model not found: {}".format(
                    self.settings.pretrained_model))
            state_dict = torch.load(
                self.settings.pretrained_model, map_location="cpu")
            self.model.load_state_dict(state_dict)
            if self.recorder is not None:
                self.recorder.logger.info(
                    "loading pretrained weight from: {}".format(self.settings.pretrained_model))

    def run(self):
        t_start = time.time()
        self.inference.run()
        cost_time = time.time() - t_start
        self.recorder.logger.info("==== total cost time: {}".format(
            datetime.timedelta(seconds=cost_time)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment Options")
    parser.add_argument("config_path", type=str, metavar="config_path",
                        help="path of config file, type: string")
    parser.add_argument("--id", type=int, metavar="experiment_id", required=False,
                        help="id of experiment", default=0)
    args = parser.parse_args()
    exp = Experiment(Option(args.config_path))
    print("===init env success===")
    exp.run()
