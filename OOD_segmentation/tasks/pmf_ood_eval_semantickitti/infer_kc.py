# inference on CARLA-OOD with a model trained on KITTI-CARLA, report pointwise result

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
from prettytable import PrettyTable
from infer import compute_ood_score


class Inference(object):
    def __init__(self, settings: Option, model: nn.Module, recorder: Recorder):
        self.settings = settings
        self.model = model.cuda()
        self.recorder = recorder
        self.knn_flag = settings.config["post"]["KNN"]["use"]

        self.knn_post = pc_processor.postproc.KNN(
            params=settings.config["post"]["KNN"]["params"],
            nclasses=self.settings.n_classes)

        self.val_loader, self.salsa_loader = self._initDataloader()
        self.prediction_path = os.path.join(self.settings.save_path, "preds")

        # the OOD objects (Static / Dynamic) are mapped to class 15 (= nclasses) by kitti_carla_ood_15.yaml
        self.ignore = [0, 15]

        self.evaluator = pc_processor.metrics.IOUEval(
            n_classes=self.settings.n_classes, dataset=self.settings.dataset, device=torch.device("cpu"), ignore=self.ignore)
        self.pixel_eval = pc_processor.metrics.IOUEval(
            n_classes=self.settings.n_classes, dataset=self.settings.dataset, device=torch.device("cpu"), ignore=self.ignore)
        if self.knn_flag:
            self.recorder.logger.info("using KNN Post Process")

    def _initDataloader(self):
        config_path = '../../pc_processor/dataset/kitti_carla_ood/kitti_carla_ood_15.yaml'
        valset = pc_processor.dataset.kitti_carla_ood.KCOODLoader(
            root_dir=self.settings.data_root, conf=self.settings.conf, config_path=config_path, return_uproj=True
        )
        self.val_perspective_loader = valset

        val_loader = torch.utils.data.DataLoader(
            self.val_perspective_loader,
            batch_size=1,
            num_workers=self.settings.n_threads,
            shuffle=False,
            drop_last=False
        )
        return val_loader, self.val_perspective_loader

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

            for i, (input_feature, input_mask, input_label, uproj_x_idx, uproj_y_idx, uproj_depth, sem_label, img_ss, pcd_orig, label_origin) in enumerate(self.val_loader):
                t_process_start = time.time()
                uproj_x_idx = uproj_x_idx[0].long().cuda()
                uproj_y_idx = uproj_y_idx[0].long().cuda()
                uproj_depth = uproj_depth[0].cuda()

                input_feature = input_feature.cuda()
                proj_depth = input_feature[0, 0, ...].clone()
                proj_depth = proj_depth - proj_depth.eq(0).float()
                input_mask = input_mask.cuda()

                input_feature[:, 0:4] = (
                    input_feature[:, 0:4] - feature_mean) / feature_std * \
                    input_mask.unsqueeze(1).expand_as(input_feature[:, 0:4])
                pcd_feature = input_feature[:, 0:4]
                img_feature = input_feature[:, 4:7]

                input_label = input_label.long().cuda()

                # do post process
                _, _, pred_output, _, _ = self.model(pcd_feature, img_feature)

                pred_argmax = pred_output[0].argmax(dim=0)
                argmax = pred_output.argmax(dim=1)

                pred_conf = compute_ood_score(pred_output, self.settings.ood_score, self.settings.n_classes)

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
                    unproj_conf = pred_conf[uproj_y_idx, uproj_x_idx]
                else:
                    unproj_argmax = pred_argmax[uproj_y_idx, uproj_x_idx]
                    unproj_conf = pred_conf[uproj_y_idx, uproj_x_idx]

                pred_np = unproj_argmax.cpu().numpy()
                pred_np = pred_np.reshape((-1)).astype(np.int32)
                pred_np_conf = unproj_conf.cpu().numpy()
                pred_np_conf = pred_np_conf.reshape((-1))

                self.evaluator.addBatchEval(
                        pred_np, self.salsa_loader.class_map_lut[sem_label], pred_np_conf)

                t_proces_end = time.time()
                process_time = t_proces_end - t_process_start
                data_time = t_process_start - t_start
                t_start = time.time()
                log_str = "Iter [{:04d}|{:04d}] Datatime: {:0.3f} ProcessTime: {:0.3f} meanIOU {:0.4f}".format(
                    i, len(self.val_loader), data_time, process_time, iter_miou.cpu().item())
                print(log_str)

                if self.settings.is_debug:
                    break

        #########################################################################################
        #########################################################################################
        self._logResults(self.evaluator, "============== Point-wise Evaluation Results (3D eval) ===================")
        self._logResults(self.pixel_eval, "============== Pixel-wise Evaluation Results (2D eval) ===================")

    def _logResults(self, evaluator, title):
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
                cls_eval_table.add_row([i, self.salsa_loader.mapped_cls_name[i], iou.item(), cls_acc[i].cpu(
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
            distribution_table.add_row([self.salsa_loader.mapped_cls_name[i], dist_data[i].item(), (dist_data[i]/dist_data.sum()).item()])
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
            pcd_channels=4,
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
