import numpy as np
import os
import torch
import time
from option import Option
import torch.nn as nn
import datetime
import pc_processor
import math
import torch.nn.functional as F
import random


def mixup_pairs(f, mask, label, pair, mixup_alpha):
    i, j = pair
    # Generate new mask
    new_mask = (mask[i] & mask[j] & (label[i] != label[j])).float()

    # Sample lambda from the beta distribution
    lambda_val = np.random.beta(mixup_alpha, mixup_alpha)

    # Perform the mixup operation
    mixup_features = f[i] * lambda_val + f[j] * (1 - lambda_val)

    return new_mask, mixup_features


def hellinger_distance(f1, f2, epsilon=1e-10):
    # Sum over the class dimension
    sum_squared_diff = torch.sum((torch.sqrt(f1 + epsilon) - torch.sqrt(f2 + epsilon)) ** 2, dim=1)

    # Compute the Hellinger distance
    hellinger_dist = (1 / torch.sqrt(torch.tensor(2.0))) * torch.sqrt(sum_squared_diff + epsilon)

    return hellinger_dist


class Trainer(object):
    def __init__(self, settings: Option, model: nn.Module, recorder=None):
        # init params
        self.settings = settings
        self.recorder = recorder
        self.model = model.cuda()
        self.remain_time = pc_processor.utils.RemainTime(
            self.settings.n_epochs)

        # init data loader
        self.train_loader, self.val_loader, self.train_sampler, self.val_sampler = self._initDataloader()

        # init criterion
        self.criterion = self._initCriterion()

        # init optimizer
        [self.optimizer, self.aux_optimizer] = self._initOptimizer()

        # set multi gpu
        if self.settings.n_gpus > 1:
            if self.settings.distributed:
                # sync bn
                self.model = pc_processor.layers.sync_bn.replaceBN(
                    self.model).cuda()
                self.model = nn.parallel.DistributedDataParallel(
                    self.model, device_ids=[self.settings.gpu])

            else:
                self.model = nn.DataParallel(self.model)
                # repalce bn with sync_bn
                self.model = pc_processor.layers.sync_bn.replaceBN(
                    self.model).cuda()
                for k, v in self.criterion.items():
                    self.criterion[k] = nn.DataParallel(v).cuda()

        # get metrics for pcd
        self.metrics = pc_processor.metrics.IOUEval(
            n_classes=self.settings.nclasses, device=torch.device("cpu"),
            ignore=self.ignore_class, is_distributed=self.settings.distributed)
        self.metrics.reset()

        self.scheduler = pc_processor.utils.WarmupCosineLR(
            optimizer=self.optimizer,
            lr=self.settings.lr,
            warmup_steps=self.settings.warmup_epochs *
            len(self.train_loader),
            momentum=self.settings.momentum,
            max_steps=len(self.train_loader) * (self.settings.n_epochs-self.settings.warmup_epochs))

        self.aux_scheduler = pc_processor.utils.WarmupCosineLR(
            optimizer=self.aux_optimizer,
            lr=self.settings.lr,
            warmup_steps=self.settings.warmup_epochs *
            len(self.train_loader),
            momentum=self.settings.momentum,
            max_steps=len(self.train_loader) * (self.settings.n_epochs-self.settings.warmup_epochs))

    # ------------------------------------------------------------------
    # functions for initialization
    # ------------------------------------------------------------------
    def _initOptimizer(self):
        # check params
        adam_params = [{"params": self.model.lidar_stream.parameters()},
                       {"params": self.model.fusion_layer.parameters()}]

        adam_opt = torch.optim.AdamW(
            params=adam_params, lr=self.settings.lr)

        sgd_params = [
            {"params": self.model.camera_stream_encoder.parameters()},
            {"params": self.model.camera_stream_decoder.parameters()}]

        sgd_opt = torch.optim.SGD(
            params=sgd_params, lr=self.settings.lr,
            nesterov=True,
            momentum=self.settings.momentum,
            weight_decay=self.settings.weight_decay)
        optimizer = [adam_opt, sgd_opt]

        return optimizer

    def _initDataloader(self):
        if self.settings.dataset == "SemanticKitti":
            # the label config defines the OOD classes (learning_ignore), "vehicle" is the default setting of the paper
            if self.settings.ignore_class == "structure":
                data_config_path = "../../pc_processor/dataset/semantic_kitti/semantic-kitti-structure.yaml"
            elif self.settings.ignore_class == "ground":
                data_config_path = "../../pc_processor/dataset/semantic_kitti/semantic-kitti-ground.yaml"
            elif self.settings.ignore_class == "nature":
                data_config_path = "../../pc_processor/dataset/semantic_kitti/semantic-kitti-nature.yaml"
            else:
                data_config_path = "../../pc_processor/dataset/semantic_kitti/semantic-kitti.yaml"
            trainset = pc_processor.dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=[0, 1, 2, 3, 4, 5, 6, 7, 9, 10],
                config_path=data_config_path
            )
            self.cls_weight = 1 / (trainset.cls_freq + 1e-3)
            self.ignore_class = []
            for cl, w in enumerate(self.cls_weight):
                if trainset.data_config["learning_ignore"][cl]:
                    self.cls_weight[cl] = 0
                if self.cls_weight[cl] < 1e-10:
                    self.ignore_class.append(cl)
            if self.recorder is not None:
                self.recorder.logger.info("weight: {}".format(self.cls_weight))
            self.mapped_cls_name = trainset.mapped_cls_name

            valset = pc_processor.dataset.semantic_kitti.SemanticKitti(
                root=self.settings.data_root,
                sequences=[8],
                config_path=data_config_path
            )
            print("self.ignore_class: ", self.ignore_class)

        elif self.settings.dataset == "nuScenes":
            # the vehicle classes are mapped to 0 (ignored) by the 10-class mapping of the dataset
            trainset = pc_processor.dataset.nuScenes.Nuscenes(
                root=self.settings.data_root, version="v1.0-trainval", split="train",
            )
            valset = pc_processor.dataset.nuScenes.Nuscenes(
                root=self.settings.data_root, version="v1.0-trainval", split="val",
            )
            self.cls_weight = np.ones((self.settings.nclasses))
            self.ignore_class = [0]
            self.mapped_cls_name = trainset.mapped_cls_name

        elif self.settings.dataset == "kitti_carla":
            data_config_path = "../../pc_processor/dataset/kitti_carla/kitti_carla_15.yaml"
            trainset = pc_processor.dataset.kitti_carla.KITTICARLA(
                root_dir=self.settings.data_root, conf=self.settings.conf, config_path=data_config_path
            )
            valset = pc_processor.dataset.kitti_carla.KITTICARLA(
                root_dir=self.settings.data_root, is_train=False, conf=self.settings.conf, config_path=data_config_path
            )
            self.cls_weight = np.ones((self.settings.nclasses))
            self.ignore_class = [0]
            self.mapped_cls_name = trainset.mapped_cls_name

        else:
            raise ValueError(
                "invalid dataset: {}".format(self.settings.dataset))

        if self.settings.dataset == "kitti_carla":
            train_pv_loader = trainset
            val_pv_loader = valset
        else:
            train_pv_loader = pc_processor.dataset.PerspectiveViewLoader(
                dataset=trainset,
                config=self.settings.config,
                is_train=True, pcd_aug=False, img_aug=True, use_padding=True)

            val_pv_loader = pc_processor.dataset.PerspectiveViewLoader(
                dataset=valset,
                config=self.settings.config,
                is_train=False, use_padding=True)

        if self.settings.distributed:
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                trainset, shuffle=True, drop_last=True)
            val_sampler = torch.utils.data.distributed.DistributedSampler(
                valset, shuffle=False, drop_last=False)
            train_loader = torch.utils.data.DataLoader(
                train_pv_loader,
                batch_size=self.settings.batch_size[0],
                num_workers=self.settings.n_threads,
                drop_last=True,
                sampler=train_sampler
            )

            val_loader = torch.utils.data.DataLoader(
                val_pv_loader,
                batch_size=self.settings.batch_size[1],
                num_workers=self.settings.n_threads,
                drop_last=False,
                sampler=val_sampler
            )
            return train_loader, val_loader, train_sampler, val_sampler

        else:
            train_loader = torch.utils.data.DataLoader(
                train_pv_loader,
                batch_size=self.settings.batch_size[0],
                num_workers=self.settings.n_threads,
                shuffle=True,
                drop_last=True)

            val_loader = torch.utils.data.DataLoader(
                val_pv_loader,
                batch_size=self.settings.batch_size[1],
                num_workers=self.settings.n_threads,
                shuffle=False,
                drop_last=False
            )
            return train_loader, val_loader, None, None

    def _initCriterion(self):
        criterion = {}
        criterion["lovasz"] = pc_processor.loss.Lovasz_softmax(ignore=self.ignore_class)

        if self.settings.dataset == "SemanticKitti":
            alpha = np.log(1+self.cls_weight)
            alpha = alpha / alpha.max()
        else:
            alpha = np.ones((self.settings.nclasses))
        alpha[0] = 0
        if self.recorder is not None:
            self.recorder.logger.info("focal_loss alpha: {}".format(alpha))
        criterion["focal_loss"] = pc_processor.loss.FocalSoftmaxLoss(
            self.settings.nclasses, gamma=2, alpha=alpha, softmax=False)

        # set device
        for _, v in criterion.items():
            v.cuda()
        return criterion

    # -------------------------------------------------------------------------
    # functions for running
    # -------------------------------------------------------------------------

    def _backward(self, loss):
        self.optimizer.zero_grad()
        self.aux_optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

        self.optimizer.step()
        self.aux_optimizer.step()

    def _computeClassifyLoss(self, pred, label, label_mask):

        loss_foc = self.criterion["focal_loss"](
            pred, label, mask=label_mask)

        loss_lov = self.criterion["lovasz"](
            pred, label)

        return loss_lov, loss_foc

    def run(self, epoch, mode="Train"):
        if mode == "Train":
            dataloader = self.train_loader
            self.model.train()
            if self.settings.distributed:
                self.train_sampler.set_epoch(epoch)

        elif mode == "Validation":
            dataloader = self.val_loader
            self.model.eval()
        else:
            raise ValueError("invalid mode: {}".format(mode))

        # init metrics meter
        loss_meter = pc_processor.utils.AverageMeter()
        loss_focal_meter = pc_processor.utils.AverageMeter()
        loss_lovasz_meter = pc_processor.utils.AverageMeter()
        self.metrics.reset()

        total_iter = len(dataloader)
        t_start = time.time()

        feature_mean = torch.Tensor(self.settings.config["sensor"]["img_mean"]).unsqueeze(
            0).unsqueeze(2).unsqueeze(2).cuda()
        feature_std = torch.Tensor(self.settings.config["sensor"]["img_stds"]).unsqueeze(
            0).unsqueeze(2).unsqueeze(2).cuda()

        for i, (input_feature, input_mask, input_label) in enumerate(dataloader):
            t_process_start = time.time()
            input_feature = input_feature.cuda()
            input_mask = input_mask.cuda()

            if self.settings.dataset == "kitti_carla":
                input_feature[:, 0:4] = (
                    input_feature[:, 0:4] - feature_mean) / feature_std * \
                    input_mask.unsqueeze(1).expand_as(input_feature[:, 0:4])
                pcd_feature = input_feature[:, 0:4]
                img_feature = input_feature[:, 4:7]
            else:
                input_feature[:, 0:5] = (
                    input_feature[:, 0:5] - feature_mean) / feature_std * \
                    input_mask.unsqueeze(1).expand_as(input_feature[:, 0:5])
                pcd_feature = input_feature[:, 0:5]
                img_feature = input_feature[:, 5:8]

            input_label = input_label.cuda().long()
            if self.settings.dataset == 'nuScenes' or self.settings.dataset == 'kitti_carla':
                label_mask = input_label.gt(0)
            else:
                label_mask = input_label.gt(5) # 0 class 0-5 ignore

            # forward propergation
            if mode == "Train":
                lidar_pred, camera_pred, pred, camera_feat, lidar_feat = self.model(pcd_feature, img_feature)

                if self.settings.late_fusion:
                    loss_lov, loss_foc = self._computeClassifyLoss(
                        pred=pred, label=input_label, label_mask=label_mask)

                    if self.settings.use_a2d:
                        loss_lov_lidar, loss_foc_lidar = self._computeClassifyLoss(
                            pred=lidar_pred, label=input_label, label_mask=label_mask)
                        loss_lov_cam, loss_foc_cam = self._computeClassifyLoss(
                            pred=camera_pred, label=input_label, label_mask=label_mask)

                        batch_size, num_classes, height, width = lidar_pred.shape
                        # Generate an array of class indices
                        class_indices = torch.arange(num_classes).unsqueeze(0).unsqueeze(2).unsqueeze(3).expand(batch_size, -1, height, width).cuda()

                        # Expand input_label to match the shape of class_indices
                        input_label_expanded = input_label.unsqueeze(1).expand(-1, num_classes, -1, -1)

                        # Create a mask to filter out the correct class for each pixel
                        mask = class_indices != input_label_expanded

                        # Apply the mask to lidar_pred
                        lidar_pred_filtered = lidar_pred[mask].view(batch_size, num_classes - 1, height, width)
                        camera_pred_filtered = camera_pred[mask].view(batch_size, num_classes - 1, height, width)
                        lidar_pred_filtered = F.softmax(lidar_pred_filtered, 1)
                        camera_pred_filtered = F.softmax(camera_pred_filtered, 1)

                        if self.settings.use_hellinger:
                            l1_distance_sum = hellinger_distance(lidar_pred_filtered, camera_pred_filtered)
                        else:
                            l1_distance_sum = torch.abs(lidar_pred_filtered - camera_pred_filtered).sum(dim=1)

                        valid_l1_distance = l1_distance_sum * label_mask
                        valid_pixel_count = label_mask.sum(dim=(1, 2))
                        valid_l1_distance_sum = valid_l1_distance.sum(dim=(1, 2))
                        mean_l1_distance = valid_l1_distance_sum / (valid_pixel_count + 1e-10)
                        a2d_loss = -mean_l1_distance.mean()

                        if self.settings.use_mixup:
                            feat_ood = torch.cat([camera_feat, lidar_feat], dim=1)
                            batch_size = feat_ood.shape[0]
                            pairs = [(pi, pj) for pi in range(batch_size) for pj in range(batch_size) if pi != pj]
                            random_pairs = random.sample(pairs, batch_size)
                            results = [mixup_pairs(feat_ood, label_mask, input_label, pair, self.settings.mixup_beta) for pair in random_pairs]
                            new_masks = [result[0] for result in results]
                            mixup_features = [result[1] for result in results]

                            new_masks = torch.stack(new_masks)
                            mixup_features = torch.stack(mixup_features)

                            pred_ood = self.model.fusion_layer(mixup_features)
                            pred_ood = F.softmax(pred_ood, dim=1)
                            pred_ood_log = torch.log(pred_ood.clamp(min=1e-8))
                            ood_entropy = -(pred_ood * pred_ood_log).sum(1) / \
                                math.log(self.settings.nclasses)
                            valid_ood_entropy = ood_entropy * new_masks
                            valid_pixel_count = new_masks.sum(dim=(1, 2))
                            valid_ood_entropy_sum = valid_ood_entropy.sum(dim=(1, 2))
                            mean_ood_entropy = valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                            fuse_ood_entropy_loss = -mean_ood_entropy.mean()

                            camera_feat_ood = mixup_features[:,:camera_feat.shape[1],: ,:]
                            lidar_feat_ood = mixup_features[:,camera_feat.shape[1]:,: ,:]
                            camera_pred_ood = self.model.camera_stream_decoder.conv(camera_feat_ood)
                            lidar_pred_ood = self.model.lidar_stream.logits(lidar_feat_ood)

                            lidar_pred_ood = F.softmax(lidar_pred_ood, 1)
                            camera_pred_ood = F.softmax(camera_pred_ood, 1)

                            l1_distance_sum_ood = torch.abs(lidar_pred_ood - camera_pred_ood).sum(dim=1)
                            valid_l1_distance_ood = l1_distance_sum_ood * new_masks
                            valid_l1_distance_sum_ood = valid_l1_distance_ood.sum(dim=(1, 2))
                            mean_l1_distance_ood = valid_l1_distance_sum_ood / (valid_pixel_count + 1e-10)
                            a2d_loss_ood = -mean_l1_distance_ood.mean()

                            camera_pred_ood_log = torch.log(camera_pred_ood.clamp(min=1e-8))
                            camera_ood_entropy = -(camera_pred_ood * camera_pred_ood_log).sum(1) / \
                                math.log(self.settings.nclasses)
                            camera_valid_ood_entropy = camera_ood_entropy * new_masks
                            camera_valid_ood_entropy_sum = camera_valid_ood_entropy.sum(dim=(1, 2))
                            camera_mean_ood_entropy = camera_valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                            camera_ood_entropy_loss = -camera_mean_ood_entropy.mean()

                            lidar_pred_ood_log = torch.log(lidar_pred_ood.clamp(min=1e-8))
                            lidar_ood_entropy = -(lidar_pred_ood * lidar_pred_ood_log).sum(1) / \
                                math.log(self.settings.nclasses)
                            lidar_valid_ood_entropy = lidar_ood_entropy * new_masks
                            lidar_valid_ood_entropy_sum = lidar_valid_ood_entropy.sum(dim=(1, 2))
                            lidar_mean_ood_entropy = lidar_valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                            lidar_ood_entropy_loss = -lidar_mean_ood_entropy.mean()

                            ood_entropy_loss = (lidar_ood_entropy_loss + camera_ood_entropy_loss + fuse_ood_entropy_loss) / 3

                            total_loss = loss_foc + loss_lov * self.settings.lambda_ + \
                                loss_foc_lidar + loss_lov_lidar * self.settings.lambda_ + \
                                loss_foc_cam + loss_lov_cam * self.settings.lambda_ + \
                                a2d_loss * self.settings.gamma + \
                                (ood_entropy_loss + a2d_loss_ood) * self.settings.tau
                        elif self.settings.feature_mixing:
                            # Feature Mixing: swap num_mixing randomly selected feature dimensions between the two modalities
                            dims_f1 = random.sample(range(camera_feat.shape[1]), self.settings.num_mixing)
                            dims_f2 = random.sample(range(lidar_feat.shape[1]), self.settings.num_mixing)

                            camera_swapped = camera_feat.clone()
                            lidar_swapped = lidar_feat.clone()

                            camera_swapped[:, dims_f1, :, :], lidar_swapped[:, dims_f2, :, :] = lidar_feat[:, dims_f2, :, :], camera_feat[:, dims_f1, :, :]
                            feat_ood = torch.cat([camera_swapped, lidar_swapped], dim=1)

                            # entropy maximization of the outlier predictions (fusion head and the two single-modality heads)
                            pred_ood = self.model.fusion_layer(feat_ood)
                            pred_ood = F.softmax(pred_ood, dim=1)
                            pred_ood_log = torch.log(pred_ood.clamp(min=1e-8))
                            ood_entropy = -(pred_ood * pred_ood_log).sum(1) / \
                                math.log(self.settings.nclasses)
                            valid_ood_entropy = ood_entropy * label_mask
                            valid_ood_entropy_sum = valid_ood_entropy.sum(dim=(1, 2))
                            mean_ood_entropy = valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                            fuse_ood_entropy_loss = -mean_ood_entropy.mean()

                            camera_pred_ood = self.model.camera_stream_decoder.conv(camera_swapped)
                            lidar_pred_ood = self.model.lidar_stream.logits(lidar_swapped)

                            lidar_pred_ood = F.softmax(lidar_pred_ood, 1)
                            camera_pred_ood = F.softmax(camera_pred_ood, 1)

                            if self.settings.use_hellinger:
                                l1_distance_sum_ood = hellinger_distance(lidar_pred_ood, camera_pred_ood)
                            else:
                                l1_distance_sum_ood = torch.abs(lidar_pred_ood - camera_pred_ood).sum(dim=1)
                            valid_l1_distance_ood = l1_distance_sum_ood * label_mask
                            valid_l1_distance_sum_ood = valid_l1_distance_ood.sum(dim=(1, 2))
                            mean_l1_distance_ood = valid_l1_distance_sum_ood / (valid_pixel_count + 1e-10)
                            a2d_loss_ood = -mean_l1_distance_ood.mean()

                            camera_pred_ood_log = torch.log(camera_pred_ood.clamp(min=1e-8))
                            camera_ood_entropy = -(camera_pred_ood * camera_pred_ood_log).sum(1) / \
                                math.log(self.settings.nclasses)
                            camera_valid_ood_entropy = camera_ood_entropy * label_mask
                            camera_valid_ood_entropy_sum = camera_valid_ood_entropy.sum(dim=(1, 2))
                            camera_mean_ood_entropy = camera_valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                            camera_ood_entropy_loss = -camera_mean_ood_entropy.mean()

                            lidar_pred_ood_log = torch.log(lidar_pred_ood.clamp(min=1e-8))
                            lidar_ood_entropy = -(lidar_pred_ood * lidar_pred_ood_log).sum(1) / \
                                math.log(self.settings.nclasses)
                            lidar_valid_ood_entropy = lidar_ood_entropy * label_mask
                            lidar_valid_ood_entropy_sum = lidar_valid_ood_entropy.sum(dim=(1, 2))
                            lidar_mean_ood_entropy = lidar_valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                            lidar_ood_entropy_loss = -lidar_mean_ood_entropy.mean()

                            ood_entropy_loss = (lidar_ood_entropy_loss + camera_ood_entropy_loss + fuse_ood_entropy_loss) / 3

                            total_loss = loss_foc + loss_lov * self.settings.lambda_ + \
                                loss_foc_lidar + loss_lov_lidar * self.settings.lambda_ + \
                                loss_foc_cam + loss_lov_cam * self.settings.lambda_ + \
                                a2d_loss * self.settings.gamma + \
                                (ood_entropy_loss + a2d_loss_ood) * self.settings.tau
                        else:
                            total_loss = loss_foc + loss_lov * self.settings.lambda_ + \
                                loss_foc_lidar + loss_lov_lidar * self.settings.lambda_ + \
                                loss_foc_cam + loss_lov_cam * self.settings.lambda_ + \
                                a2d_loss * self.settings.gamma
                    elif self.settings.feature_mixing:
                        # Feature Mixing: swap num_mixing randomly selected feature dimensions between the two modalities
                        dims_f1 = random.sample(range(camera_feat.shape[1]), self.settings.num_mixing)
                        dims_f2 = random.sample(range(lidar_feat.shape[1]), self.settings.num_mixing)

                        camera_swapped = camera_feat.clone()
                        lidar_swapped = lidar_feat.clone()

                        camera_swapped[:, dims_f1, :, :], lidar_swapped[:, dims_f2, :, :] = lidar_feat[:, dims_f2, :, :], camera_feat[:, dims_f1, :, :]
                        feat_ood = torch.cat([camera_swapped, lidar_swapped], dim=1)

                        # entropy maximization of the outlier predictions
                        pred_ood = self.model.fusion_layer(feat_ood)
                        pred_ood = F.softmax(pred_ood, dim=1)
                        pred_ood_log = torch.log(pred_ood.clamp(min=1e-8))
                        ood_entropy = -(pred_ood * pred_ood_log).sum(1) / \
                            math.log(self.settings.nclasses)
                        valid_ood_entropy = ood_entropy * label_mask
                        valid_pixel_count = label_mask.sum(dim=(1, 2))
                        valid_ood_entropy_sum = valid_ood_entropy.sum(dim=(1, 2))
                        mean_ood_entropy = valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                        ood_entropy_loss = -mean_ood_entropy.mean()

                        total_loss = loss_foc + loss_lov * self.settings.lambda_ + \
                            ood_entropy_loss * self.settings.gamma
                    elif self.settings.use_mixup:
                        feat_ood = torch.cat([camera_feat, lidar_feat], dim=1)
                        batch_size = feat_ood.shape[0]
                        pairs = [(pi, pj) for pi in range(batch_size) for pj in range(batch_size) if pi != pj]
                        random_pairs = random.sample(pairs, batch_size)
                        results = [mixup_pairs(feat_ood, label_mask, input_label, pair, self.settings.mixup_beta) for pair in random_pairs]
                        new_masks = [result[0] for result in results]
                        mixup_features = [result[1] for result in results]

                        new_masks = torch.stack(new_masks)
                        mixup_features = torch.stack(mixup_features)

                        pred_ood = self.model.fusion_layer(mixup_features)
                        pred_ood = F.softmax(pred_ood, dim=1)
                        pred_ood_log = torch.log(pred_ood.clamp(min=1e-8))
                        ood_entropy = -(pred_ood * pred_ood_log).sum(1) / \
                            math.log(self.settings.nclasses)
                        valid_ood_entropy = ood_entropy * new_masks
                        valid_pixel_count = new_masks.sum(dim=(1, 2))
                        valid_ood_entropy_sum = valid_ood_entropy.sum(dim=(1, 2))
                        mean_ood_entropy = valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                        ood_entropy_loss = -mean_ood_entropy.mean()

                        total_loss = loss_foc + loss_lov * self.settings.lambda_ + \
                            ood_entropy_loss * self.settings.gamma

                    else:
                        total_loss = loss_foc + loss_lov * self.settings.lambda_
                elif self.settings.late_fusion_xmuda:
                    loss_lov, loss_foc = self._computeClassifyLoss(
                        pred=pred, label=input_label, label_mask=label_mask)
                    lidar_pred_log = torch.log(lidar_pred.clamp(min=1e-8))
                    camera_pred_log = torch.log(
                        camera_pred.clamp(min=1e-8))
                    xm_loss_src_3d_ori = F.kl_div(lidar_pred_log, pred, reduction='none').sum(1)
                    xm_loss_src_2d_ori = F.kl_div(camera_pred_log, pred, reduction='none').sum(1)
                    xm_loss_src_3d_masked = xm_loss_src_3d_ori * label_mask
                    xm_loss_src_2d_masked = xm_loss_src_2d_ori * label_mask
                    xm_loss_src_3d_sum = xm_loss_src_3d_masked.sum(dim=[1, 2])
                    xm_loss_src_2d_sum = xm_loss_src_2d_masked.sum(dim=[1, 2])
                    label_mask_sum = label_mask.sum(dim=[1, 2])
                    xm_loss_src_3d = (xm_loss_src_3d_sum / (label_mask_sum + 1e-10)).mean()
                    xm_loss_src_2d = (xm_loss_src_2d_sum / (label_mask_sum + 1e-10)).mean()

                    loss_xm = xm_loss_src_2d + xm_loss_src_3d

                    if self.settings.feature_mixing:
                        # Feature Mixing: swap num_mixing randomly selected feature dimensions between the two modalities
                        dims_f1 = random.sample(range(camera_feat.shape[1]), self.settings.num_mixing)
                        dims_f2 = random.sample(range(lidar_feat.shape[1]), self.settings.num_mixing)

                        camera_swapped = camera_feat.clone()
                        lidar_swapped = lidar_feat.clone()

                        camera_swapped[:, dims_f1, :, :], lidar_swapped[:, dims_f2, :, :] = lidar_feat[:, dims_f2, :, :], camera_feat[:, dims_f1, :, :]
                        feat_ood = torch.cat([camera_swapped, lidar_swapped], dim=1)

                        # entropy maximization of the outlier predictions
                        pred_ood = self.model.fusion_layer(feat_ood)
                        pred_ood = F.softmax(pred_ood, dim=1)
                        pred_ood_log = torch.log(pred_ood.clamp(min=1e-8))
                        ood_entropy = -(pred_ood * pred_ood_log).sum(1) / \
                            math.log(self.settings.nclasses)
                        valid_ood_entropy = ood_entropy * label_mask
                        valid_pixel_count = label_mask.sum(dim=(1, 2))
                        valid_ood_entropy_sum = valid_ood_entropy.sum(dim=(1, 2))
                        mean_ood_entropy = valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                        ood_entropy_loss = -mean_ood_entropy.mean()

                        total_loss = loss_foc + loss_lov * self.settings.lambda_ + \
                            loss_xm * self.settings.gamma + \
                            ood_entropy_loss * self.settings.tau
                    elif self.settings.use_mixup:
                        feat_ood = torch.cat([camera_feat, lidar_feat], dim=1)
                        batch_size = feat_ood.shape[0]
                        pairs = [(pi, pj) for pi in range(batch_size) for pj in range(batch_size) if pi != pj]
                        random_pairs = random.sample(pairs, batch_size)
                        results = [mixup_pairs(feat_ood, label_mask, input_label, pair, self.settings.mixup_beta) for pair in random_pairs]
                        new_masks = [result[0] for result in results]
                        mixup_features = [result[1] for result in results]

                        new_masks = torch.stack(new_masks)
                        mixup_features = torch.stack(mixup_features)

                        pred_ood = self.model.fusion_layer(mixup_features)
                        pred_ood = F.softmax(pred_ood, dim=1)
                        pred_ood_log = torch.log(pred_ood.clamp(min=1e-8))
                        ood_entropy = -(pred_ood * pred_ood_log).sum(1) / \
                            math.log(self.settings.nclasses)
                        valid_ood_entropy = ood_entropy * new_masks
                        valid_pixel_count = new_masks.sum(dim=(1, 2))
                        valid_ood_entropy_sum = valid_ood_entropy.sum(dim=(1, 2))
                        mean_ood_entropy = valid_ood_entropy_sum / (valid_pixel_count + 1e-10)
                        ood_entropy_loss = -mean_ood_entropy.mean()

                        total_loss = loss_foc + loss_lov * self.settings.lambda_ + \
                            loss_xm * self.settings.gamma + \
                            ood_entropy_loss * self.settings.tau
                    else:
                        total_loss = loss_foc + loss_lov * self.settings.lambda_ + \
                            loss_xm * self.settings.gamma
                else:
                    raise ValueError("either late_fusion or late_fusion_xmuda has to be enabled")

                if self.settings.n_gpus > 1:
                    total_loss = total_loss.mean()

                # backward
                self._backward(total_loss)
                # update lr after backward (required by pytorch)
                self.scheduler.step()
                self.aux_scheduler.step()

            else:
                with torch.no_grad():
                    lidar_pred, camera_pred, pred, camera_feat, lidar_feat = self.model(pcd_feature, img_feature)

                    if self.settings.late_fusion:
                        loss_lov, loss_foc = self._computeClassifyLoss(
                            pred=pred, label=input_label, label_mask=label_mask)
                        total_loss = loss_foc + loss_lov * self.settings.lambda_
                    elif self.settings.late_fusion_xmuda:
                        loss_lov, loss_foc = self._computeClassifyLoss(
                            pred=pred, label=input_label, label_mask=label_mask)
                        lidar_pred_log = torch.log(lidar_pred.clamp(min=1e-8))
                        camera_pred_log = torch.log(
                            camera_pred.clamp(min=1e-8))
                        xm_loss_src_3d = F.kl_div(lidar_pred_log, pred, reduction='none').sum(1).mean()
                        xm_loss_src_2d = F.kl_div(camera_pred_log, pred, reduction='none').sum(1).mean()
                        loss_xm = xm_loss_src_2d + xm_loss_src_3d
                        total_loss = loss_foc + loss_lov * self.settings.lambda_ + \
                            loss_xm * self.settings.gamma
                    else:
                        raise ValueError("either late_fusion or late_fusion_xmuda has to be enabled")

                    if self.settings.n_gpus > 1:
                        total_loss = total_loss.mean()

            # measure accuracy and record loss
            loss = total_loss.mean()

            with torch.no_grad():
                # compute iou and acc
                argmax = pred.argmax(dim=1)
                argmax[argmax == self.settings.nclasses] = 0

                self.metrics.addBatch(argmax, input_label)
                mean_iou, class_iou = self.metrics.getIoU()
                mean_acc, class_acc = self.metrics.getAcc()
                mean_recall, class_recall = self.metrics.getRecall()

            loss_meter.update(total_loss.item(), input_feature.size(0))
            loss_focal_meter.update(loss_foc.item(), input_feature.size(0))
            loss_lovasz_meter.update(loss_lov.item(), input_feature.size(0))

            # timer logger ----------------------------------------
            t_process_end = time.time()

            data_cost_time = t_process_start - t_start
            process_cost_time = t_process_end - t_process_start

            self.remain_time.update(cost_time=(time.time()-t_start), mode=mode)
            remain_time = datetime.timedelta(
                seconds=self.remain_time.getRemainTime(
                    epoch=epoch, iters=i, total_iter=total_iter, mode=mode
                ))
            t_start = time.time()

            if self.recorder is not None:
                for g in self.optimizer.param_groups:
                    lr = g["lr"]
                    break
                log_str = ">>> {} E[{:03d}|{:03d}] I[{:04d}|{:04d}] DT[{:.3f}] PT[{:.3f}] ".format(
                    mode, self.settings.n_epochs, epoch+1, total_iter, i+1, data_cost_time, process_cost_time)
                log_str += "LR {:0.5f} Loss {:0.4f} Acc {:0.4f} IOU {:0.4F} Recall {:0.4f} ".format(
                    lr, loss.item(), mean_acc.item(), mean_iou.item(), mean_recall.item())
                log_str += "RT {}".format(remain_time)
                self.recorder.logger.info(log_str)

            if self.settings.is_debug:
                break

        # tensorboard logger
        if self.recorder is not None:
            # scalar log
            self.recorder.tensorboard.add_scalar(
                tag="{}_Loss".format(mode), scalar_value=loss_meter.avg, global_step=epoch)
            self.recorder.tensorboard.add_scalar(
                tag="{}_LossFocal".format(mode), scalar_value=loss_focal_meter.avg, global_step=epoch)
            self.recorder.tensorboard.add_scalar(
                tag="{}_LossLovasz".format(mode), scalar_value=loss_lovasz_meter.avg, global_step=epoch)

            self.recorder.tensorboard.add_scalar(
                tag="{}_lr".format(mode), scalar_value=lr, global_step=epoch)

            self.recorder.tensorboard.add_scalar(
                tag="{}_meanAcc".format(mode), scalar_value=mean_acc.item(), global_step=epoch)
            self.recorder.tensorboard.add_scalar(
                tag="{}_meanIOU".format(mode), scalar_value=mean_iou.item(), global_step=epoch)
            self.recorder.tensorboard.add_scalar(
                tag="{}_meanRecall".format(mode), scalar_value=mean_recall.item(), global_step=epoch)

            for i, (_, v) in enumerate(self.mapped_cls_name.items()):
                self.recorder.tensorboard.add_scalar(
                    tag="{}_{:02d}_{}_Acc".format(mode, i, v), scalar_value=class_acc[i].item(), global_step=epoch)
                self.recorder.tensorboard.add_scalar(
                    tag="{}_{:02d}_{}_Recall".format(mode, i, v), scalar_value=class_recall[i].item(), global_step=epoch)
                self.recorder.tensorboard.add_scalar(
                    tag="{}_{:02d}_{}_IOU".format(mode, i, v), scalar_value=class_iou[i].item(), global_step=epoch)

            if epoch % self.settings.print_frequency == 0 and self.settings.dataset == "SemanticKitti":
                # img log
                for i in range(pcd_feature.size(1)):
                    self.recorder.tensorboard.add_image(
                        "{}_PCDFeature_{}".format(mode, i), pcd_feature[0, i:i+1].cpu(), epoch)

            log_str = ">>> {} Loss {:0.4f} Acc {:0.4f} IOU {:0.4F} Recall {:0.4f}".format(
                mode, loss_meter.avg, mean_acc.item(), mean_iou.item(), mean_recall.item())
            self.recorder.logger.info(log_str)

        result_metrics = {
            "Acc": mean_acc.item(),
            "IOU": mean_iou.item(),
            "Recall": mean_recall.item(),
            "last": 0
        }

        return result_metrics
