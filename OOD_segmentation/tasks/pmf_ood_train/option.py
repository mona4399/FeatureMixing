import os
import yaml
import sys
import shutil

sys.path.insert(0, "../../")

import pc_processor


class Option(object):
    def __init__(self, config_path):
        self.config_path = config_path
        self.config = yaml.safe_load(open(config_path, "r"))

        # ---------------------------- general options -----------------
        self.save_path = self.config["save_path"]  # log path
        self.seed = self.config["seed"]  # manually set RNG seed
        self.gpu = self.config["gpu"]  # GPU id to use, e.g. "0,1,2,3"
        self.rank = 0  # rank of distributed thread
        self.world_size = 1
        self.distributed = False
        self.n_gpus = len(self.gpu.split(","))  # number of GPUs to use by default
        self.dist_backend = "nccl"
        self.dist_url = "env://"

        self.print_frequency = self.config["print_frequency"]  # print frequency (default: 10)
        self.n_threads = self.config["n_threads"]  # number of threads used for data loading
        self.experiment_id = self.config["experiment_id"]  # identifier for experiment

        # --------------------------- data config ------------------------
        self.dataset = self.config["dataset"]
        self.nclasses = self.config["nclasses"]
        self.data_root = self.config["data_root"]
        self.has_label = self.config["has_label"]
        # --------------- train config ------------------------
        self.n_epochs = self.config["n_epochs"]  # number of total epochs
        self.batch_size = self.config["batch_size"]  # mini-batch size

        self.lr = self.config["lr"]  # initial learning rate
        self.warmup_epochs = self.config["warmup_epochs"]

        self.momentum = self.config["momentum"]
        self.weight_decay = self.config["weight_decay"]
        self.val_only = self.config["val_only"]
        self.is_debug = self.config["is_debug"]
        self.val_frequency = self.config["val_frequency"]

        # --------------------------- model options -----------------------
        self.lambda_ = self.config["lambda"]
        self.gamma = self.config["gamma"]
        self.tau = self.config["tau"]
        self.img_backbone = self.config["img_backbone"]
        self.base_channels = self.config["base_channels"]
        self.imagenet_pretrained = self.config["imagenet_pretrained"]

        # --------------------------- checkpoit model ----------------------
        self.checkpoint = self.config["checkpoint"]
        self.pretrained_model = self.config["pretrained_model"]
        self.append = self.config["append"]

        # --------------------------- fusion framework ---------------------
        self.late_fusion = self.config["late_fusion"]  # basic late fusion
        self.late_fusion_xmuda = self.config["late_fusion_xmuda"]  # late fusion + xMUDA cross-modal loss
        self.use_a2d = self.config["use_a2d"]  # late fusion + A2D loss
        self.use_hellinger = self.config["use_hellinger"]  # A2D with Hellinger distance instead of L1 distance
        assert self.late_fusion != self.late_fusion_xmuda, "select either late_fusion or late_fusion_xmuda"

        # --------------------------- outlier synthesis --------------------
        self.feature_mixing = self.config["feature_mixing"]  # Feature Mixing (ours)
        self.num_mixing = self.config["num_mixing"]  # N: number of swapped feature dimensions
        self.use_mixup = self.config["use_mixup"]  # Mixup baseline
        self.mixup_beta = self.config["mixup_beta"]
        assert not (self.feature_mixing and self.use_mixup), "select either feature_mixing or use_mixup"

        # OOD classes of SemanticKITTI: "vehicle" (default), "ground", "structure" or "nature"
        self.ignore_class = self.config["ignore_class"]

        if self.dataset == "kitti_carla":
            self.conf = self.config["conf"]

        self._prepare()

    def _prepare(self):
        # check settings
        batch_size = self.batch_size[0] * self.n_gpus
        # folder name: log_dataset_nettype_batchsize-lr__experimentID
        self.save_path = os.path.join(self.save_path, "log_{}_PMFNet-{}_bs{}-lr{}_{}_{}".format(
            self.dataset, self.img_backbone, batch_size, self.lr, self.experiment_id, self.append
        ))

    def check_path(self):
        if pc_processor.utils.is_main_process():
            if os.path.exists(self.save_path):
                print("file exist: {}".format(self.save_path))
                action = input("Select Action: d(delete) / q(quit): ").lower().strip()
                if action == "d":
                    shutil.rmtree(self.save_path)
                else:
                    raise OSError("Directory exits: {}".format(self.save_path))

            if not os.path.isdir(self.save_path):
                os.makedirs(self.save_path)
