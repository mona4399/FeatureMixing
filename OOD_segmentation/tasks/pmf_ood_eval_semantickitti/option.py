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
        self.save_path = self.config["pretrained_path"]  # log path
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
        self.is_debug = self.config["is_debug"]

        # --------------------------- data config ------------------------
        self.dataset = self.config["dataset"]
        self.n_classes = self.config["nclasses"]
        self.data_root = self.config["data_root"]
        self.has_label = self.config["has_label"]

        # --------------------------- model options -----------------------
        self.base_channels = self.config["base_channels"]
        self.img_backbone = self.config["img_backbone"]
        self.imagenet_pretrained = self.config["imagenet_pretrained"]

        # --------------------------- checkpoit model ----------------------
        self.pretrained_model = os.path.join(self.config["pretrained_path"], "checkpoint", self.config["best_model"])

        self.late_fusion = self.config["late_fusion"]
        self.late_fusion_xmuda = self.config["late_fusion_xmuda"]
        self.softmax = self.config["softmax"]

        # OOD score: maxlogit (default), msp, energy, entropy or gen
        self.ood_score = self.config["ood_score"]

        # OOD classes of SemanticKITTI: "vehicle" (default), "ground", "structure" or "nature"
        self.ignore_class = self.config["ignore_class"]

        if self.dataset == "kitti_carla_ood":
            self.conf = self.config["conf"]

        self._prepare()

    def _prepare(self):
        # ---- check params
        # --------------------------------
        if not os.path.isdir(self.save_path):
            raise ValueError("pretrained model is required, please train your model first. Path not exist: {}".format(self.save_path))

        if self.config["post"]["KNN"]["use"]:
            knn_str = "KNN-{}".format(self.config["post"]["KNN"]["params"]["search"])
        else:
            knn_str = "noKNN"
        self.save_path = os.path.join(self.save_path, "Eval-{}-PMFNet-{}-{}-{}-{}".format(
            self.dataset, self.config["best_model"].strip(".pth"), knn_str, self.ood_score, self.experiment_id
        ))

    def check_path(self):
        if pc_processor.utils.is_main_process():
            if os.path.exists(self.save_path):
                print("file exist: {}".format(self.save_path))
                shutil.rmtree(self.save_path)

            if not os.path.isdir(self.save_path):
                os.makedirs(self.save_path)
