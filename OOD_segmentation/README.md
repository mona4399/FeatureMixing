# Multimodal OOD Segmentation with Feature Mixing

Code for the multimodal (LiDAR + camera) OOD segmentation experiments of
*Extremely Simple Multimodal Outlier Synthesis for Out-of-Distribution Detection and Segmentation* (NeurIPS 2025).

The code is built on the fusion framework of [PMF](https://github.com/ICEORY/PMF) (ResNet-34 camera stream and
SalsaNext LiDAR stream). An additional segmentation head is applied to the concatenated features of the two streams
(late fusion). Feature Mixing synthesizes multimodal outlier features by swapping `N` randomly selected feature
dimensions between the camera and the LiDAR features, and the prediction entropy of the outlier features is maximized
during training. At inference, the OOD score (MaxLogit by default) is computed from the logits of the fusion head.

## Folder structure

```bash
|--- pc_processor/                    # shared package (models, datasets, losses, metrics)
|    |--- dataset/
|    |    |--- semantic_kitti/         # SemanticKITTI parser and label configs (vehicle classes are OOD)
|    |    |--- nuScenes/               # nuScenes parser (10 classes), NuscenesOOD (vehicle classes -> class 10)
|    |    |--- kitti_carla/            # KITTI-CARLA parser (training data of the CARLA-OOD experiments, 15 classes)
|    |    |--- kitti_carla_ood/        # CARLA-OOD parser (OOD objects -> class 15)
|    |--- metrics/iou_eval.py          # closed-set mIoU and OOD metrics (FPR@95, AUROC, AUPR)
|    |--- models/pmf_net.py            # PMF with the additional fusion head
|--- tasks/
|    |--- process_semantickitti_fov/   # extract the front-view point clouds of SemanticKITTI
|    |--- pmf_ood_train/               # training (main.py, trainer.py, option.py, config_*.yaml)
|    |--- pmf_ood_eval_semantickitti/  # evaluation on SemanticKITTI (infer.py) and CARLA-OOD (infer_kc.py)
|    |--- pmf_ood_eval_nuscenes/       # evaluation on nuScenes (infer.py)
```

Feature Mixing and the entropy loss are implemented in the training loop of `tasks/pmf_ood_train/trainer.py`
(`feature_mixing` branches).

## Environment

```
conda create -n fm_seg python=3.8
conda activate fm_seg
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirement.txt
```

## Data preparation

**SemanticKITTI.** Download [SemanticKITTI](http://www.semantic-kitti.org/) (point clouds, labels and the `image_2`
color images of the KITTI odometry benchmark). Only the points inside the field of view of the front camera are used:
set the paths in `tasks/process_semantickitti_fov/create_fov_dataset.py` and run it to generate `semantic-kitti-fov`.
Sequences 00-07 and 09-10 are used for training and sequence 08 for validation. The classes car, bicycle, motorcycle,
truck and other-vehicle are OOD: they are marked by `learning_ignore` in
`pc_processor/dataset/semantic_kitti/semantic-kitti.yaml`, ignored during training and treated as unknown during
evaluation. The configs `semantic-kitti-ground.yaml`, `semantic-kitti-structure.yaml` and `semantic-kitti-nature.yaml`
define the other OOD class splits of the ablation (`ignore_class: "ground" | "structure" | "nature"`).

**nuScenes.** Download [nuScenes](https://www.nuscenes.org/) with the lidarseg annotations (`v1.0-trainval`). The
front camera (`CAM_FRONT`) is used. The classes bicycle, bus, car, construction_vehicle, trailer, truck and motorcycle
are OOD: they are mapped to the ignored class 0 for training (`Nuscenes` in
`pc_processor/dataset/nuScenes/dataset_nuscenes.py`, 9 known classes + 1 ignored) and to the unknown class 10 for
evaluation (`NuscenesOOD`).

**KITTI-CARLA / CARLA-OOD.** The model is trained on [KITTI-CARLA](https://npm3d.fr/kitti-carla) (Town01,
Town03-Town07 for training, Town02 for validation; 1,000 evenly sampled frames per town). The folder of each town
has to contain `frames/frame_XXXX.ply`, `images_rgb/XXXX_0.png`, `images_ss/XXXX_10.png` and `lidar_to_cam0.txt`.
The 15-class label mapping is given in `pc_processor/dataset/kitti_carla/kitti_carla_15.yaml`. The model is tested
on [CARLA-OOD](https://huggingface.co/datasets/Mona4399/CARLA_OOD): `data_root` is the folder that contains the
`CARLA_OOD` folder with `seq_0 ... seq_21` (each with `images_rgb/`, `images_ss/`, `lidar_ss/`) and
`lidar_to_cam0.txt`. The CARLA classes Static and Dynamic are the OOD objects and are mapped to the unknown class 15
(`pc_processor/dataset/kitti_carla_ood/kitti_carla_ood_15.yaml`).

## Training

Set `data_root` in the config file, then run (single GPU):

```
cd tasks/pmf_ood_train
```

SemanticKITTI (Late Fusion + Feature Mixing):

```
python main.py config_semantickitti_fm.yaml
```

A2D + Feature Mixing and xMUDA + Feature Mixing:

```
python main.py config_semantickitti_a2d_fm.yaml
python main.py config_semantickitti_xmuda_fm.yaml
```

The baselines without outlier synthesis use `config_semantickitti_lf.yaml`, `config_semantickitti_a2d.yaml` and
`config_semantickitti_xmuda.yaml`. The nuScenes (`config_nuscenes_*.yaml`) and KITTI-CARLA
(`config_kitti_carla_*.yaml`) experiments use the same commands. The log folder (checkpoints, code and logs) is
created in `experiments/`.

The method is selected in the config file:

| Method              | `late_fusion` | `late_fusion_xmuda` | `use_a2d` | `feature_mixing` | `use_mixup` | `gamma`          | `tau`        |
| ------------------- | ------------- | ------------------- | --------- | ---------------- | ----------- | ---------------- | ------------ |
| Late Fusion         | true          | false               | false     | false            | false       | -                | -            |
| Late Fusion + FM    | true          | false               | false     | true             | false       | entropy loss     | -            |
| Late Fusion + Mixup | true          | false               | false     | false            | true        | entropy loss     | -            |
| A2D                 | true          | false               | true      | false            | false       | A2D loss         | -            |
| A2D + FM            | true          | false               | true      | true             | false       | A2D loss         | entropy loss |
| xMUDA               | false         | true                | false     | false            | false       | xMUDA loss       | -            |
| xMUDA + FM          | false         | true                | false     | true             | false       | xMUDA loss       | entropy loss |

`num_mixing` is the number `N` of swapped feature dimensions. The loss weights used for the experiments
(entropy loss `gamma_1`, A2D / xMUDA loss `gamma_2`, number of mixed dimensions `N`) are set in the config files:

| Dataset       | batch size | LF + FM (`gamma_1`, `N`) | A2D (`gamma_2`) | A2D + FM (`gamma_2`, `gamma_1`, `N`) | xMUDA (`gamma_2`) | xMUDA + FM (`gamma_2`, `gamma_1`, `N`) |
| ------------- | ---------- | ------------------------ | --------------- | ------------------------------------ | ----------------- | -------------------------------------- |
| SemanticKITTI | 4          | 3.0, 10                  | 1.0             | 1.0, 3.0, 10                         | 0.5               | 0.5, 3.0, 10                           |
| nuScenes      | 3          | 1.0, 8                   | 1.0             | 1.0, 1.0, 8                          | 0.5               | 0.5, 3.0, 8                            |
| KITTI-CARLA   | 4          | 3.0, 8                   | 1.0             | 1.0, 1.0, 8                          | 0.5               | 0.5, 1.0, 8                            |

All models are trained for 50 epochs with a learning rate of 0.0005 (cosine schedule with one warm-up epoch).

## Evaluation

Set `data_root` and `pretrained_path` (the log folder of the trained model) in the config file, then run:

SemanticKITTI (validation sequence 08):

```
cd tasks/pmf_ood_eval_semantickitti
python infer.py config_semantickitti.yaml
```

CARLA-OOD (model trained on KITTI-CARLA):

```
cd tasks/pmf_ood_eval_semantickitti
python infer_kc.py config_carla_ood.yaml
```

nuScenes (validation split):

```
cd tasks/pmf_ood_eval_nuscenes
python infer.py config_nuscenes.yaml
```

The scripts report the closed-set metrics of the known classes (`IOU avg` is mIoU_c) and FPR@95, AUROC and AUPR of
the OOD segmentation at point level (3D eval) and at pixel level of the projected view (2D eval). The OOD score is
selected with `ood_score` (`maxlogit` by default; `msp`, `energy`, `entropy` and `gen` are also supported). The
results are written to `Eval-*/log/console.log` inside the log folder of the trained model.
