import numpy as np
import sys
import os
current_dir = os.path.dirname(__file__)
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from preprocess import augmentor
from torchvision import transforms
import yaml

def load_config(data_config):
    with open(data_config, 'r') as f:
        data_config = yaml.safe_load(f)

    # get color map
    color_map = data_config["color_map"]
    max_sem_key = 0
    for k, v in color_map.items():
        if k + 1 > max_sem_key:
            max_sem_key = k + 1
    sem_color_lut = np.zeros((max_sem_key + 100, 3), dtype=np.float32)
    for k, v in color_map.items():
        sem_color_lut[k] = np.array(v, np.float32) / 255.0

    sem_color_inv_map = data_config["color_map_inv"]
    max_sem_key = 0
    for k, v in sem_color_inv_map.items():
        if k + 1 > max_sem_key:
            max_sem_key = k + 1
    sem_color_lut_inv = np.zeros((max_sem_key + 100, 3), dtype=np.float32)
    for k, v in sem_color_inv_map.items():
        sem_color_lut_inv[k] = np.array(v, np.float32) / 255.0

    # get learning class map
    # map unused classes to used classes
    learning_map = data_config["learning_map"]
    max_key = 0
    for k, v in learning_map.items():
        if k > max_key:
            max_key = k
    # +100 hack making lut bigger just in case there are unknown labels
    class_map_lut = np.zeros((max_key + 100), dtype=np.int32)
    for k, v in learning_map.items():
        class_map_lut[k] = v
    # learning map inv
    learning_map = data_config["learning_map_inv"]
    max_key = 0
    for k, v in learning_map.items():
        if k > max_key:
            max_key = k
    # +100 hack making lut bigger just in case there are unknown labels
    class_map_lut_inv = np.zeros((max_key + 100), dtype=np.int32)
    for k, v in learning_map.items():
        class_map_lut_inv[k] = v

    # compute ignore class by content ratio #bug:need to save content ratio, rather use directly
    cls_content = data_config["content"]
    content = np.zeros(len(data_config["learning_map_inv"]), dtype=np.float32)
    for cl, freq in cls_content.items():
        x_cl = class_map_lut[cl]
        content[x_cl] += freq 
    
    cls_freq = content
    

    mapped_cls_name = data_config["mapped_class_name"]
    return color_map, sem_color_lut, sem_color_inv_map, class_map_lut, class_map_lut_inv, cls_freq, mapped_cls_name

def setup_augmentation(conf, is_train):
    with open(conf, 'r') as f:
        conf = yaml.safe_load(f)
    augment_config = conf['augmentation']
    projection_config = conf['sensor']
    
    augment_params, augmentor_instance, img_jitter, aug_ops = None, None, None, None

    if is_train:
        augment_params = augmentor.AugmentParams()
        augment_params.setFlipProb(
            p_flipx=augment_config['p_flipx'], p_flipy=augment_config['p_flipy'])
        augment_params.setTranslationParams(
            p_transx=augment_config['p_transx'], trans_xmin=augment_config['trans_xmin'], 
            trans_xmax=augment_config['trans_xmax'], p_transy=augment_config['p_transy'], 
            trans_ymin=augment_config['trans_ymin'], trans_ymax=augment_config['trans_ymax'],
            p_transz=augment_config['p_transz'], trans_zmin=augment_config['trans_zmin'], 
            trans_zmax=augment_config['trans_zmax'])
        augment_params.setRotationParams(
            p_rot_roll=augment_config['p_rot_roll'], rot_rollmin=augment_config['rot_rollmin'], 
            rot_rollmax=augment_config['rot_rollmax'], p_rot_pitch=augment_config['p_rot_pitch'], 
            rot_pitchmin=augment_config['rot_pitchmin'], rot_pitchmax=augment_config['rot_pitchmax'],
            p_rot_yaw=augment_config['p_rot_yaw'], rot_yawmin=augment_config['rot_yawmin'], 
            rot_yawmax=augment_config['rot_yawmax'])
        augmentor_instance = augmentor.Augmentor(augment_params)

        img_jitter = transforms.ColorJitter(*augment_config["img_jitter"])

        h_pad = projection_config["h_pad"]
        w_pad = projection_config["w_pad"]
        pad = transforms.Pad((w_pad, h_pad))
        img_h = projection_config['proj_ht'] - 2 * h_pad  
        img_w = projection_config['proj_wt'] - 2 * w_pad
        print("img_h, img_w:", img_h, img_w) #242 346 #256 352 all false
        aug_ops = transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
            # transforms.RandomCrop(size=
            transforms.CenterCrop(
                (img_h, img_w))
                ])
    else:
        h_pad = 0
        w_pad = 0
        pad = transforms.Pad((w_pad, h_pad))
        img_h = projection_config['proj_ht'] - 2 * h_pad  
        img_w = projection_config['proj_wt'] - 2 * w_pad
        aug_ops = transforms.Compose([
            transforms.CenterCrop((img_h,img_w))])
            # transforms.Resize((img_h, img_w))])

    return augmentor_instance, img_jitter, aug_ops, pad, img_h, img_w

def check_dataset_directory(is_train, root_dir):
        # Determine the dataset type based on whether it is training or validation
        dataset_type = "Training" if is_train else "Validation"

        # Check if the dataset directory exists at the specified root directory
        if os.path.isdir(root_dir):
            print(f"{dataset_type} dataset found: {root_dir}")
        else:
            raise ValueError(f"{dataset_type} dataset not found: {root_dir}")