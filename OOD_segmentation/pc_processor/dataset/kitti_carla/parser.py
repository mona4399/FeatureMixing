import os
import numpy as np
from PIL import Image
from plyfile import PlyData
import torch
from skimage import io

from . import config

class KITTICARLA:
    def __init__(self, root_dir, conf, config_path, is_train=True, return_uproj=False):
        self.root_dir = root_dir
        self.is_train = is_train      
        self.transformation_matrices = None
        train_towns = ['01','03','04','05','06','07']
        val_towns = ['02']
        self.train_towns = ['Town' + town.zfill(2) for town in train_towns]
        self.val_towns = ['Town' + town.zfill(2) for town in val_towns]
        self.active_towns = self.train_towns if is_train else self.val_towns
        self.return_uproj = return_uproj

        # Call the external setup_augmentation function
        self.augmentor, self.img_jitter, self.aug_ops, self.pad, self.img_h, self.img_w= config.setup_augmentation(conf, is_train)

        self.samples = self._load_samples()#[:10]
        # check file exists
        config.check_dataset_directory(is_train, root_dir)
               
        # load config 
        self.color_map, self.sem_color_lut, self.sem_color_inv_map, self.class_map_lut, \
            self.class_map_lut_inv, self.cls_freq, self.mapped_cls_name \
            =config.load_config(config_path)

    def __len__(self):
        return len(self.samples)
    
    def _load_samples(self):
        """
        Load dataset samples from each town's subdirectory structure.
        """
        samples = []
        # Iterate over each town folder
        total_samples_loaded = 0
        for town in os.listdir(self.root_dir):
            if town in self.active_towns:
                town_path = os.path.join(self.root_dir, town)
                if os.path.isdir(town_path):
                    town_samples_count, samples = self._process_town_directory(town_path, samples)
                    print(f"Loaded {town_samples_count} samples from {town}")
                    total_samples_loaded += town_samples_count
        print(f"Total samples loaded from {self.active_towns}: {total_samples_loaded}")
        return samples
    
    def _process_town_directory(self, town_path, samples):
        """
        Process each individual town directory for sample data.
        """
        lidar_path = os.path.join(town_path, 'frames')
        rgb_path = os.path.join(town_path, 'images_rgb')
        ss_path = os.path.join(town_path, 'images_ss')
        self.transformation_matrices = self.load_transformation_matrix(town_path)

        rgb_files = [f for f in os.listdir(rgb_path) if f.endswith('_0.png')]
        town_samples_count = 0

        for rgb_file in rgb_files:
            base_name = rgb_file[:-6]  # Strip '_0.png'
            ss_file = os.path.join(ss_path, f"{base_name}_10.png")
            lidar_file = os.path.join(lidar_path, f"frame_{base_name}.ply")

            if os.path.exists(ss_file) and os.path.exists(lidar_file):
                samples.append((os.path.join(rgb_path, rgb_file), ss_file, lidar_file))
                town_samples_count += 1

        return town_samples_count, samples
      
    def __getitem__(self, idx):
        rgb_file, ss_file, lidar_file = self.samples[idx]
        image = Image.open(rgb_file)      
        if self.is_train:
            image = self.img_jitter(image)
        # Resize the image to the specified dimensions
        image = image.resize((self.img_w, self.img_h), Image.LANCZOS)
        image = np.array(image).astype(np.float32) / 255.0    

        img_label = io.imread(ss_file)[:, :, :3] 
        color_map = self.create_color_map(self.color_map)
        label_image = self.rgb_to_label(img_label, color_map)
        img_label = self.labelMapping(label_image) #map to 0, 1-20

        # print(lidar_file)
        pointcloud, sem_label = self.loadDataByIndex(lidar_file) #(132840, 3) (132840,)

        img_h, img_w = image.shape[:2]
        mapped_pointcloud, keep_mask = self.mapLidar2Camera( #(25561, 3) (132840,)
            pointcloud, self.img_h, self.img_w)#
        x_data = mapped_pointcloud[:, 0].astype(np.int32) # u
        y_data = mapped_pointcloud[:, 1].astype(np.int32) # v (25561,) (25561,)

        # compute image view pointcloud feature
        depth = np.linalg.norm(pointcloud[:, :3], 2, axis=1) #(132840,)
        keep_poincloud = pointcloud[keep_mask]# (25561, 3)
        
        # Initialize feature maps
        proj_xyz = np.zeros((self.img_h, self.img_w, 3), dtype=np.float32) ##[H, W, 3] #(256, 352, 3) #(1024, 1392, 3)
        proj_depth = np.zeros((self.img_h, self.img_w), dtype=np.float32)
        proj_label = np.zeros((self.img_h, self.img_w), dtype=np.int32)
        proj_mask = np.zeros((self.img_h, self.img_w), dtype=np.int32)
        label_origin = sem_label[keep_mask]

        proj_xyz[y_data, x_data] = keep_poincloud
        proj_depth[y_data, x_data] = depth[keep_mask]
        proj_label[y_data, x_data] = self.labelMapping(sem_label[keep_mask])             
        proj_mask[y_data, x_data] = 1 

        # convert data to tensor
        image_tensor = torch.from_numpy(image[:, :, :3])
        proj_depth_tensor = torch.from_numpy(proj_depth)
        proj_xyz_tensor = torch.from_numpy(proj_xyz)
        proj_label_tensor = torch.from_numpy(proj_label)
        proj_mask_tensor = torch.from_numpy(proj_mask)

        proj_tensor = torch.cat( #[9, H, W]
            (proj_depth_tensor.unsqueeze(0), #lidar1 #[H, W, 1]
             proj_xyz_tensor.permute(2, 0, 1), #lidar3 #[H, W, 3]
             image_tensor.permute(2, 0, 1), #image3   #[H, W, 3]
             proj_mask_tensor.float().unsqueeze(0),
             proj_label_tensor.float().unsqueeze(0)), dim=0)
        
        if self.return_uproj:#infer
            proj_tensor = self.aug_ops(proj_tensor)
            return proj_tensor[:7], proj_tensor[7], proj_tensor[8], torch.from_numpy(x_data), torch.from_numpy(
                y_data), torch.from_numpy(depth), sem_label[keep_mask], img_label, keep_poincloud, label_origin
        else:
            # train
            proj_tensor = self.aug_ops(proj_tensor) #以 50% 的概率随机水平翻转图像;随机旋转图像，旋转角度在 -15 到 +15 度之间; 随机裁剪图像。
            if not proj_tensor[7].any(): 
                print("check2 All proj_tensor[7] values are False.")
            if not proj_tensor[8].any(): 
                print("check2 All proj_tensor[8] values are False.")
            proj_tensor = self.pad(proj_tensor)
            if not proj_tensor[7].any(): 
                print("check3 All proj_tensor[7] values are False.")
            if not proj_tensor[8].any(): 
                print("check3 All proj_tensor[8] values are False.")
            return proj_tensor[:7], proj_tensor[7], proj_tensor[8]

    def loadDataByIndex(self, file_path):
        plydata = PlyData.read(file_path)
        x = plydata['vertex']['x']
        y = plydata['vertex']['y']
        z = plydata['vertex']['z']
        semantic = plydata['vertex']['semantic']
        pcd =  np.stack((x, y, z), axis=-1) 
        sem_label = np.array(semantic)
        return pcd, sem_label
    
    def labelMapping(self, label):
        label = self.class_map_lut[label] 
        return label

    def mapLidar2Camera(self, pointcloud, img_h, img_w):
        # Camera FOV and focal length calculation
        fov_rad = np.deg2rad(72)  # FOV = 72 degrees
        focal_length = 0.5 * img_w / np.tan(0.5 * fov_rad)
        K = np.array([[focal_length, 0, img_w / 2],
                    [0, focal_length, img_h / 2],
                    [0, 0, 1]])  # Camera intrinsic matrix
        # Filter points in front of the LiDAR sensor
        keep_mask = pointcloud[:, 0] > 0
        if not np.any(keep_mask):
            raise ValueError("No points in front of LiDAR.")
        
        # Transform LiDAR points to camera space
        lidar_points = pointcloud[keep_mask]
        lidar_points_homogeneous = np.hstack((lidar_points, np.ones((lidar_points.shape[0], 1))))
        camera_points_homogeneous = lidar_points_homogeneous @ self.transformation_matrices.T
        camera_points = camera_points_homogeneous[:, :3] #(N x 3)

        in_front_of_camera = camera_points[:, 0] > 0
        camera_points = camera_points[in_front_of_camera]
        keep_mask[keep_mask] = in_front_of_camera
 
        camera_points = camera_points[:, [1, 2, 0]]
        camera_points[:, 0] = -camera_points[:, 0] 
        camera_points[:, 1] = -camera_points[:, 1] 
        if camera_points.shape[0] == 0:
            raise ValueError("All points are behind the camera.")
       
        # Project points onto the image plane
        image_points_homogeneous = camera_points @ K.T

        # Normalize homogeneous coordinates to get 2D image points
        image_points = image_points_homogeneous
        image_points[:, :2] = image_points_homogeneous[:, :2] / image_points_homogeneous[:, 2:3]
        
        # Filter out points that are outside the image boundaries
        u_within_bounds = (image_points[:, 0] >= 0) & (image_points[:, 0] < img_w) 
        v_within_bounds = (image_points[:, 1] >= 0) & (image_points[:, 1] < img_h)

        within_bounds = u_within_bounds & v_within_bounds
        keep_mask[keep_mask] = within_bounds
        if not np.any(keep_mask):
            raise ValueError("No points in keep_mask is true")
        return image_points[within_bounds], keep_mask

    def load_transformation_matrix(self, town_path):
        filepath = os.path.join(town_path, 'lidar_to_cam0.txt')
        with open(filepath, 'r') as file:
            lines = file.readlines()
            second_line = lines[1].strip()
        second_line = list(map(float, second_line.split()))
        T_lidar_to_cam0 = np.array(second_line).reshape(3, 4)
        Tr = np.identity(4)
        Tr[:3, :4] = T_lidar_to_cam0
        return Tr  
    
    def create_color_map(self, color_map_config):
        # Convert color map config to a dictionary with tuple keys
        return {tuple(value): key for key, value in color_map_config.items()}

    def rgb_to_label(self, image, color_map):
        # Flatten the image to make the conversion process easier
        flat_image = image.reshape(-1, 3)  # Assuming the image has no alpha channel

        # Create an empty label image
        label_image = np.zeros(flat_image.shape[0], dtype=int)

        # Map each RGB value to a label using the color map
        for rgb, label in color_map.items():
            # Create a mask where each pixel matches the RGB
            mask = np.all(flat_image == np.array(rgb, dtype=np.uint8), axis=1)
            label_image[mask] = label

        # Reshape label image back to the original image shape (height, width)
        return label_image.reshape(image.shape[:2])
