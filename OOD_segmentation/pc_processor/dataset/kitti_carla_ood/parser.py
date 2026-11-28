import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from skimage import io
from plyfile import PlyData
import yaml
from . import config

class KCOODLoader(Dataset):
    def __init__(self, root_dir, conf, config_path, weather_condition = ["Clear"], return_uproj=True, transform=None): #["Fog","Clear","Cloudy","Rain","Night"]
        self.root_dir = root_dir
        self.weather_condition = weather_condition
        self.transform = transform
        self.samples = self._load_samples()#[:2]
        self.transformation_matrices = self.load_transformation_matrix()
        self.return_uproj = return_uproj
        # check file exists
        if os.path.isfile(config_path):
            self.data_config = yaml.safe_load(open(config_path, "r"))
        else:
            raise ValueError("config file not found: {}".format(config_path))

        if os.path.isdir(self.root_dir):
            print("Dataset found: {}".format(self.root_dir))
        else:
            raise ValueError("dataset not found: {}".format(self.root_dir))
        
        self.augmentor, self.img_jitter, self.aug_ops, self.pad, self.img_h, self.img_w= config.setup_augmentation(conf, is_train=False)
        self.color_map, self.sem_color_lut, self.sem_color_inv_map, self.class_map_lut, \
            self.class_map_lut_inv, self.cls_freq, self.mapped_cls_name \
            =config.load_config(config_path)

    def _load_samples(self):
        samples = []
        for weather_condition in os.listdir(self.root_dir):
            weather_path = os.path.join(self.root_dir, weather_condition)
            if os.path.isdir(weather_path):
                total_samples_in_weather = 0 
                for seq in os.listdir(weather_path):
                    seq_path = os.path.join(weather_path, seq)
                    if os.path.isdir(seq_path):
                        rgb_path = os.path.join(seq_path, 'images_rgb')
                        ss_path = os.path.join(seq_path, 'images_ss')
                        lidar_path = os.path.join(seq_path, 'lidar_ss')

                        # Collect paths for all files in the sequence
                        rgb_files = [os.path.join(rgb_path, f) for f in sorted(os.listdir(rgb_path)) if os.path.isfile(os.path.join(rgb_path, f))]
                        ss_files = [os.path.join(ss_path, f) for f in sorted(os.listdir(ss_path)) if os.path.isfile(os.path.join(ss_path, f))]
                        lidar_files = [os.path.join(lidar_path, f) for f in sorted(os.listdir(lidar_path)) if os.path.isfile(os.path.join(lidar_path, f))]
                        
                        # Ensure files are matched by index (assuming file ordering is correct)
                        zipped_files = list(zip(rgb_files, ss_files, lidar_files))
                        zipped_files = [t for t in zipped_files if all(t)]  # Check if all elements in the tuple exist
                        
                        samples.extend(zipped_files)
                        total_samples_in_weather += len(zipped_files)
                        
                        # Print number of files in the current sequence
                        print(f"In {weather_condition}-{seq}: #Samples: {len(zipped_files)}")
                        
                # Print total number of samples in each weather condition
                print(f"Total samples in {weather_condition}: {total_samples_in_weather}")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Retrieve a single sample from the dataset.
        
        Args:
            idx (int): Index of the data sample to retrieve.
        """
        rgb_file, ss_file, lidar_file = self.samples[idx]

        # Load the image_rgb, image_ss and LiDAR data
        
        image = Image.open(rgb_file) 

        self.imgwidth, self.imgheight = image.size
        image = image.resize((self.img_w, self.img_h), Image.LANCZOS)
        
        image = np.array(image).astype(np.float32) / 255.0 
        
        img_label = io.imread(ss_file)[:, :, :3] 
        color_map = self.create_color_map(self.color_map)
        label_image = self.rgb_to_label(img_label, color_map)
        img_label = self.labelMapping(label_image) #map to 0, 1-20, -1

        pointcloud, sem_label = self.loadDataByIndex(lidar_file)
        pointcloud[:, 1] = -pointcloud[:, 1] 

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
        # image_label_tensor = torch.from_numpy(img_label)

        proj_tensor = torch.cat( #[9, H, W]
            (proj_depth_tensor.unsqueeze(0), #lidar1 #[H, W, 1]
             proj_xyz_tensor.permute(2, 0, 1), #lidar3 #[H, W, 3]
             image_tensor.permute(2, 0, 1), #image3   #[H, W, 3]
             proj_mask_tensor.float().unsqueeze(0),
             proj_label_tensor.float().unsqueeze(0),
             ), dim=0) #image_label_tensor.float().unsqueeze(0)
        
        if self.return_uproj:#infer
            proj_tensor = self.aug_ops(proj_tensor)
            return proj_tensor[:7], proj_tensor[7], proj_tensor[8], torch.from_numpy(x_data), torch.from_numpy(
                y_data), torch.from_numpy(depth), sem_label[keep_mask], img_label, keep_poincloud, label_origin
        else:
            # train
            proj_tensor = self.aug_ops(proj_tensor) 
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

    def load_transformation_matrix(self):
        # the calibration file is searched in the dataset root, in its sub-folders and finally next to this file
        candidates = [os.path.join(self.root_dir, 'lidar_to_cam0.txt')]
        candidates += [os.path.join(self.root_dir, d, 'lidar_to_cam0.txt') for d in sorted(os.listdir(self.root_dir))]
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lidar_to_cam0.txt'))
        filepath = [f for f in candidates if os.path.isfile(f)][0]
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