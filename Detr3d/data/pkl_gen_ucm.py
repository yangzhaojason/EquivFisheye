import pickle
import argparse
import os
import numpy as np
import yaml
import tqdm

EGO_IN_IMU_AXIS = np.array([0.71404395, 0.29819962, -1.07191892, 0])

parser = argparse.ArgumentParser(description='generate your data a .pkl file to use in the project.')
# parser.add_argument('--meta', type=str)
# parser.add_argument('--img', type=str, help='image directory of your dataset.')
# parser.add_argument('--occ', type=str, help='occ directory of your data.')
# parser.add_argument('--dataset', type=str, help='name of your dataset.')
parser.add_argument('--config', default='pkl_gen_cfg.yaml',type=str)

token_get = lambda x : x.split('/')[-2].split('_')[-2] + x.split('/')[-1].split('.')[-2]
# img_token_get = lambda x : x.split('/')[-4].split('_')[-2] + x.split('/')[-1].split('.')[-2]


cam_intrinsic = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]],dtype=np.float32) # identity matrix
# lidar2cam_0 =  np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],dtype=np.float32)
# lidar2cam_1 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
# lidar2cam_2 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
# lidar2cam_3 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
imu2cam_0 = np.linalg.inv(np.array([0.9995185086, 0.0041276589, -0.0307524527, 0.7264036936,
                    -0.0307926666, 0.0100608424, -0.9994751579, -0.1499658517,
                    -0.0038160970, 0.9999408692, 0.0101830998, -1.0686400091,
                    0, 0, 0, 1], dtype=np.float32).reshape(4, 4))

imu2cam_1 = np.linalg.inv(np.array([-0.9996821702, 0.0005703407, -0.0252038325, 0.7016842127,
                    -0.0252033830, 0.0007820814, 0.9996820384, 0.7463650950,
                    0.0005898709, 0.9999995315, -0.0007674583, -1.0751978255,
                    0, 0, 0, 1], dtype=np.float32).reshape(4, 4))
lidar2cam_0 = imu2cam_0
lidar2cam_1 = imu2cam_1

lidar2cam_0[:, 3] -= EGO_IN_IMU_AXIS
lidar2cam_1[:, 3] -= EGO_IN_IMU_AXIS



def pkl_gen(occ_list, img_list, pkl_name, metadata, output_dir):
    # info
    infos = []
    img_tokens = list(map(img_token_get, img_list)) # pure name
    occ_tokens = list(map(token_get, occ_list)) # pure name

    for i, occ_token_i in enumerate(tqdm.tqdm(occ_tokens)):
        if not occ_token_i in img_tokens:
            continue
        img_idx_i = img_tokens.index(occ_token_i)
        occ_path_i = occ_list[i]
        img_path_i = img_list[img_idx_i]
        # TODO
        timestamp_i=-1
        ucm_parameter_0 = {
                'xi': 2.2134047507854890e+00,
                'k1': 1.6798235660113681e-02,
                'k2': 1.6548773243373522e+00,
                'p1': 4.2223943394772046e-04,
                'p2': 4.2462134260997584e-04,
                'gamma1': 1.3363220825849971e+03,
                'gamma2': 1.3357883350012958e+03,
                'u0': 7.1694323510126321e+02,
                'v0': 7.0576498308221585e+02
        }
        ucm_parameter_1 = {
                'xi': 2.5535139132482758e+00,
                'k1': 4.9370396274089505e-02,
                'k2': 4.5068455478645308e+00,
                'p1': 1.3477698472982495e-03,
                'p2': -7.0340482615055284e-04,
                'gamma1': 1.4854388981875156e+03,
                'gamma2': 1.4849477411748708e+03,
                'u0': 6.9888316784030962e+02,
                'v0': 6.9814541887723055e+02
        }
        num_lidar_pts_i = np.array([-1])
        gt_bboxes_i = np.array([[0, 0, 0, 0, 0, 0, 0]])
        gt_names_i = np.array(['fake'])
        gt_velocity_i = np.array([[0, 0]])
        CAM_0 = {'data_path' : img_path_i,'cam_intrinsic' : cam_intrinsic,
                                         'lidar2cam' : lidar2cam_0, 
                                         'ucm_param' : ucm_parameter_0}

        CAM_1 = {'data_path' : str.replace(img_path_i, "image_02", "image_03"),
                 'cam_intrinsic' : cam_intrinsic,
                 'lidar2cam' : lidar2cam_1, 
                 'ucm_param' : ucm_parameter_1}

        cams_i = {'CAM_0' : CAM_0,
                  'CAM_1': CAM_1}

        infos_i = {'occ_path' : occ_path_i,
                            'timestamp' : timestamp_i,
                            'token' : occ_token_i,
                            'num_lidar_pts' : num_lidar_pts_i,
                            'gt_velocity' : gt_velocity_i,
                            'gt_boxes' : gt_bboxes_i,
                            'gt_names' : gt_names_i,
                            'cams' : cams_i}
        infos.append(infos_i)
    data = {'metadata' : metadata,
                    'infos' : infos}
                    
    with open(output_dir + '/' + pkl_name + '.pkl', 'wb') as f:
        pickle.dump(data, f)


            

# args = parser.parse_args()
# if __name__ == '__main__':
#     cfg_path = args.config
#     with open(cfg_path) as f:
#         cfg = yaml.safe_load(f)

#     img_paths = cfg['img_paths']
#     occ_paths = cfg['occ_paths']
#     output_dir = cfg['output_dir']
#     # meta data
#     metadata = {'version' : cfg['version']}
#     train_proportion = cfg['train_proportion']

  
#     img_list = []
#     occ_list = []

#     for i, occ_path in enumerate(occ_paths):
#         img_path = os.path.join(img_paths[i], 'image_02/data_rgb')
#         occ_list_i = os.listdir(occ_path)
#         img_list_i = os.listdir(img_path)
       
#         occ_list_i = [os.path.join(occ_path, occ_name) for occ_name in occ_list_i]
#         img_list_i = [os.path.join(img_path, img_name) for img_name in img_list_i]
        
#         occ_list.extend(occ_list_i)
#         img_list.extend(img_list_i)
    
#     occ_list.sort(key=lambda x : int(x.split('/')[-1].split('.')[0]))
#     ##################
#     np.random.seed(42)
#     ##################
#     shuffled_indices = np.random.permutation(len(occ_list))
#     train_size = int(len(occ_list) * train_proportion)
#     val_size = len(occ_list) - train_size
#     train_indices = shuffled_indices[:train_size]
#     val_indices = shuffled_indices[train_size:]
#     train_list = [occ_list[train_indices[i]] for i in range(train_size)]
#     val_list = [occ_list[val_indices[i]] for i in range(val_size)]
#     print(train_list[0])
#     print(img_list[0])
#     print('train:')
#     pkl_gen(train_list, img_list, cfg['dataset_name'] + '-train', metadata, output_dir)
#     print('val:')
#     pkl_gen(val_list, img_list, cfg['dataset_name'] + '-val', metadata, output_dir)



    
from tqdm import tqdm
            

args = parser.parse_args()
if __name__ == '__main__':
    cfg_path = args.config
    with open(cfg_path) as fd:
        cfg = yaml.safe_load(fd)

    img_paths = cfg['img_paths']
    bbox_paths = cfg['bbox_paths']
    # meta data
    metadata = {'version' : cfg['version']}
    train_proportion = cfg['train_proportion']
    output_dir = cfg['output_dir']

    img_lists = []
    bboxes_list = []
    for i, bboxes_path_i in enumerate(bbox_paths):
        img_path = img_paths[i]
        img_list_i = os.listdir(img_path)
        img_list_i = [os.path.join(img_path, img_name) for img_name in img_list_i]
        bboxes_list.append(bboxes_path_i)
        img_lists.append(img_list_i)

    infos = []
    for bboxes_path, imgs in tqdm(zip(bboxes_list, img_lists)):
        img_idxs = list(map(lambda name : int(name.split('.')[0].split('/')[-1]), imgs))
        with open(bboxes_path, 'rb') as fd:
            bboxes_dict = pickle.load(fd)

        for frame_id, bboxes in bboxes_dict.items():
            if int(frame_id) in img_idxs:
                img_idx = img_idxs.index(int(frame_id))
            else:
                continue
            img_path = imgs[img_idx]
            
            token = token_get(img_path)
 
            timestamp=-1
            bboxes_entries = bboxes['bboxes']
            if bboxes_entries == []:
                continue

            gt_bboxes = np.array([np.array(entry['data']) for entry in bboxes_entries])
            gt_names = np.array([np.array(entry['label']) for entry in bboxes_entries])
            
            # matrix for data augumentation
            # work around
            cam_intrinsic = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) # identity matrix
            lidar2cam =  np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
            num_lidar_pts = np.array([200 for _ in range(len(gt_bboxes))])
            # gt_bboxes = np.array([[0, 0, 0, 0, 0, 0, 0]])
            # gt_names = np.array(['fake'])
            gt_velocity = np.array([np.array([0, 0]) for _ in range(len(gt_bboxes))])
            # CAM_PANO = {'data_path' : img_path,
            #                                 'cam_intrinsic' : cam_intrinsic,
            #                                 'lidar2cam' : lidar2cam}
            # cams = {'CAM_PANO' : CAM_PANO}
            # info = {
            #                     'timestamp' : timestamp,
            #                     'token' : token,
            #                     'num_lidar_pts' : num_lidar_pts,
            #                     'gt_velocity' : gt_velocity,
            #                     'gt_boxes' : gt_bboxes,
            #                     'gt_names' : gt_names,
            #                     'cams' : cams}
        ucm_parameter_0 = {
                'xi': 2.2134047507854890e+00,
                'k1': 1.6798235660113681e-02,
                'k2': 1.6548773243373522e+00,
                'p1': 4.2223943394772046e-04,
                'p2': 4.2462134260997584e-04,
                'gamma1': 1.3363220825849971e+03,
                'gamma2': 1.3357883350012958e+03,
                'u0': 7.1694323510126321e+02,
                'v0': 7.0576498308221585e+02
        }
        ucm_parameter_1 = {
                'xi': 2.5535139132482758e+00,
                'k1': 4.9370396274089505e-02,
                'k2': 4.5068455478645308e+00,
                'p1': 1.3477698472982495e-03,
                'p2': -7.0340482615055284e-04,
                'gamma1': 1.4854388981875156e+03,
                'gamma2': 1.4849477411748708e+03,
                'u0': 6.9888316784030962e+02,
                'v0': 6.9814541887723055e+02
        }

        CAM_0 = {'data_path' : img_path,'cam_intrinsic' : cam_intrinsic,
                                         'lidar2cam' : lidar2cam_0, 
                                         'ucm_param' : ucm_parameter_0}

        CAM_1 = {'data_path' : str.replace(img_path, "image_02", "image_03"),
                 'cam_intrinsic' : cam_intrinsic,
                 'lidar2cam' : lidar2cam_1, 
                 'ucm_param' : ucm_parameter_1}

        cams = {'CAM_0' : CAM_0,
                  'CAM_1': CAM_1}

        info = {'occ_path' : occ_path,
                            'timestamp' : timestamp,
                            'token' : token,
                            'num_lidar_pts' : num_lidar_pts,
                            'gt_velocity' : gt_velocity,
                            'gt_boxes' : gt_bboxes,
                            'gt_names' : gt_names,
                            'cams' : cams}
            infos.append(info)
    
    
   


    ##################
    np.random.seed(42)
    ##################
    shuffled_indices = np.random.permutation(len(infos))
    train_size = int(len(infos) * train_proportion)
    val_size = len(infos) - train_size
    train_indices = shuffled_indices[:train_size]
    val_indices = shuffled_indices[train_size:]
    train_infos = [infos[train_indices[i]] for i in range(train_size)]
    val_infos = [infos[val_indices[i]] for i in range(val_size)]
    

    data_train = {'metadata' : metadata,
                        'infos' : train_infos}

    with open(output_dir + '/' + 'train.pkl', 'wb') as fd :
        pickle.dump(data_train, fd)

    data_val = {'metadata' : metadata,
                        'infos' : val_infos}

    with open(output_dir + '/' + 'val.pkl', 'wb') as fd :
        pickle.dump(data_val, fd)
    

