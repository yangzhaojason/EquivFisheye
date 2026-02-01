import pickle
import argparse
import os
import numpy as np
import yaml
import tqdm

parser = argparse.ArgumentParser(description='generate your data a .pkl file to use in the project.')
# parser.add_argument('--meta', type=str)
# parser.add_argument('--img', type=str, help='image directory of your dataset.')
# parser.add_argument('--occ', type=str, help='occ directory of your data.')
# parser.add_argument('--dataset', type=str, help='name of your dataset.')
parser.add_argument('--config', default='pkl_gen_cfg.yaml',type=str)

# token_get = lambda x : x.split('/')[-2].split('_')[-2] + x.split('/')[-1].split('.')[-2]
# img_token_get = lambda x : x.split('/')[-3].split('_')[-2] + x.split('/')[-1].split('.')[-2]
token_get = lambda x : x.split('/')[-3].split('_')[-2] + x.split('/')[-1].split('.')[-2]
        
# def pkl_gen(occ_list, img_list, pkl_name, metadata):
#     # info
#     infos = []
#     img_tokens = list(map(img_token_get, img_list)) # pure name
#     occ_tokens = list(map(token_get, occ_list)) # pure name

#     for i, occ_token_i in enumerate(tqdm.tqdm(occ_tokens)):
#         if not occ_token_i in img_tokens:
#             continue
#         img_idx_i = img_tokens.index(occ_token_i)
#         occ_path_i = occ_list[i]
#         img_path_i = img_list[img_idx_i]
#         # TODO
#         timestamp_i=-1
#         # matrix for data augumentation
#         # work around
#         cam_intrinsic = np.array([[512, 392.8714178452277, 0], [512, 0, 392.8714178452277], [1, 0, 0]],dtype=np.float32) # identity matrix
#         lidar2cam_0 =  np.array([[ 0.64278761,-0.76604444, 0.,  0.01235974],
#                                 [ 0.76604444,  0.64278761,  0.,-0.44816547        ],
#                                 [ 0.,          0.,          1.,0.00327891        ],
#                                 [0., 0., 0, 1]],dtype=np.float32)
#         lidar2cam_1 = np.array([[-0.64278761, -0.76604444, 0., 0.01235974],
#                                 [0.76604444, -0.64278761, 0., -0.44816547],
#                                 [0., 0., 1., 0.00327891],
#                                 [0., 0., 0, 1]], dtype=np.float32)
#         lidar2cam_2 = np.array([[0.64278761, 0.76604444, 0., -0.01235974],
#                                 [-0.76604444, 0.64278761, 0., 0.44816547],
#                                 [0., 0., 1., -0.00327891],
#                                 [0., 0., 0, 1]], dtype=np.float32)
#         lidar2cam_3 = np.array([[-0.64278761, 0.76604444, 0., -0.01235974],
#                                 [-0.76604444, -0.64278761, 0., 0.44816547],
#                                 [0., 0., 1., -0.00327891],
#                                 [0., 0., 0, 1]], dtype=np.float32)
#         num_lidar_pts_i = np.array([-1])
#         gt_bboxes_i = np.array([[0, 0, 0, 0, 0, 0, 0]])
#         gt_names_i = np.array(['fake'])
#         gt_velocity_i = np.array([[0, 0]])
#         CAM_0 = {'data_path' : img_path_i,'cam_intrinsic' : cam_intrinsic,
#                                          'lidar2cam' : lidar2cam_0}
#         CAM_1 = {'data_path': str.replace(img_path_i, "cam0", "cam1"),
#                  'cam_intrinsic': cam_intrinsic,
#                  'lidar2cam': lidar2cam_1}
#         CAM_2 = {'data_path': str.replace(img_path_i, "cam0", "cam2"),
#                  'cam_intrinsic': cam_intrinsic,
#                  'lidar2cam': lidar2cam_2}
#         CAM_3 = {'data_path': str.replace(img_path_i, "cam0", "cam3"),
#                  'cam_intrinsic': cam_intrinsic,
#                  'lidar2cam': lidar2cam_3}
#         cams_i = {'CAM_0' : CAM_0,
#                   'CAM_1': CAM_1,
#                   'CAM_2': CAM_2,
#                   'CAM_3': CAM_3}
#         infos_i = {'occ_path' : occ_path_i,
#                             'timestamp' : timestamp_i,
#                             'token' : occ_token_i,
#                             'num_lidar_pts' : num_lidar_pts_i,
#                             'gt_velocity' : gt_velocity_i,
#                             'gt_boxes' : gt_bboxes_i,
#                             'gt_names' : gt_names_i,
#                             'cams' : cams_i}
#         infos.append(infos_i)
#     data = {'metadata' : metadata,
#                     'infos' : infos}



#     with open(pkl_name + '.pkl', 'wb') as f:
#         pickle.dump(data, f)


            

# args = parser.parse_args()
# if __name__ == '__main__':
#     cfg_path = args.config
#     with open(cfg_path) as f:
#         cfg = yaml.safe_load(f)
# 
#     img_paths = cfg['img_paths']
#     occ_paths = cfg['occ_paths']
#     # meta data
#     metadata = {'version' : cfg['version']}
#     train_proportion = cfg['train_proportion']
# 
#   
#     img_list = []
#     occ_list = []
# 
#     for i, occ_path in enumerate(occ_paths):
#         img_path = os.path.join(img_paths[i], 'cam0')
#         occ_list_i = os.listdir(occ_path)
#         img_list_i = os.listdir(img_path)
#        
#         occ_list_i = [os.path.join(occ_path, occ_name) for occ_name in occ_list_i]
#         img_list_i = [os.path.join(img_path, img_name) for img_name in img_list_i]
#         
#         occ_list.extend(occ_list_i)
#         img_list.extend(img_list_i)
#     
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
#     pkl_gen(train_list, img_list, cfg['dataset_name'] + '-train', metadata)
#     print('val:')
#     pkl_gen(val_list, img_list, cfg['dataset_name'] + '-val', metadata)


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
        img_path = img_paths[i] + '/cam0'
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
            # cam_intrinsic = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) # identity matrix
            # lidar2cam =  np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
            cam_intrinsic = np.array([[512, 392.8714178452277, 0], [512, 0, 392.8714178452277], [1, 0, 0]],dtype=np.float32) # identity matrix
            lidar2cam_0 =  np.array([[ 0.64278761,-0.76604444, 0.,  0.01235974],
                                [ 0.76604444,  0.64278761,  0.,-0.44816547        ],
                                [ 0.,          0.,          1.,0.00327891        ],
                                [0., 0., 0, 1]],dtype=np.float32)
            lidar2cam_1 = np.array([[-0.64278761, -0.76604444, 0., 0.01235974],
                                [0.76604444, -0.64278761, 0., -0.44816547],
                                [0., 0., 1., 0.00327891],
                                [0., 0., 0, 1]], dtype=np.float32)
            lidar2cam_2 = np.array([[0.64278761, 0.76604444, 0., -0.01235974],
                                [-0.76604444, 0.64278761, 0., 0.44816547],
                                [0., 0., 1., -0.00327891],
                                [0., 0., 0, 1]], dtype=np.float32)
            lidar2cam_3 = np.array([[-0.64278761, 0.76604444, 0., -0.01235974],
                                [-0.76604444, -0.64278761, 0., 0.44816547],
                                [0., 0., 1., -0.00327891],
                                [0., 0., 0, 1]], dtype=np.float32)
            num_lidar_pts = np.array([200 for _ in range(len(gt_bboxes))])
            
            # gt_bboxes = np.array([[0, 0, 0, 0, 0, 0, 0]])
            # gt_names = np.array(['fake'])
            gt_velocity = np.array([np.array([0, 0]) for _ in range(len(gt_bboxes))])
            # CAM_PANO = {'data_path' : img_path,
            #                                 'cam_intrinsic' : cam_intrinsic,
            #                                 'lidar2cam' : lidar2cam}
            CAM_0 = {'data_path' : img_path,'cam_intrinsic' : cam_intrinsic,
                                         'lidar2cam' : lidar2cam_0}
            CAM_1 = {'data_path': str.replace(img_path, "cam0", "cam1"),
                 'cam_intrinsic': cam_intrinsic,
                 'lidar2cam': lidar2cam_1}
            CAM_2 = {'data_path': str.replace(img_path, "cam0", "cam2"),
                 'cam_intrinsic': cam_intrinsic,
                 'lidar2cam': lidar2cam_2}
            CAM_3 = {'data_path': str.replace(img_path, "cam0", "cam3"),
                 'cam_intrinsic': cam_intrinsic,
                 'lidar2cam': lidar2cam_3}
            cams = {'CAM_0' : CAM_0,
                  'CAM_1': CAM_1,
                  'CAM_2': CAM_2,
                  'CAM_3': CAM_3}
            info = {
                    'timestamp' : timestamp,
                    'token' : token,
                    'num_lidar_pts' : num_lidar_pts,
                    'gt_velocity' : gt_velocity,
                    'gt_boxes' : gt_bboxes,
                    'gt_names' : gt_names,
                    'cams' : cams}
            # cams = {'CAM_PANO' : CAM_PANO}
            # info = {
            #                     'timestamp' : timestamp,
            #                     'token' : token,
            #                     'num_lidar_pts' : num_lidar_pts,
            #                     'gt_velocity' : gt_velocity,
            #                     'gt_boxes' : gt_bboxes,
            #                     'gt_names' : gt_names,
            #                     'cams' : cams}
            infos.append(info)
    

    

