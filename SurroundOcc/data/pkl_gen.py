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
parser.add_argument('--config', type=str)

token_get = lambda x : x.split('/')[-2].split('_')[-2] + x.split('/')[-1].split('.')[-2]
        
def pkl_gen(occ_list, img_list, pkl_name, metadata, output_dir):
    # info
    infos = []
    img_tokens = list(map(token_get, img_list)) # pure name
    occ_tokens = list(map(token_get, occ_list)) # pure name
    # cwd = os.getcwd()
    cnt = 0
    for i, occ_token_i in enumerate(tqdm.tqdm(occ_tokens)):
        if not occ_token_i in img_tokens:
            continue
        img_idx_i = img_tokens.index(occ_token_i)
        occ_path_i = occ_list[i]
        img_path_i = img_list[img_idx_i]
        # TODO
        timestamp_i=-1
        # matrix for data augumentation
        # work around
        cam_intrinsic_i = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) # identity matrix
        lidar2cam_i =  np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        num_lidar_pts_i = np.array([-1])
        gt_bboxes_i = np.array([[0, 0, 0, 0, 0, 0, 0]])
        gt_names_i = np.array(['fake'])
        gt_velocity_i = np.array([[0, 0]])
        CAM_PANO_i = {'data_path' : img_path_i,
                                         'cam_intrinsic' : cam_intrinsic_i,
                                         'lidar2cam' : lidar2cam_i}
        cams_i = {'CAM_PANO' : CAM_PANO_i}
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


            

args = parser.parse_args()
if __name__ == '__main__':
    cfg_path = args.config
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    img_paths = cfg['img_paths']
    occ_paths = cfg['occ_paths']
    # meta data
    metadata = {'version' : cfg['version']}
    train_proportion = cfg['train_proportion']
    output_dir = cfg['output_dir']

  
    img_list = []
    occ_list = []

    for i, occ_path in enumerate(occ_paths):
        img_path = img_paths[i]
        occ_list_i = os.listdir(occ_path)
        img_list_i = os.listdir(img_path)
       
        occ_list_i = [os.path.join(occ_path, occ_name) for occ_name in occ_list_i]
        img_list_i = [os.path.join(img_path, img_name) for img_name in img_list_i]
        
        occ_list.extend(occ_list_i)
        img_list.extend(img_list_i)
    
    occ_list.sort(key=lambda x : int(x.split('/')[-1].split('.')[0]))
    ##################
    np.random.seed(42)
    ##################
    shuffled_indices = np.random.permutation(len(occ_list))
    train_size = int(len(occ_list) * train_proportion)
    val_size = len(occ_list) - train_size
    train_indices = shuffled_indices[:train_size]
    val_indices = shuffled_indices[train_size:]
    train_list = [occ_list[train_indices[i]] for i in range(train_size)]
    val_list = [occ_list[val_indices[i]] for i in range(val_size)]
    print('train:')
    pkl_gen(train_list, img_list, cfg['dataset_name'] + '-train', metadata, output_dir)
    print('val:')
    pkl_gen(val_list, img_list, cfg['dataset_name'] + '-val', metadata, output_dir)



    

    

