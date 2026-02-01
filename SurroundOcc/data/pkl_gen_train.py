import pickle
import argparse
import os
import numpy as np
import tqdm

parser = argparse.ArgumentParser(description='generate your data a .pkl file to use in the project.')
parser.add_argument('--meta', type=str)
parser.add_argument('--img', type=str, help='image directory of your dataset.')
parser.add_argument('--occ', type=str, help='occ directory of your data.')
parser.add_argument('--dataset', type=str, help='name of your dataset.')


def filename_split(filename):
    return  filename.split('.')[-2]
        

args = parser.parse_args()
if __name__ == '__main__':
    img_path = args.img
    occ_path = args.occ
    # meta data
    metadata = {'version' : args.meta}
    # info
    infos = []
    img_names = os.listdir(img_path) 
    img_type = img_names[0].split('.')[-1] # jpg
    img_names = list(map(filename_split, img_names)) # pure name
    img_names.sort(key=lambda x : int(x)) # sort by name
    occ_names=os.listdir(occ_path)
    assert occ_names[0].split('.')[-1] == 'npy'
    occ_names = list(map(filename_split, occ_names)) # pure name
    cwd = os.getcwd()
    for i, img_name_i in enumerate(tqdm.tqdm(img_names)):
        if  img_name_i in occ_names:
            occ_token_i = img_name_i
        else:
            continue # skip
        timestamp_i=i
        # matrix for data augumentation
        data_path_i = cwd + '/' + img_path + '/' + img_name_i + '.' + img_type
        occ_path_i = cwd + '/' + occ_path + '/' +  occ_token_i + '.' +'npy'
        # work around
        cam_intrinsic_i = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) # identity matrix
        lidar2cam_i =  np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        num_lidar_pts_i = np.array([-1])
        gt_bboxes_i = np.array([[0, 0, 0, 0, 0, 0, 0]])
        gt_names_i = np.array(['fake'])
        gt_velocity_i = np.array([[0, 0]])
        CAM_PANO_i = {'data_path' : data_path_i,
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

if args.dataset is not None:
    with open(args.dataset+'.pkl', 'wb') as fd:
        pickle.dump(data, fd)
else:
    with open('data.pkl', 'wb') as fd:
        pickle.dump(data, fd)

        
