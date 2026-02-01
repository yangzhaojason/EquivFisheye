import pickle
from nuscenes.eval.common.data_classes import EvalBox, EvalBoxes
from typing import Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R

with open("./data/train.pkl","rb") as f:
    data = pickle.load(f)

infos = data['infos']
t = 0
c = 0
r = 0
for i in range(len(infos)):
    for j in range(infos[i]['gt_boxes'].shape[0]):
        if infos[i]['gt_names'][j] == 'trashbin':
            t += 1
        elif infos[i]['gt_names'][j] == 'caravan':
            c += 1
        elif infos[i]['gt_names'][j] == 'rider':
            r += 1

print(t,c,r)

print(infos[0]['gt_boxes'][0])
print(infos[0]['gt_boxes'][0][6])
rotation = R.from_euler('xyz', [0,0,infos[0]['gt_boxes'][0][6]])
quaternion = rotation.as_quat()

print(quaternion)

class CustomDetectionBox(EvalBox):
    """ Data class used during detection evaluation. Can be a prediction or ground truth."""

    def __init__(self,
                 sample_token: str = "",
                 translation: Tuple[float, float, float] = (0, 0, 0),
                 size: Tuple[float, float, float] = (0, 0, 0),
                 rotation: Tuple[float, float, float, float] = (0, 0, 0, 0),
                 velocity: Tuple[float, float] = (0, 0),
                 ego_translation: [float, float, float] = (0, 0, 0),  # Translation to ego vehicle in meters.
                 num_pts: int = -1,  # Nbr. LIDAR or RADAR inside the box. Only for gt boxes.
                 detection_name: str = 'car',  # The class name used in the detection challenge.
                 detection_score: float = -1.0):  # GT samples do not have a score.

        super().__init__(sample_token, translation, size, rotation, velocity, ego_translation, num_pts)

        assert detection_name is not None, 'Error: detection_name cannot be empty!'

        assert type(detection_score) == float, 'Error: detection_score must be a float!'
        assert not np.any(np.isnan(detection_score)), 'Error: detection_score may not be NaN!'

        # Assign.
        self.detection_name = detection_name
        self.detection_score = detection_score

    def __eq__(self, other):
        return (self.sample_token == other.sample_token and
                self.translation == other.translation and
                self.size == other.size and
                self.rotation == other.rotation and
                self.velocity == other.velocity and
                self.ego_translation == other.ego_translation and
                self.num_pts == other.num_pts and
                self.detection_name == other.detection_name and
                self.detection_score == other.detection_score)

    def serialize(self) -> dict:
        """ Serialize instance into json-friendly format. """
        return {
            'sample_token': self.sample_token,
            'translation': self.translation,
            'size': self.size,
            'rotation': self.rotation,
            'velocity': self.velocity,
            'ego_translation': self.ego_translation,
            'num_pts': self.num_pts,
            'detection_name': self.detection_name,
            'detection_score': self.detection_score,
        }

    @classmethod
    def deserialize(cls, content: dict):
        """ Initialize from serialized content. """
        return cls(sample_token=content['sample_token'],
                   translation=tuple(content['translation']),
                   size=tuple(content['size']),
                   rotation=tuple(content['rotation']),
                   velocity=tuple(content['velocity']),
                   ego_translation=(0.0, 0.0, 0.0) if 'ego_translation' not in content
                   else tuple(content['ego_translation']),
                   num_pts=-1 if 'num_pts' not in content else int(content['num_pts']),
                   detection_name=content['detection_name'],
                   detection_score=-1.0 if 'detection_score' not in content else float(content['detection_score']))

# sample_boxes = []
# all_annotations = EvalBoxes()
# for i in range(len(infos)):
#     for j in range(infos[i]['gt_boxes'].shape[0]):
#         sample_boxes.append(
#             CustomDetectionBox(
#                 sample_token=infos[i]['token'],
#                 translation=infos[i]['gt_boxes'][j][:3].tolist(),
#                 size=infos[i]['gt_boxes'][j][3:6].tolist(),
#                 velocity=infos[i]['gt_velocity'][j].tolist(),
#                 detection_name=infos[i]['gt_names'][j],
#                 detection_score=-1.0,  # GT samples do not have a score.
#             )
#         )
#     all_annotations.add_boxes(infos[i]['token'], sample_boxes)
#
# print(all_annotations)
