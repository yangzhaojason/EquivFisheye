from nuscenes.eval.common.config import config_factory

cfg = config_factory('detection_cvpr_2019')

print(cfg.dist_fcn_callable)
