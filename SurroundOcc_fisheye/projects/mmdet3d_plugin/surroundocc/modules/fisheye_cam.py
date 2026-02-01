import torch
def  fisheye_cam2pixel(x, y, z):
    """
    args : x[N], y[N], z[N],
    return: u[N], v[N]
    """
    D = torch.sqrt(x**2 + y**2 + z**2)
    xx = 0.5 * x / D
    yy = 0.5 * y / D
    zz = 0.5 * z / D
    d = torch.sqrt(yy**2 + zz*2)
    r = 961.2 * d / (xx + 0.89)
    u = r * yy / d + 960
    v = - r * zz / d + 540
    return u, v

# def fisheye_cam2pano_normalize_nus(x, y, z):
#     """
# 0       _____  
#        |      |
# pi     |______|  2pi
#     args : x[N], y[N], z[N],
#     return: r[N], theta[N], phi[N]
#     """
#     # the axis of the occ is [front: x, left: y, up:z ] (nuscenes)
#     # theta: from z to xOy    theta = arccos(z / r) ([0 ~ pi])
#     # phi: from x to y              phi     = arctan(y / x) ([pi ~ -pi])

#     r = torch.sqrt(x**2 + y**2 + z**2)
#     theta = torch.acos(z / r) / torch.pi # [0, pi] -> [0, 1]
#     phi = (- torch.atan2(y, x) + torch.pi) / (torch.pi*2) # [pi~-pi] -> [0, 1]
    
#     return r, theta, phi
    
def fisheye_cam2pano_normalize(x, y, z):
    """
0     _____  
      |      |
pi    |______|  2pi
    args : x[N], y[N], z[N],
    return: r[N], theta[N], phi[N]
    """
    # the axis of the occ is [front: x, right: y, down:z ] (KITTI)
    # phi: from x to y        phi   = arctan(y / x) ([-pi ~ pi])
    # theta: from z to xOy    theta = arccos(z / r) ([pi ~ 0])

    r = torch.sqrt(x**2 + y**2 + z**2)
    theta = torch.acos(z / r) 
    phi = torch.atan2(y, x)

    cam_x = (phi + torch.pi) / (torch.pi*2) # [-pi, pi] -> [0, 1]
    # cam_y = theta / torch.pi # [pi, 0] -> [0, 1]
    cam_y = (torch.pi - theta) / torch.pi 
    return r,cam_x, cam_y # [cam_x(W), cam_y(H)]
    
def fisheye_ucm(x, y, z, ucm_param):
    r = torch.sqrt(x**2 + y**2 + z**2)
    xs = x / r
    ys = y / r
    zs = z / r
    d = zs + ucm_param['xi']
    xs /= d
    ys /= d 
    ro2 = xs**2 + ys**2
    xs *= 1 + ucm_param['k1'] * ro2 + ucm_param['k2']*ro2*ro2
    ys *= 1 + ucm_param['k1'] * ro2 + ucm_param['k2']*ro2*ro2
    u = ucm_param['gamma1']*xs + ucm_param['u0']
    v = ucm_param['gamma2']*ys + ucm_param['v0']

    alpha = ucm_param['xi'] / (1 + ucm_param['xi'])
    if alpha < 0.5:
        w = alpha / (1 - alpha)
    else:
        w = (1 - alpha) / alpha

    mask = z > (- w * r)

    return mask, u, v