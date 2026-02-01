# mmdet
# from audioop import avg
# from turtle import pos
# from typing import override
from audioop import avg
from distutils.command import build
from mimetypes import init
from turtle import down
import warnings
# from cv2 import norm
# from networkx import number_of_nonisomorphic_trees
from torch import conv1d
import torch.nn as nn
import torch.utils.checkpoint as cp
from mmcv.cnn import build_conv_layer, build_norm_layer, build_plugin_layer
from mmcv.runner import BaseModule, Sequential
from torch.nn.modules.batchnorm import _BatchNorm

from mmdet.models.builder import BACKBONES
from mmdet.models.utils import ResLayer

import numpy as np
import torch.nn as nn
from s2cnn import SO3Convolution
from s2cnn import S2Convolution
# from s2cnn import so3_integrate
# from s2cnn import so3_near_identity_grid
from s2cnn import s2_near_identity_grid
import torch.nn.functional as F
# import torch.utils.checkpoint as cp
import numpy as np
# from mmcv.cnn.utils import constant_init, kaiming_init
import logging
from mmdet.models.builder import MODELS
import pdb
from mmcv.cnn.bricks.registry import CONV_LAYERS

CONV_LAYERS.register_module('S2Conv', module=S2Convolution)
# from SurroundOcc.mmdetection3d.mmdet3d.core.evaluation.lyft_eval import load_lyft_predictions


def conv1x1(inplanes, plans, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(inplanes, plans, kernel_size=1, stride=stride, bias=False)

def S2_conv3x3(inplanes, plans,  b_in, b_out,  grid):
    """3x3 s2_convolution"""
    return S2Convolution(
        nfeature_in=inplanes,
        nfeature_out=plans,
        b_in=b_in, # in_width / 2
        b_out=b_out, # out_width / 2
        grid=grid)

def SO3_conv3x3(inplanes, plans, b_in, b_out,  grid):
    """3x3 SO3_convolution"""
    return SO3Convolution(
        nfeature_in=inplanes,
        nfeature_out=plans,
        b_in=b_in,
        b_out=b_out,
        grid=grid)

class S2Integrate(nn.Module):
    def __init__(self,
                n_gamma,
                n_channel):
        super(S2Integrate, self).__init__()
        self.weight = torch.empty(n_channel, n_gamma) # [out, in]
        nn.init.kaiming_uniform_(self.weight, mode='fan_in', nonlinearity='relu')
        self.weight = nn.functional.normalize(self.weight, dim=1)
        self.weight = nn.Parameter(self.weight, requires_grad=True)

    def forward(self, x):
        assert len(x.shape) == 5 # [bs, ch, beta, alpha, gamma]
        out = torch.einsum('cg, ncbag -> ncba', self.weight, x)
        return out
        

class SphBottleneck(BaseModule):
    expansion = 4
# input [batch, channel, beta, alpha]
    def __init__(self,
                 inplanes,
                 planes,
                 # dilation = 1,
                 grid, # new
                 s2_bandwidth, # featsize = s2_bw * 2
                 stride=1,
                 downsample=None,
                 # style = 'pytorch',
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 dcn=None,
                 # plugins=None,
                 init_cfg=None):
        
        """SphBottleneck block
        only caffe-style is implemented: stride-2 layer is the first 1x1 conv.
        """
        super(SphBottleneck, self).__init__(init_cfg)


        assert dcn is None or isinstance(dcn, dict)
        # assert plugins is None or isinstance(plugins, list)
        # if plugins is not None:
        #     allowed_position = ['after_conv1', 'after_conv2', 'after_conv3']
        #     assert all(p['position'] in allowed_position for p in plugins)       

        self.inplanes = inplanes
        self.planes = planes
        # self.stride = stride
        # self.dilation = dilation
        # self.style = style
        self.with_cp = with_cp
        # self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        # self.dcn = dcn
        # self.with_dcn = dcn is not None
        self.conv1_stride = stride
        self.conv2_stride = 1
        # self.plugins = plugins
        # self.with_plugins = plugins is not None
        # caffe style
        self.norm1_name, norm1 = build_norm_layer(norm_cfg, planes, postfix=1)
        self.norm2_name, norm2 = build_norm_layer(norm_cfg, planes, postfix=2)
        self.norm3_name, norm3 = build_norm_layer(norm_cfg, planes * self.expansion, postfix=3)
        self.conv1 = build_conv_layer(
            conv_cfg,
            inplanes,
            planes,
            kernel_size=1,
            stride=self.conv1_stride,
            bias=False
        )
        self.add_module(self.norm1_name, norm1)
        fallback_on_stride = False
        self.conv2 = S2Convolution(
            nfeature_in=planes,
            nfeature_out=planes,
            b_in=s2_bandwidth,
            b_out=s2_bandwidth,
            grid=grid,
            bias=False
        )

        # self.s2_integrate_conv = build_conv_layer(
        #     dict(type='Conv2d'),
        #     s2_bandwidth * 2,
        #     1,
        #     1,
        #     bias=False
        # ) 
        self.s2_integrate_conv = S2Integrate(n_gamma=s2_bandwidth * 2,
                                            n_channel=planes)

        self.add_module(self.norm2_name, norm2)
        # self.bn1 = nn.BatchNorm2d(planes)
        # self.bn2 = nn.BatchNorm2d(planes)
        
        self.conv3 = build_conv_layer(
            conv_cfg,
            planes,
            planes * self.expansion,
            kernel_size=1,
            bias=False,
        )
        self.add_module(self.norm3_name, norm3)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
    
    @property
    def norm1(self):
        return getattr(self, self.norm1_name)
    @property
    def norm2(self):
        return getattr(self, self.norm2_name)
    @property
    def norm3(self):
        return getattr(self, self.norm3_name)


    def forward(self, x):
        """Forward function."""
        def _inner_forward(x):
            identity = x
            # x [batch,  channel, beta, alpha]
            out = self.conv1(x) # conv2D1x1
            out = self.norm1(out)
            out = self.relu(out)
            # out [batch,  channel, beta, alpha]
            out = self.conv2(out) # S2Conv, needs grid
            # out [batch, channel, beta, alpha, gamma]
            # out, _ = out.max(-1)
            # out = out.mean(-1)
            
            out = self.s2_integrate_conv(out) # [bs, ch, beta, alpha, gamma]

            out = self.norm2(out)
            out = self.relu(out)

            out = self.conv3(out) #conv2D1x1
            out = self.norm3(out) 

            if  self.downsample is not None:
                identity = self.downsample(x)
            
            out += identity

            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)
        out = self.relu(out)

        return out

from mmdet.models.backbones.resnet import Bottleneck



class SphResLayer(Sequential):
    def __init__(self,
                            block,                   
                            inplanes,
                            planes,
                            grid,
                            s2_bandwidth,
                            num_blocks, # num of blocks
                            stride=1,
                            avg_down=False,
                            conv_cfg=None,
                            norm_cfg=dict(type = 'BN'),
                            downsample_first=True,
                            **kwargs):
        self.block = block

        downsample = None
        if stride != 1 or inplanes != planes *  block.expansion:
            downsample = []
            conv_stride = stride
            # if avg_down:
            #   ...
            downsample.extend([
                build_conv_layer(
                    conv_cfg,
                    inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=conv_stride,
                    bias=False),
                build_norm_layer(norm_cfg, planes * block.expansion)[1]
            ])
            downsample = nn.Sequential(*downsample)

        layers = []
        if downsample_first:
            layers.append(
                block(
                    inplanes=inplanes,
                    planes=planes,
                    grid=grid,
                    s2_bandwidth=s2_bandwidth,
                    stride=stride,
                    downsample=downsample,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    **kwargs) )
            inplanes = planes * block.expansion
            for _ in range(1, num_blocks):
                layers.append(
                    block(
                    inplanes=inplanes,
                    planes=planes,
                    grid=grid,
                    s2_bandwidth=s2_bandwidth,
                    stride=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    **kwargs) )
        else:
            for _ in range(num_blocks - 1):
                layers.append(
                    block(
                    inplanes=inplanes,
                    planes=planes,
                    grid=grid,
                    s2_bandwidth=s2_bandwidth,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    **kwargs))
            
            layers.append(
                block(
                    inplanes=inplanes,
                    planes=planes,
                    grid=grid,
                    s2_bandwidth=s2_bandwidth,
                    downsample=downsample,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    **kwargs ))
            
        super(SphResLayer, self).__init__(*layers)


@BACKBONES.register_module()
class SphResNet(BaseModule):
    # spherical arch dict
    # sph_arch_settings = {
    #     50: (SphBottleneck, (2, 2, 2, 2)),
    #     101: (SphBottleneck, (3, 4, 23,3))
    # }
    # planar arch dict
    arch_settings = {
        50: (Bottleneck, (2, 2, 2, 2)),
        101: (Bottleneck, (3, 4, 23,3))
    }

    def __init__(self,
                 depth,
                 # in_channesls=3.
                 # stem_channels=None,
                 base_channels=64,
                 num_stages=4,
                 sph_stages=(False, False, False, True), # new
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 feat_size=1024, # w == h, new
                 style='pytorch',
                 avg_down=False,
                 frozen_stages=-1,
                 conv_cfg=None,
                 s2_kernel=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 # bn_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 # bn_frozen=False,
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None):
        super(SphResNet, self).__init__(init_cfg)
        self.zero_init_residual = zero_init_residual
        # planar block preparation
        self.init_cfg = [
            dict(type='Kaiming', layer='Conv2d'),
            dict(type='Kaiming', layer='S2Conv'),
            # dict(type='constant',
            #             val=1,
            #             layer='Conv3d'),
            dict(type='Constant',
                        val=1,
                        layer=['_BathNorm', 'GroupNorm'])
        ]
        if self.zero_init_residual:
            block_init_cfg = dict(
                type='Constant',
                val=0,
                override=dict(name='norm3')
            )

        if depth not in self.arch_settings: # depth check
            raise KeyError(f'invalid depth {depth} for spherical resnet')
        
        assert num_stages >= 1 and num_stages <= 4 # num_stage check
        block, stage_blocks = self.arch_settings[depth] # *(Bottleneck, (..., ..., ..., ...))
        stage_blocks = stage_blocks[:num_stages] # subset of stages
        assert len(strides) == len(dilations) == num_stages
        assert max(out_indices) < num_stages
        # spherical block preparation
        # if sph_stages is not None:
        #     for stage in sph_stages:
        #         assert stage >=2 and stage <=4
        sph_block = SphBottleneck
 

        self.base_channel = base_channels
        self.num_stage=num_stages
        self.srides = strides
        self.dilations = dilations
        self.avg_down = avg_down
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
#
        self.out_indices = out_indices
        self.style = style
        self.frozen_stages = frozen_stages
        self.norm_eval = norm_eval
        # self.bn_frozen = bn_frozen
        self.with_cp = with_cp

        self.inplanes = 64
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm1_name, norm1 = build_norm_layer(
            self.norm_cfg, 64, postfix=1
        )
        self.add_module(self.norm1_name, norm1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.res_layers = []
        for i, num_blocks in enumerate(stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn = self.dcn if self.stage_with_dcn[i] else None
            planes = base_channels * 2**i
            if sph_stages[i]:
                feat_size_i = feat_size // (2**(i+2)) # please make sure that the image size is correct
                ## grid making
                if s2_kernel is None:
                    grid_i = s2_near_identity_grid(2.5 * np.pi / feat_size_i) # 3x8
                else:
                    n_alpha = s2_kernel['n_alpha']
                    n_beta = s2_kernel['n_beta']
                    grid_i = s2_near_identity_grid(2.5 * np.pi / feat_size_i, n_alpha=n_alpha, n_beta=n_beta) 
                # grid_i = s2_near_identity_grid(3*np.sqrt(2*np.pi) / feat_size_i)
                res_layer = SphResLayer(
                    block=sph_block,
                    inplanes=self.inplanes,
                    planes=planes,
                    grid=grid_i,
                    s2_bandwidth=feat_size_i // 2,
                    num_blocks=num_blocks,
                    avg_down=self.avg_down,
                    with_cp=with_cp,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    stride=stride,
                    init_cfg=block_init_cfg)

            else:
                res_layer = ResLayer(block=block,
                    inplanes=self.inplanes,
                    planes=planes,
                    num_blocks=num_blocks,
                    stride=stride,
                    dilation=dilation,
                    style=self.style,
                    avg_down=self.avg_down,
                    with_cp=with_cp,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    dcn=dcn,
                    init_cfg=block_init_cfg)# plugins=stage_plugins, 
            self.inplanes = planes * block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        # freeze stage = 1
        # assert frozen_stages >= 0
        # self.norm1.eval()
        # for m in [self.conv1, self.conv2]:
        #     for param in m.parameters():
        #         param.requires_grad = False
        # for i in range(1, self.frozen_stages + 1):
        #     m = getattr(self, f'layer{i}')
        #     m.eval()
        #     for param in m.parameters:
        #         param.requires_grad = False
        self._freeze_stages()
        self.feat_dim = block.expansion * base_channels * 2**(len(stage_blocks) - 1)

    # def init_weights(self, pretrained=None):
    #     if isinstance(pretrained, str):
    #         logger = logging.getLogger()
    #         from mmcv.runner import load_checkpoint
    #         load_checkpoint(self, pretrained, strict=False, logger=logger)
    #     elif pretrained is None:
    #         for m in self.modules():
    #             if isinstance(m, nn.Conv2d) or isinstance(m, S2Convolution): # work around
    #                 kaiming_init(m)
    #             elif isinstance(m, nn.BatchNorm2d):
    #                 constant_init(m, 1)
    #     else:
    #         raise TypeError('pretrained must be a str or None')
    @property
    def norm1(self):
        return getattr(self, self.norm1_name)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            x = res_layer(x)
            if i in self.out_indices:
                outs.append(x)
        # if len(outs) == 1:
        #     return outs[0]
        # else:
        return tuple(outs)
    

    def _freeze_stages(self):
        assert self.frozen_stages >= 0
        self.norm1.eval()
        for m in [self.conv1, self.norm1]:
            for param in m.parameters():
                param.requires_grad = False
        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super(SphResNet, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()
        # if self.bn_eval:
        #     for m in self.modules():
        #         if isinstance(m, nn.BatchNorm2d):
        #             m.eval()
        #             if self.bn_frozen:
        #                 for params in m.parameters():
        #                     params.requires_grad = False
        # if mode and self.frozen_stages >= 0:
        #     for param in self.conv1.parameters():
        #         param.requires_grad = False
        #     for param in self.bn1.parameters():
        #         param.requires_grad = False
        #     self.bn1.eval()
        #     self.bn1.weight.requires_grad = False
        #     self.bn1.bias.requires_grad = False
        #     for i in range(1, self.frozen_stages + 1):
        #         mod = getattr(self, f'layer{i}')
        #         mod.eval()
        #         for param in mod.parameters():
        #             param.requires_grad = False



# test
if __name__ == '__main__':
    import torch
    # x = torch.rand((1, 1, 128, 128)) # [b c beta alpha]
    # grid = s2_near_identity_grid()
    # testNet = SphBottleneck(inplanes=1,
    #                         planes=1,
    #                         grid=grid,
    #                         s2_bandwidth=x.size(-1) // 2)
    # x = testNet.forward(x)
    # print(x.size())
    m = S2Integrate(32, 512)
    x = torch.rand(1, 512, 32, 32, 32)
    print(m(x).shape)

