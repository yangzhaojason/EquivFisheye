# EquivFisheye

## Step-by-step installation guidance

Before installation, make sure you have Surroundocc and s2cnn cloned to your project directory (.e.g /sph-occ).

**cuda-toolkit**

```bash
conda install nvidia/label/cuda-11.3.0::cuda-toolkit # make sure you cuda-toolkit installation is complete. (installation through other channels might lack some essential libraries to build mmdet3d and be not compatible with cupy-cuda113)
```

**pytroch**

```bash
pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 torchaudio==0.10.1+cu113 -f https://download.pytorch.org/whl/torch_stable.html
```

**mmcv**

````bash
pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
pip install mmdet==2.14.0 mmsegmentation==0.14.1

cd sph-occ/SurroundOcc/
git clone https://github.com/open-mmlab/mmdetection3d.git
cd sph-occ/SurroundOcc/mmdetection3d
git checkout v0.17.1 # Other versions may not be compatible.
pip install -v .
````

**SurroundOcc**

```bash
pip install timm
pip install open3d-python
cd sph-occ/SurroundOcc/extensions/chamfer_dist
pip install . --user
```

**Spherical CNNs**

```bash
# cupy
pip install cupy-cuda113
# pynvrtc
pip install pynvrtc --user
# lie-learn
pip install lie-learn
cd sph-occ/s2cnn
pip install .
```


