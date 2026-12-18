# <img src="assets/pikachu_surprised_loop.gif" alt="logo" style="height: 1em;"> MFGS: Mask-free Gaussian Separation for 3D Object Reconstruction

<!-- [Project page](https://surfsplatting.github.io/) | [Paper](https://arxiv.org/pdf/2403.17888) | [Video](https://www.youtube.com/watch?v=oaHCtB6yiKU) | [Surfel Rasterizer (CUDA)](https://github.com/hbb1/diff-surfel-rasterization) | [Surfel Rasterizer (Python)](https://colab.research.google.com/drive/1qoclD7HJ3-o0O1R8cvV3PxLhoDCMsH8W?usp=sharing) | [DTU+COLMAP (3.5GB)](https://drive.google.com/drive/folders/1SJFgt8qhQomHX55Q4xSvYE2C6-8tFll9) | [SIBR Viewer Pre-built for Windows](https://drive.google.com/file/d/1DRFrtFUfz27QvQKOWbYXbRS2o2eSgaUT/view?usp=sharing)<br> -->


<!-- ![Teaser image](assets/ACCV2024_First%20figure.png) -->
<div align="center">
  <img src="assets/ACCV2024_First figure.png">
</div>

This repo contains the official implementation for the paper "S$^2$GS: Self-supervised Gaussian Segmentation for 3D Reconstruction of Moving Object".

## SIBR Viewer

> Note: This is from the original repo of [2DGS](https://github.com/hbb1/2d-gaussian-splatting), I haven't modified this to apply to our method. since we use the same representation as 2DGS, it should work but the visualization won't be good because the Gaussians are not transformed correctly.

The Pre-built Viewer for Windows can be found [here](https://drive.google.com/file/d/1DRFrtFUfz27QvQKOWbYXbRS2o2eSgaUT/view?usp=sharing). If you use Ubuntu or want to check the viewer usage, please refer to [GS Monitor](https://github.com/RongLiu-Leo/Gaussian-Splatting-Monitor).
### How to use
Firstly open the viewer, 
```shell
<path to downloaded/compiled viewer>/bin/SIBR_remoteGaussian_app_rwdi
```
and then
```shell
# Monitor the training process
python train.py -s <path to COLMAP or NeRF Synthetic dataset> 
# View the trained model
python view.py -s <path to COLMAP or NeRF Synthetic dataset> -m <path to trained model> 
```

## Installation

```bash
# download
git clone https://github.com/hirotong/MFGS_public.git --recursive

# initialize the submodules
git submodule update --init --recursive

# create and activate the environment
conda env create --file environment.yml
conda activate mfgs

# install nvdiffrast (requires --no-build-isolation)
pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation

# install 2dgs rasterizer and other submodules
# we set CC/CXX to the conda compilers to ensure compatibility with CUDA 11.8
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
export CPATH=$CONDA_PREFIX/include:$CPATH

cd submodules/diff-surfel-rasterization
pip install .
cd ../simple-knn
pip install .
```

### Alternative: Installation with `uv` (Faster)

If you have [uv](https://github.com/astral-sh/uv) installed, you can set up the environment much faster:

```bash
# Create and activate venv
uv venv --python 3.8
source .venv/bin/activate

# Install main dependencies (with index strategy for pytorch)
uv pip install -r requirements.txt --index-strategy unsafe-best-match

# Install pytorch3d
uv pip install "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.4" --no-build-isolation

# Install nvdiffrast (requires --no-build-isolation)
uv pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation

# install 2dgs rasterizer and other submodules
# Note: if your system GCC is > 11, you may need to use gcc-11/g++-11
# export CC=gcc-11
# export CXX=g++-11

cd submodules/diff-surfel-rasterization
uv pip install . --no-build-isolation
cd ../simple-knn
uv pip install . --no-build-isolation
```


## Data preparation

Download the Real and Synthetic datasets from the [CSIRO Data Access Portal (DAP)](http://hdl.handle.net/102.100.100/779754?index=1) or [Google Drive](https://drive.google.com/drive/folders/1dXx8hocjn0L7mejOqECT8oMziSiL5g74?usp=sharing), and uncompress them to your preferred location.

The data are organized as:
```
├── <case>
│   ├── <case>.mp4
│   ├── eval_mesh.ply
│   ├── eval_points.ply
│   ├── images
│   ├── intrinsic.txt
│   ├── sparse
│   ├── transforms.json
│   ├── transforms_test.json
│   ├── transforms_train.json
│   └── transforms_val.json
├── ...
```
where the `<case>.mp4` is a video we create for mask extraction with [Track-Anything](https://github.com/gaomingqi/Track-Anything).

### Prepare your own dataset (zivid only)

Please follow the [instuction](process_zivid/README.md) to prepare your own zivid dataset.

### Prepare your own dataset (COLMAP)

You can use COLMAP datasets directly with MFGS. For moving object separation on a turntable, use the reformatted pipeline below so that object rotation poses and scale are computed:

1. **Direct Training (Static Scene / 2DGS)**:
   You can run standard static 2DGS training directly on a COLMAP `dense` or `sparse` folder (without `--rotation`, since raw COLMAP poses do not encode turntable motion):
   ```bash
   python train.py -s <path/to/colmap/dense> -m <output path> --eval
   ```

2. **Reformatted Pipeline (Recommended for Turntable Objects)**:
   To align the coordinate system to the object center and enable mask-free separation, use the conversion script:
   ```bash
   # Convert COLMAP to Zivid/RotReal format
   python process_colmap/colmap_to_zivid.py -s <path/to/colmap/dense> -o data/my_dataset

   # [Manual] Open data/my_dataset/points3D.ply in CloudCompare,
   # crop to object only, and save as data/my_dataset/point_cloud_processed.ply

   # Reformat poses based on the cropped point cloud
   python process_zivid/post_process.py -d data/my_dataset -s reformat

   # Train (mask-free separation settings; see Training section below)
   python train.py -s data/my_dataset -m <output path> --eval -w --rotation \
       --lambda_confidence 0.0 --lambda_reg3d 50.0 \
       --lambda_zero_one 0.1 --lambda_zero_one_3d 0.1 \
       --reg3d_from_iter 5000 --zero_one_from_iter 5000 --zero_one_3d_from_iter 5000
   ```

## Training
MFGS separates the turning object from the static background without masks. Train with the settings used in `scripts/ssgs/`.

Synthetic scenes:
```bash
python train.py -s <path to dataset> -m <output path> --eval -w --rotation \
    --lambda_confidence 0.0 --lambda_reg3d 50.0 \
    --lambda_zero_one 0.01 --lambda_zero_one_3d 0.01 \
    --reg3d_from_iter 5000
```
Real (Zivid) scenes:
```bash
python train.py -s <path to dataset> -m <output path> --eval -w --rotation \
    --lambda_confidence 0.0 --lambda_reg3d 50.0 \
    --lambda_zero_one 0.1 --lambda_zero_one_3d 0.1 \
    --reg3d_from_iter 5000 --zero_one_from_iter 5000 --zero_one_3d_from_iter 5000
```

> [!IMPORTANT]
> Do not train with `--rotation` and the code defaults alone. Without masks, the default `--lambda_confidence 0.05` supervises the confidence with an all-ones target and labels every pixel as foreground. Keep it at `0.0` for mask-free training, and raise it only together with real foreground masks (`--mask_level`).

Things the mask-free split relies on:
- **A static background with texture.** The split comes from motion: Gaussians that follow the turntable are foreground, Gaussians that stay put are background. A plain, untextured backdrop looks the same at every rotation, so it cannot be separated without masks.
- **The object scale.** For your own data, `scale` in `transforms_*.json` is the mean distance of the object-only point cloud (crop it to the object first) from its centroid, as written by `process_zivid/post_process.py`. The foreground Gaussians are initialised in a cube of half-size `4 * scale` and the background on a sphere of radius `16 * scale`, which should sit just outside the cameras.

<details><summary><span style="font-weight: bold;">Commandline arguments for regularizations </span></summary>

```bash
--lambda_reg3d  # control the consistency loss
--lambda_zero_one   # control the 2D segmentation regularization
--lambda_zero_one_3d    # control the 3D segmentation regularization
--lambda_confidence # confidence supervision from foreground masks; keep 0.0 without masks
--confidence_thresh # confidence above this counts as foreground (default 0.8)
```
The followings are from [2DGS](https://github.com/hbb1/2d-gaussian-splatting) paper. 
```bash
--lambda_normal  # hyperparameter for normal consistency
--lambda_distortion # hyperparameter for depth distortion
--depth_ratio # 0 for mean depth and 1 for median depth, 0 works for most cases
```
</details>

## Testing
### Bounded Mesh Extraction
To export a mesh within a bounded volume, simply use
```bash
python render.py -m <path to pre-trained model> -s <path to COLMAP dataset> 
```

<details>
<summary><span style="font-weight: bold;">Commandline arguments you should adjust accordingly for meshing for bounded TSDF fusion </span></summary>

```bash
--bbox  # restrict the boudning box size
--depth_ratio # 0 for mean depth and 1 for median depth
--voxel_size # voxel size
--depth_trunc # depth truncation
```
If these arguments are not specified, the script will automatically estimate them using the camera information.
</details>
<br>

Some useful running scripts can be found in the `scripts` folder.

## Evaluation

To evaluate the reconstruction and novel-view synthesize metrics
```bash
python eval_metrics_ssgs.py -m <path to pre-trained model> --apply_mask
```
Before evaluating the nvs performance, we crop the images with the bounding box of the object mask and we only calculate the metrics within the bbox area for equal comparison. 


## Acknowledgements
This project is built upon [2DGS](https://github.com/hbb1/2d-gaussian-splatting). The TSDF fusion for extracting mesh is based on [Open3D](https://github.com/isl-org/Open3D). We thank all the authors for their great repos. 

