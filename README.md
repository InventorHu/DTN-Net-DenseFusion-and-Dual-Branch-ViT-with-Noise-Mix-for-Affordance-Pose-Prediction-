<div align="center">

# PTN-Net

**Point Transformer Noise Fusion Network for Affordance-Pose Prediction in 3D Point Clouds**

PTN-Net jointly predicts language-conditioned affordance regions and corresponding
6-DoF poses from 3D point clouds.

<video src="assets/demo.mp4" controls width="100%"></video>

[▶ Watch the demo video](assets/demo.mp4)

</div>

## Environment

The provided environment uses Python 3.8, PyTorch 2.0.1, and CUDA 11.8.

```bash
git clone https://github.com/InventorHu/PTN-Net.git
cd PTN-Net

conda env create -f environment.yml
conda activate ptn-net
```

## Pretrained Models

Download the pretrained text encoder and PTN-Net checkpoint from
[Google Drive](https://drive.google.com/drive/folders/1nyfqMzwksW-tf6ZIKK9UAZ6u5r3YJmsl?usp=drive_link).

Place the downloaded files as follows:

```text
PTN-Net/
├── full_shape_release.pkl
├── pre-trained_model/
│   └── open_clip_pytorch_model.bin
└── log/
    └── detectiondiffusion/
        └── best_model.t7
```

## Inference

Run inference on the test split:

```bash
python detect.py \
  --config config/detectiondiffusion.py \
  --checkpoint log/detectiondiffusion/best_model.t7 \
  --test_data full_shape_release.pkl \
  --output log/detectiondiffusion/result.pkl
```

The predictions are saved to `log/detectiondiffusion/result.pkl`.

## Evaluation

```bash
python evaluate_results.py \
  --result log/detectiondiffusion/result.pkl
```

## Visualization

```bash
python visualize.py \
  --result_file log/detectiondiffusion/result.pkl \
  --visualize result \
  --output_dir result_pictures
```

Rendered images are saved to `result_pictures/`.
