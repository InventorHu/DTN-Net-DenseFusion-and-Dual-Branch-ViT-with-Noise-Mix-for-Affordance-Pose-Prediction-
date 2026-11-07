import os
import torch
from gorilla.config import Config
import argparse
import pickle
from tqdm import tqdm
import random
from pathlib import Path
from utils import build_model, set_random_seed

DEVICE = torch.device('cuda')


# Argument Parser
def parse_args():
    parser = argparse.ArgumentParser(description="Test a model")
    parser.add_argument("--config", required=True, help="test config file path")
    parser.add_argument("--checkpoint", required=True, help="path to checkpoint model")
    parser.add_argument("--test_data", required=True, help="path to test_data")
    parser.add_argument("--output", default=None, help="output result.pkl path")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    cfg = Config.fromfile(args.config)
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.training_cfg.gpu
    if not torch.cuda.is_available():
        raise RuntimeError("PTN-Net evaluation requires a CUDA-capable GPU.")

    if cfg.get('seed') is not None:
        set_random_seed(cfg.seed, deterministic=cfg.training_cfg.get('deterministic', True))

    model = build_model(cfg).to(DEVICE)
    print("Loading checkpoint....")
    _, extension = os.path.splitext(args.checkpoint)
    checkpoint = torch.load(
        args.checkpoint, map_location=DEVICE, weights_only=True
    )
    if extension == '.t7':
        state_dict = checkpoint
    elif extension == '.pth':
        state_dict = checkpoint['model_state']
    else:
        raise ValueError("Checkpoint must use the .t7 or .pth extension.")
    model.load_state_dict(state_dict, strict=True)
    
    with open(args.test_data, 'rb') as f:
        shape_data = pickle.load(f)
    # Match ThreeDAPDataset exactly so the held-out test objects are identical.
    split_seed = int(cfg.data.get('split_seed', 42))
    random.Random(split_seed).shuffle(shape_data)
    shape_data = shape_data[int(0.8 * len(shape_data)):]

    print("Detecting")
    model.eval()
    with torch.no_grad():
        for shape in tqdm(shape_data):
            xyz = torch.from_numpy(shape['full_shape']['coordinate']).unsqueeze(0).float().cuda()
            shape['result'] = {
                text: [*(model.detect_and_sample(
                    xyz,
                    text,
                    int(cfg.training_cfg.get('n_sample_val', 200)),
                    float(cfg.training_cfg.get('guide_w1', 0.8)),
                    float(cfg.training_cfg.get('guide_w2', 0.8)),
                ))]
                for text in shape['affordance']
            }
    
    output_path = Path(args.output) if args.output else Path(cfg.log_dir) / 'result.pkl'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('wb') as f:
        pickle.dump(shape_data, f)
    print(f"Saved results to {output_path}")
