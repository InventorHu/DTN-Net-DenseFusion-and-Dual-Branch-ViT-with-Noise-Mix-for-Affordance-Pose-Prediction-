import numpy as np
import pickle
import argparse
import sys
from scipy.spatial.transform import Rotation as R


def load_pickle_compat(path):
    """Load NumPy 1.x/2.x-generated pickle files in either NumPy series."""
    try:
        import numpy._core  # noqa: F401
    except ImportError:
        sys.modules.setdefault('numpy._core', np.core)
        sys.modules.setdefault('numpy._core.multiarray', np.core.multiarray)
        sys.modules.setdefault('numpy._core.numeric', np.core.numeric)
        sys.modules.setdefault('numpy._core._multiarray_umath', np.core._multiarray_umath)
    with open(path, 'rb') as stream:
        return pickle.load(stream)

# --------------------------
# 1. Affordance Evaluation (with division-by-zero protection)
# --------------------------
def affordance_eval(affordance_list, result):
    """
    Evaluate affordance prediction performance.
    Fixed edge cases: division by zero, invalid weight averaging.
    Args:
        affordance_list: list of target affordance classes
        result: loaded result dictionary from detection
    Returns:
        mIoU: mean Intersection over Union
        Acc: overall point-wise accuracy
        mAcc: mean per-class accuracy
    """
    num_correct = 0
    num_all = 0
    num_points = {aff: 0 for aff in affordance_list}
    num_label_points = {aff: 0 for aff in affordance_list}
    num_correct_fg_points = {aff: 0 for aff in affordance_list}
    num_correct_bg_points = {aff: 0 for aff in affordance_list}
    num_union_points = {aff: 0 for aff in affordance_list}
    num_appearances = {aff: 0 for aff in affordance_list}

    for shape in result:
        for affordance in shape['affordance']:
            if affordance not in affordance_list:
                continue
            
            label = np.transpose(shape['full_shape']['label'][affordance])
            prediction = shape['result'][affordance][0]
            
            num_appearances[affordance] += 1
            if label.shape != prediction.shape:
                raise ValueError(
                    f"Shape mismatch for {affordance}: label={label.shape}, "
                    f"prediction={prediction.shape}"
                )
            point_count = label.size
            num_correct += np.sum(label == prediction)
            num_all += point_count
            num_points[affordance] += point_count
            num_label_points[affordance] += np.sum(label == 1.0)
            num_correct_fg_points[affordance] += np.sum((label == 1.0) & (prediction == 1.0))
            num_correct_bg_points[affordance] += np.sum((label == 0.0) & (prediction == 0.0))
            num_union_points[affordance] += np.sum((label == 1.0) | (prediction == 1.0))
    
    # Convert to numpy arrays for safe calculation
    correct_fg = np.array(list(num_correct_fg_points.values()))
    union = np.array(list(num_union_points.values()))
    weights = np.array(list(num_appearances.values()))
    total_points = np.array(list(num_points.values()))
    
    # Safe IoU calculation (avoid division by zero)
    iou_values = np.where(union != 0, correct_fg / union, 0.0)
    if np.sum(weights) != 0:
        mIoU = np.average(iou_values, weights=weights)
    else:
        mIoU = np.mean(iou_values)
    
    # Overall accuracy
    Acc = num_correct / num_all if num_all != 0 else 0.0

    # Per-class accuracy
    total_correct_per_class = np.array(list(num_correct_fg_points.values())) + np.array(list(num_correct_bg_points.values()))
    acc_per_class = np.where(total_points != 0, total_correct_per_class / total_points, 0.0)
    mAcc = np.mean(acc_per_class)
    
    return mIoU, Acc, mAcc

# --------------------------
# 2. Pose Evaluation — simple quaternion+translation L2 (早期版本)
# --------------------------

def _quat_trans_distance(gt_poses, pred_poses):
    """
    计算 GT(g,7) 与 Pred(p,7) 之间的 7D 距离矩阵 [g, p]。
    前4维为四元数，采用 min(||q1-q2||, ||q1+q2||) 处理 double-cover；
    后3维为平移，L2 距离。
    最终合并为欧氏距离。
    """
    gt_quat = gt_poses[:, np.newaxis, :4]   # [g, 1, 4]
    gt_trans = gt_poses[:, np.newaxis, 4:]  # [g, 1, 3]
    pred_quat = pred_poses[np.newaxis, :, :4]   # [1, p, 4]
    pred_trans = pred_poses[np.newaxis, :, 4:]  # [1, p, 3]

    # 四元数双覆盖: dist_quat = min(||q1 - q2||, ||q1 + q2||)
    diff_sub = gt_quat - pred_quat           # [g, p, 4]
    diff_add = gt_quat + pred_quat           # [g, p, 4]
    dist_quat_sq = np.minimum(
        np.sum(diff_sub ** 2, axis=-1),
        np.sum(diff_add ** 2, axis=-1)
    )

    # 平移部分
    diff_trans = gt_trans - pred_trans       # [g, p, 3]
    dist_trans_sq = np.sum(diff_trans ** 2, axis=-1)

    return np.sqrt(dist_quat_sq + dist_trans_sq)


def pose_eval(result):
    """
    用四元数+平移的 L2 距离评估 pose（处理四元数 double-cover）。
    GT 从 4×4 矩阵转为 [quat4, trans3] = 7D；
    Pred 从 [axis-angle3, trans3] 转为 [quat4, trans3] = 7D。
    """
    all_min_dist = []
    all_rate = []
    for obj in result:
        for affordance in obj['affordance']:
            gt_matrices = obj['pose'][affordance]
            pred_raw = obj['result'][affordance][1]  # (n, 6) [axis-angle3, trans3]

            if len(gt_matrices) == 0 or len(pred_raw) == 0:
                continue

            # GT: 4×4 → [quat4, trans3]
            gt_poses = np.array([
                np.concatenate((R.from_matrix(p[:3, :3]).as_quat(), p[:3, 3]), axis=0)
                for p in gt_matrices
            ])
            # Pred: [aa3, trans3] → [quat4, trans3]
            pred_quats = R.from_rotvec(pred_raw[:, :3]).as_quat()
            pred_poses = np.concatenate([pred_quats, pred_raw[:, 3:6]], axis=1)

            # 距离矩阵（处理四元数 double-cover）
            distances = _quat_trans_distance(gt_poses, pred_poses)  # [n_gt, n_pred]

            # Coverage rate: GT 中被至少一个预测覆盖的比例（阈值 0.2）
            rate = np.sum(np.any(distances <= 0.2, axis=1)) / len(gt_matrices)
            all_rate.append(rate)

            # ESM: 两组 pose 之间的最小 L2 距离（丢弃太远的对）
            min_distance = np.min(distances)
            if min_distance <= 1.0:
                all_min_dist.append(min_distance)

    mESM = np.mean(np.array(all_min_dist)) if all_min_dist else 0.0
    mCR = np.mean(np.array(all_rate)) if all_rate else 0.0
    return mESM, mCR

# --------------------------
# 3. Main Evaluation Pipeline
# --------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate affordance and pose prediction results (no data filtering)"
    )
    parser.add_argument("--result", required=True, help="Path to result .pkl file")
    args = parser.parse_args()

    # Official affordance label list used in training
    AFFORDANCE_LIST = [
        'grasp to pour', 'grasp to stab', 'stab', 'pourable', 'lift',
        'wrap_grasp', 'listen', 'contain', 'displaY', 'grasp to cut',
        'cut', 'wear', 'openable', 'grasp'
    ]

    # Load full detection results
    result = load_pickle_compat(args.result)
    
    # Run evaluation
    mIoU, Acc, mAcc = affordance_eval(AFFORDANCE_LIST, result)
    print(f"[Affordance] mIoU: {mIoU:.4f}, Acc: {Acc:.4f}, mAcc: {mAcc:.4f}")
    
    mESM, mCR = pose_eval(result)
    print(f"[Pose] mESM: {mESM:.4f}, mCR: {mCR:.4f}")

if __name__ == "__main__":
    main()
