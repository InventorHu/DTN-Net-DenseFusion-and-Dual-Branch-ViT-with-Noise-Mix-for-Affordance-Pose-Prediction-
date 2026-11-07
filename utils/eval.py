import numpy as np
from scipy.spatial.distance import cdist


def _quat_trans_distance(gt_poses, pred_poses):
    """
    计算 GT(g,7) 与 Pred(p,7) 之间的 7D 距离矩阵 [g, p]。
    前4维为四元数，采用 min(||q1-q2||, ||q1+q2||) 处理 double-cover；
    后3维为平移，L2 距离。最终合并为欧氏距离。
    """
    gt_quat = gt_poses[:, np.newaxis, :4]       # [g, 1, 4]
    gt_trans = gt_poses[:, np.newaxis, 4:]      # [g, 1, 3]
    pred_quat = pred_poses[np.newaxis, :, :4]   # [1, p, 4]
    pred_trans = pred_poses[np.newaxis, :, 4:]  # [1, p, 3]

    diff_sub = gt_quat - pred_quat        # [g, p, 4]
    diff_add = gt_quat + pred_quat        # [g, p, 4]
    dist_quat_sq = np.minimum(
        np.sum(diff_sub ** 2, axis=-1),
        np.sum(diff_add ** 2, axis=-1)
    )

    diff_trans = gt_trans - pred_trans    # [g, p, 3]
    dist_trans_sq = np.sum(diff_trans ** 2, axis=-1)

    return np.sqrt(dist_quat_sq + dist_trans_sq)


def affordance_eval(affordance_list, result):
    """兼容旧版：逐 shape 遍历 result 列表计算 affordance 指标。"""
    num_correct = 0
    num_all = 0
    num_points = {aff: 0 for aff in affordance_list}
    num_label_points = {aff: 0 for aff in affordance_list}
    num_correct_fg_points = {aff: 0 for aff in affordance_list}
    num_correct_bg_points = {aff: 0 for aff in affordance_list}
    num_union_points = {aff: 0 for aff in affordance_list}

    for shape in result:
        for affordance in shape['affordance']:
            label = np.transpose(shape['full_shape']['label'][affordance])
            prediction = shape['result'][affordance][0]

            num_correct += np.sum(label == prediction)
            num_all += 2048
            num_points[affordance] += 2048
            num_label_points[affordance] += np.sum(label == 1.)
            num_correct_fg_points[affordance] += np.sum((label == 1.) & (prediction == 1.))
            num_correct_bg_points[affordance] += np.sum((label == 0.) & (prediction == 0.))
            num_union_points[affordance] += np.sum((label == 1.) | (prediction == 1.))
    mIoU = np.mean(np.array(list(num_correct_fg_points.values())) / np.array(list(num_union_points.values())))
    Acc = num_correct / num_all
    mAcc = np.mean((np.array(list(num_correct_fg_points.values())) + np.array(list(num_correct_bg_points.values()))) /
                   np.array(list(num_points.values())))

    return mIoU, Acc, mAcc


def pose_eval(gt_poses, pred_poses):
    """
    四元数+平移 L2 距离，处理 double-cover (q ≡ -q)。
    gt_poses[id][aff] → (m, 7) [quat4, trans3]
    pred_poses[id][aff] → (n, 7) [quat4, trans3]
    """
    all_min_dist = []
    all_rate = []
    for id in range(len(gt_poses)):
        for affordance in gt_poses[id].keys():
            gt = gt_poses[id][affordance]
            pred = pred_poses[id][affordance]

            distances = _quat_trans_distance(gt, pred)

            rate = np.sum(np.any(distances <= 0.2, axis=1)) / len(gt)
            all_rate.append(rate)

            min_distance = np.min(distances)
            if min_distance <= 1.0:
                all_min_dist.append(min_distance)
    return np.mean(np.array(all_min_dist)), np.mean(np.array(all_rate))
