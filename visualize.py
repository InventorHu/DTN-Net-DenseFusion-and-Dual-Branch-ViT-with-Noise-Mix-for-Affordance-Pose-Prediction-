import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import trimesh
import numpy as np
import pickle
import argparse
import sys
from scipy.spatial.transform import Rotation as R
from scipy.spatial.distance import cdist
import pyrender
from PIL import Image
from utils.visualization import create_gripper_marker  # 保留原始夹爪创建函数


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

# 原始颜色配置
color_code_1 = np.array([0, 0, 255])    # 蓝色：可用性点云
color_code_2 = np.array([0, 255, 0])    # 绿色：夹爪姿态
num_pose = 5  # 每个物体-功能对可视化的姿势数量
DEFAULT_MESM_THRESHOLD = 0.2  # Match evaluate_results.py coverage threshold.


def parse_args():
    """解析命令行参数，保留原始参数+新增多视角参数"""
    parser = argparse.ArgumentParser(description="Visualize affordance and gripper poses (with evaluation set filter)")
    parser.add_argument("--result_file", required=True, help="Path to the result.pkl file")
    parser.add_argument("--visualize", choices=["result", "pose"], default="result",
                        help="Choose to visualize 'result' or 'pose' data")
    parser.add_argument("--category", type=str, default="Mug", help="Filter by semantic class (e.g., 'Mug')")
    parser.add_argument("--mesm_threshold", type=float, default=DEFAULT_MESM_THRESHOLD, help="mESM threshold for valid poses")
    parser.add_argument("--output_dir", type=str, default="./result_pictures",
                        help="Output directory for visualization images")
    parser.add_argument("--num_views", type=int, default=1,
                        help="每个 affordance 的视角数（默认1=原始视角，8=环绕一圈）")
    args = parser.parse_args()
    return args


def filter_evaluation_data(result_data):
    """Return all entries; detect.py has already selected the held-out test split."""
    total = len(result_data)
    eval_data = result_data
    print(f"\n=== 测试结果数据 ===")
    print(f"总数据量: {total} 个物体")
    print(f"用于可视化: {len(eval_data)} 个物体")
    return eval_data


def get_best_poses_by_mESM(pred_poses, gt_poses, top_k=5, mesm_threshold=0.2):
    """按mESM筛选最优姿态（保留你的筛选规则）"""
    if len(pred_poses) == 0 or len(gt_poses) == 0:
        return [], []
    # 提取平移向量  pred_poses: (n,6) [axis-angle 3, trans 3]
    gt_trans = np.array([pose[:3, 3] for pose in gt_poses if pose.shape == (4,4)])
    pred_trans = np.array([pose[3:6] for pose in pred_poses if len(pose) >= 6])
    if len(gt_trans) == 0 or len(pred_trans) == 0:
        return [], []
    # 计算mESM
    distance_matrix = cdist(gt_trans, pred_trans)
    pred_mesm = distance_matrix.min(axis=0)
    # 过滤并排序
    valid_mask = pred_mesm <= mesm_threshold
    valid_pred_indices = np.where(valid_mask)[0]
    if len(valid_pred_indices) == 0:
        return [], []
    valid_mesm = pred_mesm[valid_pred_indices]
    sorted_indices = valid_pred_indices[np.argsort(valid_mesm)[:top_k]]
    # 获取最优姿态
    best_poses = [pred_poses[i] for i in sorted_indices]
    return best_poses, [pred_mesm[i] for i in sorted_indices]


def render_scene_from_camera(scene, image_path, camera_pose=None):
    """保留原始的渲染逻辑，新增可选 camera_pose 参数支持多视角"""
    pr_scene = pyrender.Scene(bg_color=[255, 255, 255, 255])

    # Add lighting（原始光照配置）
    directional_light = pyrender.DirectionalLight(color=np.ones(3), intensity=5.0)
    point_light = pyrender.PointLight(color=np.ones(3), intensity=10.0)
    pr_scene.add(directional_light, pose=np.eye(4))
    pr_scene.add(point_light, pose=np.array([
        [1, 0, 0, 0.5],
        [0, 1, 0, 0.5],
        [0, 0, 1, 1],
        [0, 0, 0, 1]
    ]))

    # Add geometry to the scene（原始几何添加逻辑）
    for name, geometry in scene.geometry.items():
        if isinstance(geometry, trimesh.PointCloud):
            vertices = geometry.vertices
            colors = geometry.colors
            if colors.dtype == np.float64:
                colors = (colors * 255).astype(np.uint8)
            cloud = pyrender.Mesh.from_points(vertices, colors=colors)
            pr_scene.add(cloud)
        elif isinstance(geometry, trimesh.Trimesh):
            mesh = pyrender.Mesh.from_trimesh(geometry, smooth=False)
            pr_scene.add(mesh)

    # Set up the camera
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.0, aspectRatio=1.33)

    # 如果未传 camera_pose，使用原始默认视角
    if camera_pose is None:
        bounds = scene.bounds
        if bounds is not None:
            center = np.mean(bounds, axis=0)
            size = np.max(bounds[1] - bounds[0])
            distance = size * 2.0
            camera_pose = np.array([
                [1, 0, 0, center[0]],
                [0, 1, 0, center[1]],
                [0, 0, 1, center[2] + distance],
                [0, 0, 0, 1]
            ])
        else:
            camera_pose = np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0.12],
                [0, 0, 0, 1]
            ])

    pr_scene.add(camera, pose=camera_pose)

    # Render the scene
    renderer = pyrender.OffscreenRenderer(viewport_width=640, viewport_height=480)
    color, _ = renderer.render(pr_scene)

    # Save the image
    os.makedirs(os.path.dirname(image_path), exist_ok=True)
    Image.fromarray(color).save(image_path)
    renderer.delete()


def compute_azimuth_camera_pose(bounds, azim_deg, elev_deg=20):
    """根据包围盒计算指定方位角的相机位姿 (look-at 模型)"""
    center = np.mean(bounds, axis=0)
    size = np.max(bounds[1] - bounds[0])
    distance = size * 2.0

    azim_rad = np.deg2rad(azim_deg)
    elev_rad = np.deg2rad(elev_deg)

    # 球坐标 → 笛卡尔
    cam_x = center[0] + distance * np.cos(elev_rad) * np.sin(azim_rad)
    cam_y = center[1] - distance * np.cos(elev_rad) * np.cos(azim_rad)
    cam_z = center[2] + distance * np.sin(elev_rad)

    # look-at 朝向矩阵
    forward = center - np.array([cam_x, cam_y, cam_z])
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0, 0, 1])
    right = np.cross(forward, world_up)
    right = right / (np.linalg.norm(right) + 1e-10)
    up = np.cross(right, forward)
    up = up / (np.linalg.norm(up) + 1e-10)

    camera_pose = np.eye(4)
    camera_pose[:3, 0] = right
    camera_pose[:3, 1] = up
    camera_pose[:3, 2] = -forward
    camera_pose[:3, 3] = [cam_x, cam_y, cam_z]
    return camera_pose


if __name__ == "__main__":
    args = parse_args()

    # 加载结果文件
    try:
        result = load_pickle_compat(args.result_file)
        print(f"成功加载结果文件: {args.result_file}")
    except Exception as e:
        print(f"加载结果文件失败: {e}")
        exit(1)

    # 1. 筛选后20%的评估集数据（保留你的筛选规则）
    eval_data = filter_evaluation_data(result)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n=== 可视化配置 ===")
    print(f"目标类别: {args.category}")
    print(f"可视化模式: {args.visualize}")
    print(f"mESM阈值: {args.mesm_threshold}")
    print(f"每个 affordance 视角数: {args.num_views}")
    print(f"输出目录: {args.output_dir}")

    vis_count = 0
    # 2. 遍历评估集数据（仅筛选指定类别）
    for i, obj_data in enumerate(eval_data):
        # if obj_data['semantic class'] != args.category:
        #     continue

        # 遍历物体的每个可用性
        for affordance in obj_data['affordance']:
            try:
                # 生成带颜色的点云（原始逻辑）
                affordance_probs = obj_data['result'][affordance][0].flatten()
                colors = (affordance_probs[:, None] * color_code_1).astype(np.uint8)
                point_cloud = trimesh.points.PointCloud(
                    obj_data['full_shape']['coordinate'],
                    colors=colors
                )

                T_matrices = []
                if args.visualize == "result":
                    # 3. 按mESM筛选最优姿态（保留你的筛选规则）
                    pred_poses = obj_data['result'][affordance][1]
                    gt_poses = obj_data['pose'][affordance]
                    best_poses, _ = get_best_poses_by_mESM(
                        pred_poses, gt_poses, num_pose, args.mesm_threshold
                    )
                    # pose 格式：[axis-angle 3, translation 3]
                    for pose in best_poses:
                        transform = np.eye(4)
                        transform[:3, :3] = R.from_rotvec(pose[:3]).as_matrix()
                        transform[:3, 3] = pose[3:6]
                        T_matrices.append(transform)
                elif args.visualize == "pose":
                    # 原始的真实pose处理逻辑
                    poses_data = obj_data['pose'][affordance][:num_pose]
                    T_matrices = [np.eye(4) for _ in range(len(poses_data))]
                    for idx, pose in enumerate(poses_data):
                        T_matrices[idx][:3, :3] = pose[:3, :3]
                        T_matrices[idx][:3, 3] = pose[:3, 3]

                # 跳过无有效姿态的情况
                if len(T_matrices) == 0:
                    print(f"[物体{i}-{affordance}] 无有效姿态，跳过")
                    continue

                # 原始的夹爪创建逻辑（使用utils中的create_gripper_marker）
                grippers = [
                    create_gripper_marker(color=color_code_2/255).apply_transform(t)
                    for t in T_matrices
                ]

                # 多视角渲染
                safe_affordance = affordance.replace(" ", "_")
                scene = trimesh.Scene([point_cloud] + grippers)
                bounds = scene.bounds

                for vi in range(args.num_views):
                    if args.num_views == 1:
                        # 原始默认视角
                        camera_pose = None
                        suffix = ""
                    else:
                        azim = vi * 360.0 / args.num_views
                        camera_pose = compute_azimuth_camera_pose(bounds, azim)
                        suffix = f"_view{int(azim):03d}"

                    image_name = f"{safe_affordance}_{i}_{args.visualize}{suffix}.png"
                    image_path = os.path.join(args.output_dir, image_name)
                    render_scene_from_camera(scene, image_path, camera_pose=camera_pose)
                    vis_count += 1

                print(f"[{vis_count}] 成功保存: {safe_affordance}_{i} ×{args.num_views} 视角")

            except Exception as e:
                print(f"[物体{i}-{affordance}] 可视化失败: {e}")
                continue

    print(f"\n=== 可视化完成 ===")
    print(f"共生成 {vis_count} 张可视化图片")
    print(f"图片保存路径: {args.output_dir}")
