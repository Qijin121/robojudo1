import logging
import os
import json
import yaml
from pathlib import Path
import numpy as np
from typing import Union, Tuple, Dict, Any
import onnxruntime as ort
from datetime import datetime

from robojudo.environment.utils.mujoco_viz import MujocoVisualizer
from robojudo.policy import Policy, policy_registry
# 使用自定义配置类
from robojudo.config.g1.policy.my_policy_cfg import MyCustomPolicyCfg
from robojudo.tools.dof import DoFConfig
from robojudo.utils.progress import ProgressBar
from robojudo.utils.rotation import TransformAlignment
from robojudo.utils.util_func import matrix_from_quat, subtract_frame_transforms,quat_rotate_inverse_np

logger = logging.getLogger(__name__)


# 创建调试输出目录
DEBUG_DIR = Path("robojudo_debug") / datetime.now().strftime("%Y%m%d_%H%M%S")
DEBUG_DIR.mkdir(parents=True, exist_ok=True)
logger.info(f"[MyCustomPolicy] Debug outputs will be saved to: {DEBUG_DIR}")

@policy_registry.register
class MyCustomPolicy(Policy):
    """
    适配 G1 机器人 29 自由度的自定义策略
    """
    cfg_policy: MyCustomPolicyCfg

    def __init__(self, cfg_policy: MyCustomPolicyCfg, device):
        # 1. 初始化推理引擎 (ONNX)
        sess_options = ort.SessionOptions()

        # 支持 Jetson tensorrt
        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device == "tensorrt":
            providers = [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        else:
            raise ValueError(f"Unknown device: {device}")

        self.session = ort.InferenceSession(cfg_policy.policy_file, sess_options, providers=providers)
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        # 尝试加载与 ONNX 同名的 sidecar json（包含 in_keys/out_keys 映射）
        try:
            with open(cfg_policy.policy_file.replace(".onnx", ".json"), "r") as f:
                    self._onnx_meta = json.load(f)
            self.out_keys = [k if isinstance(k, str) else tuple(k) for k in self._onnx_meta["out_keys"]]
    
        except Exception as e:
            logger.warning("[MyCustomPolicy] Failed to load ONNX sidecar json: %s", e)
            self._onnx_meta = None
        
        # 直接使用 yaml 配置（参考 base_policy.py），不从 modelmeta 动态解析
        # 尝试使用与 policy 文件同名的 .yaml（如果 cfg_policy.policy_file 指向 .onnx）
        policy_yaml_path = Path(cfg_policy.policy_file)
        policy_yaml_path = policy_yaml_path.with_suffix(".yaml")

        if policy_yaml_path.exists():
            with open(policy_yaml_path, "r", encoding="utf-8") as file:
                policy_config = yaml.load(file, Loader=yaml.FullLoader)
        else:
            logger.warning(f"[MyCustomPolicy] Policy YAML not found at {policy_yaml_path}; proceeding without loaded policy_config.")
            policy_config = {}
    
        self.obs_cfg = policy_config["observation"]

        cfg_policy_new = cfg_policy.model_copy()

        self.motion_anchor_body_index = 0
        
        self._semantic_action_output_indices = self._load_action_output_indices(cfg_policy.policy_file)

        # 3. 调用父类初始化（处理 dof_config 等）
        super().__init__(cfg_policy=cfg_policy_new, device=device)

        # 4. 参数加载
        self.action_scales = np.asarray(self.cfg_policy.action_scales)
        self.action_beta = self.cfg_policy.action_beta

        self.max_timestep = self.cfg_policy.max_timestep
        self.command = None
        self.command_init_align = None
        self._command_init_align_setup_done = False
        self.command_size = len(self.cfg_policy.action_dof.joint_names) * 2
        
        self.reset()

    def _prepare_policy(self):
        pass

    @staticmethod
    def _shape_to_static(shape):
        return [1 if (d is None or isinstance(d, str)) else int(d) for d in shape]

    def _load_action_output_indices(self, policy_file: str) -> list[int]:
        json_path = Path(policy_file).with_suffix(".json")
        if not json_path.exists():
            raise FileNotFoundError(
                f"[MyCustomPolicy] Required sidecar json not found: {json_path}. "
                "Strict mode requires exported ONNX and json metadata to be aligned."
            )

        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            out_keys = data.get("out_keys", [])
            priorities = ["action", "loc", "scale"]
            indices: list[int] = []
            for key in priorities:
                for idx, item in enumerate(out_keys):
                    if isinstance(item, str) and item == key:
                        indices.append(idx)
                    elif isinstance(item, list) and len(item) > 0 and item[-1] == key:
                        indices.append(idx)
            if len(indices) == 0:
                raise ValueError(
                    f"[MyCustomPolicy] No semantic action key found in out_keys of {json_path}. "
                    "Expected one of: action/loc/scale."
                )
            return indices
        except Exception as exc:
            raise RuntimeError(
                f"[MyCustomPolicy] Failed to parse sidecar json '{json_path}' in strict mode: {exc}"
            ) from exc
    
    def reset(self):
        self.timestep: float = self.cfg_policy.start_timestep
        self.last_action = np.zeros(len(self.cfg_policy.action_dof.joint_names), dtype=np.float32)
        self.flag_motion_done = False
        self.play_speed = 1.0
        self.joint_pos_history_steps = [0, 1, 2, 3, 4, 8]
        self.joint_pos_history_buffer_size = max(self.joint_pos_history_steps) + 1
        # 初始化历史缓冲区
        # joint_pos_history 记录完整的 29 维关节状态（训练时使用）
        self.joint_pos_history_buffer = np.zeros((self.joint_pos_history_buffer_size, 29), dtype=np.float32)
        # prev_actions 记录策略输出的动作（23 维）
        self.prev_actions_buffer = np.zeros((23, 3), dtype=np.float32)
        # 前一步的观测值
        self.prev_projected_gravity = np.zeros(3, dtype=np.float32)
        self.prev_root_ang_vel = np.zeros(3, dtype=np.float32)
        # 29 维的默认姿态（用于扩展 23 维到 29 维）
        self.default_dof_pos_29 = np.zeros(29, dtype=np.float32)
        if len(self.default_dof_pos) == 23:
            # 前 23 维使用 action_dof 的默认值，后 6 维保持为 0
            self.default_dof_pos_29[:23] = self.default_dof_pos
        else:
            self.default_dof_pos_29 = self.default_dof_pos.copy()
        self.pbar = None

    def post_step_callback(self, commands: list[str] | None = None):
        self.timestep += 1 * self.play_speed

        if self.pbar:
            self.pbar.set(self.timestep)

        if 0 < self.max_timestep <= self.timestep:
            self.play_speed = 0.0
            self.flag_motion_done = True

        for command in commands or []:
            match command:
                case "[MOTION_RESET]":
                    self.reset()
                case "[MOTION_FADE_IN]":
                    self.play_speed = 1.0
                case "[MOTION_FADE_OUT]":
                    self.play_speed = 0.0

    def _get_ref_body_pos_future_local(self, ctrl_data):
        target_keys = ["MyCtrl"]
        motion_res = next((ctrl_data[k] for k in target_keys if k in ctrl_data), None)
        if motion_res is None:
            raise KeyError("No matching my controller found for ref_body_pos_future_local.")

        ref_body_pos_future_local = motion_res["ref_body_pos_future_local"].copy()
        return ref_body_pos_future_local

    def _get_ref_joint_pos_future(self, ctrl_data):
        target_keys = ["MyCtrl"]
        motion_res = next((ctrl_data[k] for k in target_keys if k in ctrl_data), None)
        if motion_res is None:
            raise KeyError("No matching my controller found for ref_joint_pos_future.")

        ref_joint_pos_future = motion_res["ref_joint_pos_future"].copy()
        return ref_joint_pos_future

    def _get_ref_motion_phase(self, ctrl_data):
        target_keys = ["MyCtrl"]
        motion_res = next((ctrl_data[k] for k in target_keys if k in ctrl_data), None)
        if motion_res is None:
            raise KeyError("No matching my controller found for ref_motion_phase.")

        ref_motion_phase = motion_res["ref_motion_phase"].copy()
        return ref_motion_phase
    def quat_rotate_inverse_numpy(self,q: np.ndarray, v: np.ndarray) -> np.ndarray:
        shape = v.shape
        assert q.shape[:-1] == v.shape[:-1], "q and v must have the same batch size"
        q = q.reshape(-1, 4)
        v = v.reshape(-1, 3)
        # q_w corresponds to the scalar part of the quaternion
        q_w = q[:, 0]
        # q_vec corresponds to the vector part of the quaternion
        q_vec = q[:, 1:]

        # Calculate a
        a = v * (2.0 * q_w**2 - 1.0)[:, np.newaxis]

        # Calculate b
        b = np.cross(q_vec, v) * q_w[:, np.newaxis] * 2.0

        # Calculate c
        dot_product = np.sum(q_vec * v, axis=1, keepdims=True)
        c = q_vec * dot_product * 2.0

        return (a - b + c).reshape(shape)
    def get_observation(self, env_data, ctrl_data):
        """
        参考 common.py，完善观测量的计算逻辑，直接使用 policy 内部维护的历史缓冲区
        """
        dof_pos = env_data.dof_pos   # 当前关节位置 (23 或 29 维)
        dof_vel = env_data.dof_vel   # 当前关节速度 (23 或 29 维)
        ang_vel = env_data.base_ang_vel
        lin_vel = env_data.base_lin_vel
        ref_body_pos_future_local = self._get_ref_body_pos_future_local(ctrl_data)
        ref_joint_pos_future = self._get_ref_joint_pos_future(ctrl_data)
        ref_motion_phase = self._get_ref_motion_phase(ctrl_data)
        # print("[DEBUG] ref_body_pos_future_local:", ref_body_pos_future_local)
        # print("[DEBUG] ref_joint_pos_future:", ref_joint_pos_future)
        # print("[DEBUG] ref_motion_phase:", ref_motion_phase)

        # 将 dof_pos 扩展到 29 维（如果需要）  
        dof_pos_29 = dof_pos.copy()
        
        # 更新历史关节位置缓冲区（29 维）
        self.joint_pos_history_buffer = np.roll(self.joint_pos_history_buffer, shift=1, axis=0)
        self.joint_pos_history_buffer[0, :] = dof_pos_29
        joint_pos_history = self.joint_pos_history_buffer[self.joint_pos_history_steps]

        # 更新历史动作缓冲区
        self.prev_actions_buffer = np.roll(self.prev_actions_buffer, shift=1, axis=1)
        self.prev_actions_buffer[:, 0] = self.last_action[:23]
        prev_actions = self.prev_actions_buffer

        # RoboJuDo 环境中的 base_quat 是 [x, y, z, w]；
        # BasePolicy/HDMI 观测链路使用 [w, x, y, z]。
        # 在策略输入边界处转换，确保与训练时一致。
        base_quat_xyzw = np.asarray(env_data.base_quat, dtype=np.float32)
        base_quat = base_quat_xyzw[[ 3,0, 1, 2]]  # -> [w, x, y, z]
        v = np.array([0, 0, -1], dtype=np.float32)

        # 计算当前的 projected_gravity 和 root_ang_vel（用于下一步）
        current_projected_gravity = self.quat_rotate_inverse_numpy(base_quat[None, :], v[None, :]).astype(np.float32)
        # 在 BasePolicy 中 root_ang_vel 来自 IMU 机体系角速度，不做世界系旋转
        current_root_ang_vel = np.asarray(ang_vel, dtype=np.float32)
        
        # 使用前一步的观测值
        # projected_gravity_history = self.prev_projected_gravity.reshape(-1)
        # root_ang_vel_history = self.prev_root_ang_vel.reshape(-1)

        projected_gravity_history = current_projected_gravity.copy()
        root_ang_vel_history = current_root_ang_vel.copy()

        # object 观测（按需求全部置 0）
        object_xy_b = np.zeros(2, dtype=np.float32)
        object_heading_b = np.zeros(2, dtype=np.float32)
        ref_contact_pos_b_dim = 6
        object_obs_cfg = {}
        if isinstance(getattr(self, "obs_cfg", None), dict):
            object_obs_cfg = self.obs_cfg.get("object", {}) or {}
        if isinstance(object_obs_cfg, dict):
            ref_contact_cfg = object_obs_cfg.get("ref_contact_pos_b", {}) or {}
            if isinstance(ref_contact_cfg, dict):
                offsets = ref_contact_cfg.get("contact_target_pos_offset", None)
                if isinstance(offsets, (list, tuple)) and len(offsets) > 0:
                    ref_contact_pos_b_dim = len(offsets) * 3
        ref_contact_pos_b = np.zeros(ref_contact_pos_b_dim, dtype=np.float32)



        # Build a name->array map of computed observation pieces
        obs_map = {
            "ref_body_pos_future_local": np.asarray(ref_body_pos_future_local, dtype=np.float32).reshape(-1),
            "ref_joint_pos_future": np.asarray(ref_joint_pos_future, dtype=np.float32).reshape(-1),
            "ref_motion_phase": np.asarray(ref_motion_phase, dtype=np.float32).reshape(-1),
            "object_xy_b": object_xy_b,
            "object_heading_b": object_heading_b,
            "ref_contact_pos_b": ref_contact_pos_b,
            "root_ang_vel_history": np.asarray(root_ang_vel_history, dtype=np.float32).reshape(-1),
            "projected_gravity_history": np.asarray(projected_gravity_history, dtype=np.float32).reshape(-1),
            "joint_pos_history": np.asarray(joint_pos_history.flatten(), dtype=np.float32).reshape(-1),
            "prev_actions": np.asarray(prev_actions.flatten(), dtype=np.float32).reshape(-1),

        }
        # print("[DEBUG] prev_actions:", prev_actions)
        # 按照 obs_cfg 构建分组观测数据，每组内部扁平化
        obs_group_map: dict[str, np.ndarray] = {}
        # ...existing code...
        
        if getattr(self, "obs_cfg", None) is not None:
            for group_name, items in self.obs_cfg.items():
                group_parts = []
                if isinstance(items, dict):
                    for item_key in items.keys():
                        # print(f"[DEBUG] item_key: {item_key}, group_name: {group_name}")
                        if item_key in obs_map:
                            part = obs_map[item_key]
                            group_parts.append(part)
                            continue
                        key_variants = [item_key, item_key.lower(), item_key.replace(" ", "_")]
                        for kv in key_variants:
                            if kv in obs_map:
                                part = obs_map[kv]
                                group_parts.append(part)
                                break
                    if len(group_parts) > 0:
                        group_arr = np.concatenate([p.reshape(-1) for p in group_parts], axis=-1)
                        obs_group_map[group_name] = group_arr

        # 构建 ONNX 输入字典：直接按组名映射
        # print("[DEBUG] obs_group_map:", obs_group_map)
        ort_inputs = {}
        for group_name, group_data in obs_group_map.items():
            if group_name in self.input_names:
                ort_inputs[group_name] = group_data.reshape(1, -1)

        extras = {
            "ref_body_pos_future_local": ref_body_pos_future_local,
            "ref_joint_pos_future": ref_joint_pos_future,
            "ref_motion_phase": ref_motion_phase,
            "obs_groups": obs_group_map,
            "CALLBACK": ["[MOTION_DONE]"] if self.flag_motion_done else [],
        }
        
        # 更新前一步的观测值缓冲区（为下一步做准备）
        self.prev_projected_gravity = current_projected_gravity.copy()
        self.prev_root_ang_vel = current_root_ang_vel.copy()
        
        return ort_inputs, extras

    def get_action(self, ort_inputs: dict) -> np.ndarray:
        """
        执行推理并进行 Action Scale 缩放
        
        Args:
            ort_inputs: 已经格式化好的 ONNX 输入字典 (由 get_observation 返回)
        """

        # 运行 ONNX 推理
        ort_outputs = self.session.run(self.output_names, ort_inputs)
        ort_outputs = {k: v for k, v in zip(self.out_keys, ort_outputs)}

        # 调试输出 ONNX 推理结果
        # print("[DEBUG] ort_outputs:")
        # for k, v in ort_outputs.items():
        #     print(f"  Output {k}: shape={np.asarray(v).shape}, dtype={np.asarray(v).dtype}")
        #     print(np.asarray(v))


        # 直接取 'action' 输出
        if "action" not in ort_outputs:
            raise RuntimeError("[MyCustomPolicy] No 'action' output found in ONNX outputs.")
        actions = np.asarray(ort_outputs["action"]).squeeze()
        self.last_action = actions.copy()
        expected_action_dim = len(self.cfg_policy.action_dof.joint_names)
        if actions.shape[0] != expected_action_dim:
            # print(f"[MyCustomPolicy][WARN] Action dim mismatch: model_action_dim={actions.shape[0]}, cfg_action_dof={expected_action_dim}. Auto-padding or truncating.")
            if actions.shape[0] < expected_action_dim:
                padded = np.zeros(expected_action_dim, dtype=actions.dtype)
                padded[:actions.shape[0]] = actions
                actions = padded
            else:
                actions = actions[:expected_action_dim]

        
        # 平滑处理 (Action Beta)
        # actions = (1 - self.action_beta) * self.last_action + self.action_beta * actions
        # self.last_action = actions.copy()

        # print("[DEBUG] actions (raw):", actions)
                # 调试输出 action_scales
        # print("[DEBUG] action_scales:", self.action_scales)
        # 应用缩放 (你在配置中定义的 [0.25] * 29)
        scaled_actions = actions * self.action_scales
        
        return scaled_actions
