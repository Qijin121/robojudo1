import logging
import time

import joblib
import numpy as np
from scipy.spatial.transform import Rotation as sRot

from robojudo.controller import Controller, ctrl_registry
from robojudo.controller.ctrl_cfgs import MyCtrlCfg
from robojudo.utils.util_func import calc_heading_quat_inv_np

logger = logging.getLogger(__name__)


@ctrl_registry.register
class MyCtrl(Controller):
    cfg_ctrl: MyCtrlCfg

    def __init__(self, cfg_ctrl, env, device="cpu"):
        super().__init__(cfg_ctrl=cfg_ctrl, env=env, device=device)

        self.motion_path = self.cfg_ctrl.motion_path
        self.motion_data = self._load_motion_data(self.motion_path)

        self.body_pos_w = np.asarray(self.motion_data["body_pos_w"], dtype=np.float32)
        self.body_quat_w = np.asarray(self.motion_data["body_quat_w"], dtype=np.float32)
        self.joint_pos = np.asarray(self.motion_data["joint_pos"], dtype=np.float32)
        self._motion_quat_order = self._infer_motion_quat_order(self.body_quat_w)

        self.num_frames = self.body_pos_w.shape[0]
        self.num_bodies = self.body_pos_w.shape[1]
        if self.num_frames <= 0:
            raise ValueError(f"Motion file has no frames: {self.motion_path}")

        self.future_steps = np.asarray(self.cfg_ctrl.future_steps, dtype=np.int64)
        self.motion_duration_second = self.cfg_ctrl.motion_duration_second

        self.anchor_index = self.cfg_ctrl.anchor_index
        self.key_body_id = np.asarray(self.cfg_ctrl.key_body_id, dtype=np.int64)
        self.key_joint_id = np.asarray(self.cfg_ctrl.key_joint_id, dtype=np.int64)

        if self.anchor_index >= self.num_bodies:
            raise ValueError(f"anchor_index {self.anchor_index} out of range for {self.num_bodies} bodies")

        remapped_key_body_id = self.key_body_id.copy()
        off_by_one_mask = remapped_key_body_id == self.num_bodies
        if np.any(off_by_one_mask):
            logger.warning(
                "[MyCtrl] Remapping key_body_id == num_bodies (%d) to %d for direct motion format.",
                self.num_bodies,
                self.num_bodies - 1,
            )
            remapped_key_body_id[off_by_one_mask] = self.num_bodies - 1

        invalid_key_body = remapped_key_body_id[(remapped_key_body_id < 0) | (remapped_key_body_id >= self.num_bodies)]
        if invalid_key_body.size > 0:
            raise ValueError(
                f"Invalid key_body_id {invalid_key_body.tolist()} for {self.num_bodies} bodies in {self.motion_path}"
            )
        self.key_body_id = remapped_key_body_id

        self.dt = 0.02
        self.frame_idx = 0
        self._debug_print_count = 0
        self._get_future_motion_targets()

    def _infer_motion_quat_order(self, body_quat: np.ndarray) -> str:
        """Infer whether motion quaternions are [w,x,y,z] or [x,y,z,w]."""
        flat = body_quat.reshape(-1, 4)
        if flat.shape[0] == 0:
            return "wxyz"
        sample = flat[: min(2048, flat.shape[0])]
        mean_abs_first = float(np.mean(np.abs(sample[:, 0])))
        mean_abs_last = float(np.mean(np.abs(sample[:, 3])))
        # Heuristic: for near-upright motions, scalar part tends to dominate.
        if mean_abs_last > mean_abs_first + 0.05:
            logger.warning("[MyCtrl] Detected motion quaternion order: xyzw. Converting to wxyz for policy observations.")
            return "xyzw"
        logger.info("[MyCtrl] Detected motion quaternion order: wxyz.")
        return "wxyz"

    def _load_motion_data(self, motion_path: str) -> dict:
        loaded = joblib.load(motion_path)

        if isinstance(loaded, dict) and {"body_pos_w", "body_quat_w", "joint_pos"}.issubset(loaded.keys()):
            return loaded

        if isinstance(loaded, dict) and len(loaded) == 1:
            first_val = next(iter(loaded.values()))
            if isinstance(first_val, dict) and {"body_pos_w", "body_quat_w", "joint_pos"}.issubset(first_val.keys()):
                return first_val

        raise ValueError(
            f"Unsupported motion format in {motion_path}. "
            "Expected dict with keys ['body_pos_w','body_quat_w','joint_pos']."
        )

    def post_step_callback(self, commands: list[str] | None = None):
        self.frame_idx = (self.frame_idx + 1) % self.num_frames
        self._get_future_motion_targets()
        super().post_step_callback(commands)

    def reset(self):
        self.frame_idx = 0
        self._get_future_motion_targets()

    def _quat_rotate_inverse_batch(self, quat_xyzw: np.ndarray, vec: np.ndarray) -> np.ndarray:
        # Vectorized batch inverse quaternion rotation, matching torch logic
        # quat_xyzw: (..., 4), vec: (..., 3)
        shape = vec.shape
        quat = quat_xyzw.reshape(-1, 4)
        vec_flat = vec.reshape(-1, 3)
        # Extract xyz and w
        w = quat[:, 0:1]
        xyz = quat[:, 1:4]
        # Cross products
        t = np.cross(xyz, vec_flat) * 2.0
        result = (vec_flat - w * t + np.cross(xyz, t))
        return result.reshape(shape).astype(np.float32)

    @staticmethod
    def normalize(x: np.ndarray) -> np.ndarray:
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    # 工具函数：只保留四元数的yaw分量
    def yaw_quat(self, quat: np.ndarray) -> np.ndarray:
        """Extract the yaw component of a quaternion.

        Args:
            quat: The orientation in (w, x, y, z). Shape is (..., 4)

        Returns:
            A quaternion with only yaw component.
        """
        shape = quat.shape
        quat_yaw = quat.copy().reshape(-1, 4)
        qw = quat_yaw[:, 0]
        qx = quat_yaw[:, 1]
        qy = quat_yaw[:, 2]
        qz = quat_yaw[:, 3]
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        quat_yaw[:] = 0.0
        quat_yaw[:, 3] = np.sin(yaw / 2)
        quat_yaw[:, 0] = np.cos(yaw / 2)
        quat_yaw = MyCtrl.normalize(quat_yaw)
        return quat_yaw.reshape(shape)

    def _get_future_motion_targets(self):
        # Align with HDMI BasePolicy motion observation timing:
        # _motion_obs.update() increments t before sampling future targets.
        t = (self.frame_idx + 1) % self.num_frames
        obs_idx = (t + self.future_steps) % self.num_frames
        num_steps = obs_idx.shape[0]

        # print(f"[MyCtrl] key_body_id: {self.key_body_id}")



        ref_body_pos_future = self.body_pos_w[obs_idx][:, self.key_body_id, :]  # [num_steps, n_key_bodies, 3]
        # print("[DEBUG] ref_body_pos_future (after key_body_id) shape:", ref_body_pos_future.shape)
        # if ref_body_pos_future.size > 0:
        #     print("[DEBUG] ref_body_pos_future (after key_body_id) sample:", ref_body_pos_future)
        ref_body_quat_future = self.body_quat_w[obs_idx][:, self.key_body_id, :]  # [num_steps, n_key_bodies, 4]
        if self._motion_quat_order == "xyzw":
            ref_body_quat_future = ref_body_quat_future[..., [3, 0, 1, 2]]
        ref_joint_pos_future = self.joint_pos[obs_idx]

        # anchor 只用 anchor_index
        anchor_pos = ref_body_pos_future[:, 0:1, :]  # [num_steps, 1, 3]
        anchor_quat = ref_body_quat_future[:, 0:1, :]  # [num_steps, 1, 4]

        # 扩展到 [num_steps, n_key_bodies, ...]
        anchor_pos = np.tile(anchor_pos, (1, ref_body_pos_future.shape[1], 1))
        anchor_quat = np.tile(anchor_quat, (1, ref_body_quat_future.shape[1], 1))

        # 只保留yaw分量
        # anchor_heading_inv = np.stack([calc_heading_quat_inv_np(q) for q in anchor_quat.reshape(-1, 4)], axis=0).astype(np.float32).reshape(anchor_quat.shape)
        # anchor_heading_inv = self.yaw_quat(anchor_heading_inv)
        anchor_heading_inv = self.yaw_quat(anchor_quat)
        # anchor_pos的z轴归零
        anchor_pos_zero_z = anchor_pos.copy()
        anchor_pos_zero_z[..., 2] = 0.0

        # print("[DEBUG] anchor_pos shape:", anchor_pos_zero_z.shape)
        # if anchor_pos.size > 0:
        #     print("[DEBUG] anchor_pos sample:", anchor_pos_zero_z)
        # print("[DEBUG] anchor_quat shape:", anchor_heading_inv.shape)
        # if anchor_heading_inv.size > 0:
        #     print("[DEBUG] anchor_quat sample:", anchor_heading_inv)

        rel_pos = ref_body_pos_future - anchor_pos_zero_z
        local_ref_body_pos = self._quat_rotate_inverse_batch(anchor_heading_inv, rel_pos)

        self._obs_ref_body_pos_future_local = local_ref_body_pos.astype(np.float32)
        self._obs_ref_joint_pos_future = ref_joint_pos_future[:, self.key_joint_id].reshape(-1).astype(np.float32)
        # print("[DEBUG] _obs_ref_joint_pos_future shape:", self._obs_ref_joint_pos_future.shape)
        # if self._obs_ref_joint_pos_future.size > 0:
        #     print("[DEBUG] _obs_ref_joint_pos_future sample:", self._obs_ref_joint_pos_future)

        # print("[DEBUG] _obs_ref_body_pos_future_local shape:", self._obs_ref_body_pos_future_local.shape)
        # if self._obs_ref_body_pos_future_local.size > 0:
        # if 100 < self._debug_print_count < 105:
        #     print("[DEBUG] _obs_ref_body_pos_future_local sample:", self._obs_ref_body_pos_future_local)
        #     if self._debug_print_count==104:
        #         self._debug_print_count = 0
        #         print("[DEBUG] Resetting debug print count.")
        self._debug_print_count += 1
        # 使用类似ref_motion_phase的方式计算phase
        motion_steps = int(self.motion_duration_second / self.dt)
        ref_motion_phase = (t % motion_steps) / motion_steps
        ref_motion_phase = np.round(ref_motion_phase, 3)
        self._obs_ref_motion_phase = np.array([ref_motion_phase], dtype=np.float32)
        # print("[DEBUG] ref_motion_phase:", ref_motion_phase, "shape:", np.shape(ref_motion_phase))

    def get_data(self):
        ctrl_data = {
            "ref_body_pos_future_local": self._obs_ref_body_pos_future_local.copy(),
            "ref_joint_pos_future": self._obs_ref_joint_pos_future.copy(),
            "ref_motion_phase": self._obs_ref_motion_phase.copy(),
        }

        return ctrl_data


if __name__ == "__main__":
    from pprint import pprint

    from robojudo.config.g1.ctrl.g1_motion_ctrl_cfg import G1MyCtrlCfg

    motion_ctrl = MyCtrl(
        cfg_ctrl=G1MyCtrlCfg(motion_name="custom_npz/motion"),
        env=None,
    )

    while True:
        ctrl_data = motion_ctrl.get_data()
        _, commands = motion_ctrl.process_triggers(ctrl_data)
        motion_ctrl.post_step_callback(commands)
        pprint(ctrl_data)
        pprint(commands)
        time.sleep(0.1)
