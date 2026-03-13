from robojudo.policy.policy_cfgs import MyCustomPolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig

# 基于 g1.py 的物理参数映射
class MyCustomDoF(DoFConfig):
    # 与当前自定义 ONNX 动作维度对齐（23DoF）
    joint_names: list[str] = [
        "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
        "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
        "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
        "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint",
        "right_shoulder_pitch_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint",
        "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_ankle_roll_joint",
        "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
        "left_elbow_joint", "right_elbow_joint",
        "left_wrist_roll_joint", "right_wrist_roll_joint", "left_wrist_pitch_joint", "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint"
    ]
    
    # 对应 default_joint_pos
    # 注意：修改手臂关节让其自然下垂，与训练时保持一致（避免深度图中看到手臂）
    default_pos: list[float] | None = [
        -0.31200000643730164,  # left_hip_pitch_joint
        -0.31200000643730164,  # right_hip_pitch_joint
        0.0,                   # waist_yaw_joint
        0.0,                   # left_hip_roll_joint
        0.0,                   # right_hip_roll_joint
        0.0,                   # waist_roll_joint
        0.0,                   # left_hip_yaw_joint
        0.0,                   # right_hip_yaw_joint
        0.0,                   # waist_pitch_joint
        0.6690000295639038,    # left_knee_joint
        0.6690000295639038,    # right_knee_joint
        0.2,                   # left_shoulder_pitch_joint - 改为0.8让手臂向下
        0.2,                   # right_shoulder_pitch_joint - 改为0.8让手臂向下
        -0.3630000054836273,   # left_ankle_pitch_joint
        -0.3630000054836273,   # right_ankle_pitch_joint
        0.2,                  # left_shoulder_roll_joint - 改为0.05让手臂贴近身体
        -0.2,                 # right_shoulder_roll_joint - 改为-0.05让手臂贴近身体
        0.0,                   # left_ankle_roll_joint
        0.0,                   # right_ankle_roll_joint
        0.0,                   # left_shoulder_yaw_joint
        0.0,                   # right_shoulder_yaw_joint
        0.6,                   # left_elbow_joint - 保持伸直
        0.6,                   # right_elbow_joint - 保持伸直
        0.0,                   # left_wrist_roll_joint
        0.0,                   # right_wrist_roll_joint
        0.0,                   # left_wrist_pitch_joint
        0.0,                   # right_wrist_pitch_joint
        -0.4,                  # left_wrist_yaw_joint
        0.4,                   # right_wrist_yaw_joint
    ]

    # 对应 JSON 中的 stiffness 数组
    stiffness: list[float] | None = [
        40.179, 40.179, 40.179, 99.098, 99.098, 28.501, 40.179, 40.179, 28.501,
        99.098, 99.098, 14.251, 14.251, 28.501, 28.501, 14.251, 14.251, 28.501,
        28.501, 14.251, 14.251, 14.251, 14.251,4.0,
        4.0,
        4.0,
        4.0,
        4.0,
        4.0
    ]

    # 对应 JSON 中的 damping 数组
    damping: list[float] | None = [
        2.558, 2.558, 2.558, 6.309, 6.309, 1.814, 2.558, 2.558, 1.814,
        6.309, 6.309, 0.907, 0.907, 1.814, 1.814, 0.907, 0.907, 1.814,
        1.814, 0.907, 0.907, 0.907, 0.907,0.9072228670120239,
        0.9072228670120239,
        1.0681414604187012,
        1.0681414604187012,
        1.0681414604187012,
        1.0681414604187012
    ]


class MyCustomPolicyCfg(MyCustomPolicyCfg):
    robot: str = "g1"
    policy_type: str = "MyCustomPolicy"
    policy_name: str = "MyCustomPolicy"
    custom_policy_file: str = ( "/home/dm/projects/RoboJuDo/assets/models/g1/custom_model/policy-62uy26ex-unknown.onnx")

    @property
    def policy_file(self) -> str:
        return self.custom_policy_file

    obs_dof: DoFConfig = MyCustomDoF()
    action_dof: DoFConfig = obs_dof

    action_beta: float = 1.0
    # beyondmimic特有，暂时不确定
    without_state_estimator: bool = True
    
    action_scales: list[float] = [
        0.548, 0.548, 0.548,
        0.351, 0.351, 0.439,
        0.548, 0.548, 0.439, 
        0.351, 0.351, 0.439,
        0.439, 0.439, 0.439,
        0.439, 0.439, 0.439,
        0.439, 0.439, 0.439,
        0.439, 0.439,
        0,0,0,0,0,0
    ]