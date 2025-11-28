"""
GPU 版本的 Minecraft Simulator

特性：
- GPU 硬件加速渲染（VirtualGL）
- 支持 LLM action string 格式
- 支持标准 Gym action 格式
- 与 CPU 版本接口兼容
"""

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from datetime import datetime

import cv2
import yaml
import numpy as np
from PIL import Image

# MineStudio GPU imports - 使用 MineStudio_gpu symlink
from MineStudio_gpu.minestudio.simulator.entry import MinecraftSim
from MineStudio_gpu.minestudio.simulator.callbacks import (
    SpeedTestCallback,
    RecordCallback,
    SummonMobsCallback,
    MaskActionsCallback,
    RewardsCallback,
    CommandsCallback,
    TaskCallback,
    FastResetCallback,
    JudgeResetCallback,
    InitInventoryCallback
)

try:
    from MineStudio_gpu.minestudio.simulator.callbacks import ResetTempleteCallback
except ImportError:
    ResetTempleteCallback = None

# raycraft_gpu utils imports
# 支持两种导入方式：作为包导入 和 直接运行
try:
    # 作为包导入时（from raycraft_gpu.mc_simulator import ...）
    from .utils.action_converter import ActionFromLLMConverter
    from .utils.sim_callbacks_loader import load_simulator_setup_from_yaml
except ImportError:
    # 直接运行时（python raycraft_gpu/mc_simulator.py）
    from utils.action_converter import ActionFromLLMConverter
    from utils.sim_callbacks_loader import load_simulator_setup_from_yaml


class MCSimulator:
    """
    GPU 版本的 Minecraft Simulator

    支持两种 action 格式：
    1. LLM string: '<think>...</think><answer>[{"action": "forward"}]</answer>'
    2. Standard dict/array: {"forward": 1, ...} 或 np.array([...])
    """

    def __init__(self, config=None, config_path=None, output_dir=None,
                 display_port=None, env_port=None, working_dir=None):
        """
        初始化 GPU Simulator

        Args:
            config: 配置字典（优先于 config_path）
            config_path: YAML 配置文件路径
            output_dir: 输出目录（视频、日志等）
            display_port: DISPLAY 端口号（用于资源隔离）
            env_port: Minecraft 环境端口号（用于资源隔离）
            working_dir: 工作目录（用于资源隔离）
        """
        # 配置来源：优先使用 config 字典，否则使用 config_path
        self.config = config
        self.config_path = config_path
        self.output_dir = output_dir or "output"

        # 资源管理参数
        self.display_port = display_port
        self.env_port = env_port
        self.working_dir = working_dir

        # 状态变量
        self.simulator = None
        self.action_converter = None
        self._obs_shape = None
        self.last_action_string = '[{"action": "attack", "yaw": 0.0, "pitch": 0.0}]'

    def reset(self, config_path=None):
        """
        重置环境

        Args:
            config_path: 可选的新配置路径

        Returns:
            obs: 观察
            info: 信息字典
        """
        if config_path:
            self.config_path = config_path

        # 加载配置：优先使用 config 字典，否则使用 config_path
        if self.config:
            env_overrides = self.config
        elif self.config_path:
            with open(self.config_path, 'r', encoding='utf-8') as file:
                env_overrides = yaml.safe_load(file)
        else:
            raise ValueError("Either config or config_path must be provided in __init__")

        # 设置资源隔离环境变量（如果提供）
        if self.display_port is not None:
            os.environ['DISPLAY'] = f':{self.display_port}'
            print(f"[MCSimulator] Set DISPLAY=:{self.display_port}")

        if self.env_port is not None:
            os.environ['MC_ENV_PORT'] = str(self.env_port)
            print(f"[MCSimulator] Set MC_ENV_PORT={self.env_port}")

        if self.working_dir is not None:
            # 确保工作目录存在
            Path(self.working_dir).mkdir(parents=True, exist_ok=True)
            # 创建 output 子目录（视频等会保存到这里）
            output_dir = Path(self.working_dir) / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            self.output_dir = str(output_dir)
            # 设置环境变量让 MineStudio 使用正确的输出目录
            os.environ['MC_OUTPUT_DIR'] = self.output_dir
            print(f"[MCSimulator] Using working_dir={self.working_dir}")
            print(f"[MCSimulator] Using output_dir={self.output_dir}")

        # 解析观察尺寸
        obs_w = int(env_overrides.get('obs_width', env_overrides.get('obs_w', 640)))
        obs_h = int(env_overrides.get('obs_height', env_overrides.get('obs_h', 360)))

        # 支持 'resolution' 键：[W, H] 或 {width: W, height: H}
        resolution = env_overrides.get('resolution')
        if isinstance(resolution, (list, tuple)) and len(resolution) == 2:
            obs_w, obs_h = int(resolution[0]), int(resolution[1])
        elif isinstance(resolution, dict):
            obs_w = int(resolution.get('width', obs_w))
            obs_h = int(resolution.get('height', obs_h))

        # 其他配置
        preferred_biome = env_overrides.get('preferred_spawn_biome', 'plains')
        action_type = env_overrides.get('action_type', 'agent')
        timestep_limit = int(env_overrides.get('timestep_limit', 1000))
        seed = int(env_overrides.get('seed', 0))

        # 构建 reward_fn 字典（MineStudio 需要）
        reward_fn = {}
        reward_conf = env_overrides.get('reward_conf', {})
        reward_fn['type'] = reward_conf.get('event', 'None')
        reward_fn['gt_position'] = reward_conf.get('gt_position', [0, 0, 0])
        reward_fn['gt_rotation'] = reward_conf.get('gt_rotation', [0, 0])

        # 初始化 MinecraftSim（GPU 版本）
        self.simulator = MinecraftSim(
            obs_size=(obs_w, obs_h),
            preferred_spawn_biome=preferred_biome,
            action_type=action_type,
            timestep_limit=timestep_limit,
            seed=seed,
            reward_fn=reward_fn
        )

        # 初始化 action converter（用于 LLM string 转换）
        self.action_converter = ActionFromLLMConverter(
            map_camera_to_11=True,   # 21×21 → 11×11
            return_numpy=True        # 返回 np.array([int])
        )

        self._obs_shape = (obs_h, obs_w, 3)

        # 重置环境
        obs, info = self.simulator.reset()
        return obs, info

    def step(self, action):
        """
        执行一步

        Args:
            action: 可以是：
                1. LLM string: '<think>...</think><answer>[{"action": "forward"}]</answer>'
                2. dict/array: Minecraft action

        Returns:
            obs: 观察
            reward: 奖励
            terminated: 是否终止
            truncated: 是否截断
            info: 信息字典
        """
        # 如果是字符串，检查格式并转换
        if isinstance(action, str):
            if self.check_action_string(action):
                # 格式正确，转换为 Minecraft action
                action = self.action_converter.convert(action, self._obs_shape)
                self.last_action_string = action  # 保存最后正确的 action
            else:
                # 格式错误，使用上一次正确的 action
                print(f'[WARNING] Invalid action string format, using last valid action')
                action = self.action_converter.convert(self.last_action_string, self._obs_shape)

        # 执行 step
        obs, reward, terminated, truncated, info = self.simulator.step(action)

        # 微小的 step reward
        reward += 0.001

        return obs, reward, terminated, truncated, info

    def check_action_string(self, action_string: str):
        """
        检查 LLM action string 格式是否正确

        格式要求：
        1. 必须是 <think></think><answer></answer> 格式
        2. answer 里必须有 [] 的 list 形式的 string
        3. list 里 item 是 dict
        4. dict 里必须有 action 这个 key
        5. action 对应的 value 必须是 action space 里面的字段
        6. yaw 和 pitch 必须在固定区间内

        Args:
            action_string: LLM 输出的 action string

        Returns:
            bool: 是否格式正确
        """
        try:
            if not isinstance(action_string, str):
                return False

            # 1) 必须包含 <think></think><answer></answer> 格式
            has_think = "<think>" in action_string and "</think>" in action_string
            has_answer = "<answer>" in action_string and "</answer>" in action_string
            if not (has_think and has_answer):
                return False

            # 确保顺序：</think> 在 <answer> 之前
            if action_string.index("</think>") > action_string.index("<answer>"):
                return False

            # 2) 从 <answer>...</answer> 中提取内容
            m = re.search(r"<answer>(.*?)</answer>", action_string, flags=re.DOTALL)
            if not m:
                return False
            answer_payload = m.group(1).strip()

            # 提取 list
            data = self._extract_list_from_answer(answer_payload)
            if data is None:
                return False

            # 3) 必须是 list
            if not isinstance(data, list):
                return False

            # 定义合法动作集合
            base_actions = {
                "attack", "use", "drop", "jump", "inventory",
                "forward", "back", "left", "right", "sprint", "sneak"
            }

            # 4) & 5) 检查每个 item
            for item in data:
                if not isinstance(item, dict):
                    return False
                if "action" not in item:
                    return False

                a_val = item.get("action")
                if not isinstance(a_val, str):
                    return False
                a = a_val.strip().lower()

                # 检查 action 是否合法
                valid = False
                if a in base_actions:
                    valid = True
                elif a.startswith("hotbar."):
                    try:
                        n = int(a.split(".")[-1])
                        if 1 <= n <= 9:
                            valid = True
                    except Exception:
                        valid = False

                if not valid:
                    return False

                # 6) 检查 yaw 和 pitch 范围
                if "yaw" in item:
                    try:
                        yaw_val = float(item["yaw"])
                    except Exception:
                        return False
                    if yaw_val < -180.0 or yaw_val > 180.0:
                        return False

                if "pitch" in item:
                    try:
                        pitch_val = float(item["pitch"])
                    except Exception:
                        return False
                    if pitch_val < -90.0 or pitch_val > 90.0:
                        return False

            return True

        except Exception:
            return False

    def _extract_list_from_answer(self, text: str):
        """从 answer 文本中提取 JSON list"""
        # 先尝试整体解析
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                return obj
            if isinstance(obj, str):
                inner = json.loads(obj)
                if isinstance(inner, list):
                    return inner
        except Exception:
            pass

        # 扫描找到第一个合法的 JSON list 子串
        in_str = False
        esc = False
        stack = 0
        start_idx = None

        for i, ch in enumerate(text):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            else:
                if ch == '"':
                    in_str = True
                    continue
                if ch == '[':
                    if stack == 0:
                        start_idx = i
                    stack += 1
                elif ch == ']':
                    if stack > 0:
                        stack -= 1
                        if stack == 0 and start_idx is not None:
                            candidate = text[start_idx:i + 1]
                            try:
                                cand_obj = json.loads(candidate)
                                if isinstance(cand_obj, list):
                                    return cand_obj
                            except Exception:
                                try:
                                    cand_obj = json.loads(json.loads(candidate))
                                    if isinstance(cand_obj, list):
                                        return cand_obj
                                except Exception:
                                    pass
        return None

    def close(self):
        """关闭环境"""
        if self.simulator:
            self.simulator.close()


# 向后兼容：保留旧的测试代码结构
if __name__ == "__main__":
    # 切换到项目根目录
    import os
    project_root = Path(__file__).parent.parent
    os.chdir(project_root)
    print(f"[INFO] 工作目录: {os.getcwd()}")

    # 简单测试
    config_path = "configs/kill/kill_zombie_with_record.yaml"

    sim = MCSimulator(config_path)
    obs, info = sim.reset()

    print(f"[TEST] Environment initialized")
    print(f"[TEST] Obs shape: {obs['image']['image'].shape if 'image' in obs else 'N/A'}")

    # 测试 LLM action string
    test_action = '<think>attack</think><answer>[{"action": "attack", "yaw": 0.0, "pitch": 0.0}]</answer>'

    for i in range(10):
        obs, reward, terminated, truncated, info = sim.step(test_action)
        print(f"[TEST] Step {i+1}: reward={reward:.3f}, done={terminated or truncated}")

        if terminated or truncated:
            print(f"[TEST] Episode finished")
            break

    sim.close()
    print("[TEST] Test completed!")
