# GPU 版本迁移计划

**日期:** 2025-11-20
**目标:** 将 deepeyes 项目的 GPU simulator 移植到 raycraft_gpu，并集成 Ray 并行架构

---

## 📍 现状分析

### 源代码位置 (deepeyes 项目)

```
/mnt/shared-storage-user/leishanzhe/repo/deepeyes/verl/workers/agent/envs/mc/
├── mc_simulator.py          # GPU 版本 simulator（单环境）
├── MineStudio/              # GPU 优化的 MineStudio（new_sim 分支）
└── utils/
    ├── action_converter.py  # LLM action → Minecraft action
    ├── action_mapping.py    # Action space 定义
    └── sim_callbacks_loader.py  # 从 YAML 加载 callbacks
```

### 目标位置 (raycraft 项目)

```
/mnt/shared-storage-user/leishanzhe/repo/raycraft/
├── raycraft_gpu/            # 新建的 GPU 版本目录
│   ├── __init__.py         ✅ 已创建
│   ├── ray/                ✅ 已从 CPU 版本复制
│   │   ├── client.py       # MCRayClient（批量创建接口）
│   │   ├── actors.py       # MCEnvActor（Ray actor 包装）
│   │   ├── pool.py         # EnvPool（UUID 管理）
│   │   └── global_pool.py
│   ├── utils/              ✅ 已从 CPU 版本复制（需要合并 deepeyes 版本）
│   └── mc_simulator.py     ⏳ 需要替换成 deepeyes 的 GPU 版本
└── MineStudio/             ⏳ 需要指向 GPU 版本
```

---

## 🎯 核心差异分析

### 1. `mc_simulator.py` 差异

| 维度 | deepeyes (GPU) | raycraft (CPU) |
|------|----------------|----------------|
| 类名 | `MCSimulator(ToolBase)` | `MCSimulator` (普通类) |
| reset 参数 | `(raw_prompt, multi_modal_data, origin_multi_modal_data, config, uuid)` | `(config_path)` |
| step 参数 | `execute(action_string: str)` | `step(action)` |
| Action 格式 | LLM string `<think></think><answer>[...]</answer>` | 直接 action dict/array |
| MineStudio 路径 | 硬编码 deepeyes 路径 | 使用相对路径 |

**关键点：**
- ✅ **deepeyes 版本支持 GPU** - 使用 `MinecraftSim` 并配置了 resolution、seed 等
- ❌ **接口不兼容** - 需要适配 Ray client 的调用方式
- ❌ **继承了 ToolBase** - raycraft 不需要这个，要去掉

---

### 2. `utils/` 差异

| 文件 | raycraft (CPU) | deepeyes (GPU) | 处理方式 |
|------|---------------|---------------|----------|
| action_converter.py | ✅ 简单版本 | ✅ 完整版本（支持 LLM） | **用 deepeyes 版本替换** |
| action_mapping.py | ✅ 基础映射 | ✅ 完整映射（21x21 camera） | **用 deepeyes 版本替换** |
| sim_callbacks_loader.py | ✅ | ✅ | **对比后保留更完整的** |

---

### 3. MineStudio 版本

| 版本 | 位置 | 分支 | 用途 |
|------|------|------|------|
| CPU | `raycraft/MineStudio` | `master` 或其他 | CPU 渲染 |
| GPU | `deepeyes/.../MineStudio` | `new_sim` | GPU 渲染 |

**决策：**
- ❓ **选项 A:** 在 raycraft 创建 `MineStudio_gpu/` submodule 指向 GPU 分支
- ❓ **选项 B:** 修改现有 `MineStudio/` 在 gpu 分支切换到 `new_sim`
- ✅ **推荐选项 B** - 因为 git 分支已经隔离了 CPU/GPU

---

## 🛠️ 迁移步骤

### 阶段 1: 复制 GPU 基础代码

#### 1.1 复制 GPU simulator
```bash
cp /mnt/shared-storage-user/leishanzhe/repo/deepeyes/verl/workers/agent/envs/mc/mc_simulator.py \
   /mnt/shared-storage-user/leishanzhe/repo/raycraft/raycraft_gpu/mc_simulator.py
```

#### 1.2 复制 GPU utils（覆盖）
```bash
cp /mnt/shared-storage-user/leishanzhe/repo/deepeyes/verl/workers/agent/envs/mc/utils/*.py \
   /mnt/shared-storage-user/leishanzhe/repo/raycraft/raycraft_gpu/utils/
```

#### 1.3 配置 MineStudio GPU 版本
```bash
cd /mnt/shared-storage-user/leishanzhe/repo/raycraft/MineStudio
git checkout new_sim  # 或创建新分支指向 deepeyes 的 MineStudio
```

---

### 阶段 2: 适配 Ray 架构

#### 2.1 修改 `mc_simulator.py`

**需要修改的地方：**

```python
# ❌ 删除 ToolBase 继承
class MCSimulator(ToolBase):  # 删除
    ...

# ✅ 改为普通类
class MCSimulator:
    def __init__(self, config_path, output_dir=None):
        # 简化参数，只保留必要的
        ...

# ❌ 删除 execute() 方法
def execute(self, action_string: str, **kwargs):
    ...

# ✅ 改为标准 step() 方法
def step(self, action):
    """
    Args:
        action: 可以是：
            1. LLM string: '<think>...</think><answer>[...]</answer>'
            2. dict/array: Minecraft action
    """
    # 检测 action 类型，自动转换
    if isinstance(action, str):
        action = self.action_converter.convert(action, self._obs_shape)

    obs, reward, terminated, truncated, info = self.simulator.step(action)
    return obs, reward, terminated, truncated, info

# ✅ 简化 reset()
def reset(self, config_path=None):
    """简化接口，与 CPU 版本一致"""
    if config_path:
        self.config_path = config_path

    # 从 YAML 加载配置
    with open(self.config_path, 'r') as f:
        env_overrides = yaml.safe_load(f)

    # 初始化 MinecraftSim（保留 GPU 配置）
    self.simulator = MinecraftSim(...)

    return self.simulator.reset()
```

**关键修改：**
1. ❌ 删除 `ToolBase` 继承 - raycraft 不需要
2. ❌ 删除所有硬编码路径 - 使用相对路径
3. ✅ `execute()` → `step()` - 标准 Gym 接口
4. ✅ 简化 `reset()` 参数 - 只需要 `config_path`
5. ✅ 保留 GPU 特性 - `obs_size`, `seed`, `reward_fn` 等配置

---

#### 2.2 适配 `ray/actors.py`

**检查是否需要修改 GPU 资源分配：**

```python
# raycraft_gpu/ray/actors.py

# CPU 版本
@ray.remote
class MCEnvActor:
    ...

# GPU 版本（如果需要）
@ray.remote(num_gpus=0.1)  # 每个环境占用 0.1 GPU
class MCEnvActor:
    ...
```

**决策：**
- ✅ **先不修改** - 测试单机多环境时，不设置 `num_gpus` 也能共享 GPU
- ⏳ **性能优化时再调整** - 根据实际 GPU 使用情况

---

#### 2.3 修改 import 路径

**raycraft_gpu/mc_simulator.py 需要修改的 import：**

```python
# ❌ 删除 deepeyes 硬编码路径
import sys
sys.path.insert(0, "/mnt/shared-storage-user/leishanzhe/repo/deepeyes")

# ❌ 删除 verl 相关 import
from verl.workers.agent.tool_envs import ToolBase
from verl.workers.agent.envs.mc.MineStudio.minestudio.simulator.entry import MinecraftSim

# ✅ 改为相对路径
from MineStudio.minestudio.simulator.entry import MinecraftSim
from MineStudio.minestudio.simulator.callbacks import (...)

# ✅ 使用 raycraft_gpu 内部 utils
from .utils.action_converter import ActionFromLLMConverter
from .utils.sim_callbacks_loader import load_simulator_setup_from_yaml
```

---

### 阶段 3: 测试验证

#### 3.1 单环境测试

```python
# test_single_env.py
from raycraft_gpu.mc_simulator import MCSimulator

config_path = "configs/kill/kill_zombie_with_record.yaml"
sim = MCSimulator(config_path)

obs, info = sim.reset()
print(f"Obs shape: {obs['image']['image'].shape}")

# 测试 LLM string action
action_str = '<think>attack</think><answer>[{"action": "attack", "yaw": 0.0, "pitch": 0.0}]</answer>'
obs, reward, done, truncated, info = sim.step(action_str)
print(f"Reward: {reward}, Done: {done}")

sim.close()
```

#### 3.2 Ray 并行测试

```python
# test_batch_create.py
from raycraft_gpu import MCRayClient

# 批量创建 5 个环境
uuids = MCRayClient.create_batch(
    num_envs=5,
    config_path="configs/kill/kill_zombie_with_record.yaml"
)

print(f"Created {len(uuids)} environments: {uuids}")

# 测试第一个环境
client = MCRayClient(uuid=uuids[0])
obs = client.reset()
result = client.step('[{"action": "forward"}]')
print(f"Reward: {result.reward}, Done: {result.done}")

client.close()
```

#### 3.3 GPU 资源监控

```bash
# 运行测试时监控 GPU
watch -n 1 nvidia-smi
```

**验证指标：**
- [ ] 单环境能正常 reset 和 step
- [ ] 5 个环境能并行创建
- [ ] GPU 内存 <500MB/环境
- [ ] 无 CUDA 错误
- [ ] 视频录制正常

---

### 阶段 4: 文档更新

#### 4.1 更新 `DIFFERENCES.md`

记录实际差异：
- `mc_simulator.py` 的修改点
- `utils/` 文件的替换
- MineStudio 分支切换

#### 4.2 创建 `docs/gpu-setup.md`

记录 GPU 环境搭建：
- VirtualGL 安装
- CUDA 依赖
- 环境变量配置

---

## ⚠️ 潜在风险

### 1. Import 路径冲突

**问题：** deepeyes 的代码有很多硬编码路径

**解决：**
- 全局搜索替换 `/mnt/shared-storage-user/leishanzhe/repo/deepeyes` → 相对路径
- 使用 `pathlib.Path(__file__).parent` 获取相对路径

### 2. MineStudio 版本差异

**问题：** GPU MineStudio 的 `new_sim` 分支可能与 CPU 版本 API 不同

**解决：**
- 先测试 `MinecraftSim` 初始化参数
- 对比 CPU/GPU 版本的 callbacks 差异
- 记录到 `DIFFERENCES.md`

### 3. Action 格式双重支持

**问题：** 需要同时支持 LLM string 和 dict/array action

**解决：**
```python
def step(self, action):
    if isinstance(action, str):
        # LLM format
        action = self.action_converter.convert(action, self._obs_shape)
    # else: 直接传递 dict/array
    return self.simulator.step(action)
```

---

## ✅ 成功标准

### 短期（1-2 天）
- [ ] 单环境能运行
- [ ] GPU 渲染正常工作
- [ ] LLM action string 能正确转换

### 中期（3-5 天）
- [ ] Ray 批量创建 10 个环境
- [ ] 所有环境并行运行无冲突
- [ ] GPU 内存不溢出

### 长期（1-2 周）
- [ ] 性能达标（60 FPS）
- [ ] 稳定运行 1000+ episodes
- [ ] 文档完整

---

## 🔗 相关文件

- [GPU 设计文档](gpu-design.md)
- [差异追踪](../DIFFERENCES.md)
- [CPU 版本 simulator](../raycraft/mc_simulator.py)
- [GPU 源码 simulator](/mnt/shared-storage-user/leishanzhe/repo/deepeyes/verl/workers/agent/envs/mc/mc_simulator.py)
