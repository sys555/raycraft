# 🔴 重要修复：GPU MineStudio 分离

**日期:** 2025-11-20
**问题:** CPU 和 GPU 的 MineStudio 是**两个完全不同的代码库**

---

## ✅ 已完成修复

### 1. 创建 GPU MineStudio Symlink

```bash
# 创建了 symlink
ln -s /mnt/shared-storage-user/leishanzhe/repo/deepeyes/verl/workers/agent/envs/mc/MineStudio MineStudio_gpu

# 现在项目结构：
MineStudio      → CPU 版本
MineStudio_gpu  → GPU 版本（symlink）
```

### 2. 修改 import 路径

**修改前（错误）：**
```python
from MineStudio.minestudio.simulator.entry import MinecraftSim  # ❌ 导入了 CPU 版本！
```

**修改后（正确）：**
```python
from MineStudio_gpu.minestudio.simulator.entry import MinecraftSim  # ✅ GPU 版本
```

### 3. 修复相对导入错误

**问题：** 直接运行 `python raycraft_gpu/mc_simulator.py` 时报错：
```
ImportError: attempted relative import with no known parent package
```

**修复：** 添加了兼容代码，支持两种导入方式：

```python
# 支持两种导入方式：作为包导入 和 直接运行
try:
    # 作为包导入时（from raycraft_gpu.mc_simulator import ...）
    from .utils.action_converter import ActionFromLLMConverter
except ImportError:
    # 直接运行时（python raycraft_gpu/mc_simulator.py）
    from utils.action_converter import ActionFromLLMConverter
```

---

## 🧪 现在可以测试了！

### 方式 1：直接运行 mc_simulator.py

```bash
export PYTHONPATH=/mnt/shared-storage-user/leishanzhe/repo/raycraft:/mnt/shared-storage-user/leishanzhe/repo/raycraft/MineStudio_gpu:$PYTHONPATH

python raycraft_gpu/mc_simulator.py
```

**预期输出：**
```
[INFO] 工作目录: /mnt/shared-storage-user/leishanzhe/repo/raycraft
[TEST] Environment initialized
[TEST] Obs shape: (360, 640, 3)
[TEST] Step 1: reward=0.001, done=False
...
```

### 方式 2：运行测试脚本

```bash
export PYTHONPATH=/mnt/shared-storage-user/leishanzhe/repo/raycraft:/mnt/shared-storage-user/leishanzhe/repo/raycraft/MineStudio_gpu:$PYTHONPATH

python tests/test_gpu_single_env.py
```

---

## 📋 修改清单

| 文件 | 修改内容 |
|------|----------|
| `raycraft_gpu/mc_simulator.py` | ✅ `MineStudio` → `MineStudio_gpu` |
| `raycraft_gpu/mc_simulator.py` | ✅ 添加相对/绝对导入兼容 |
| `raycraft_gpu/mc_simulator.py` | ✅ 添加工作目录切换（直接运行时） |
| `/` (项目根目录) | ✅ 创建 `MineStudio_gpu` symlink |

---

## 🔍 验证 Symlink

```bash
ls -la | grep MineStudio
```

**应该看到：**
```
drwxr-xr-x 10 root root 1.0K MineStudio          # CPU 版本
lrwxrwxrwx  1 root root   87 MineStudio_gpu ->   # GPU 版本（symlink）
    /mnt/shared-storage-user/leishanzhe/repo/deepeyes/verl/workers/agent/envs/mc/MineStudio
```

---

## ⚠️ 重要说明

**为什么不能共用一个 MineStudio？**

CPU 和 GPU 的 MineStudio 是**完全不同的实现**：
- CPU 版本：软件渲染，无 VirtualGL
- GPU 版本：硬件加速，依赖 VirtualGL、CUDA

它们的代码差异太大，无法通过分支切换简单解决。

**长期方案：**
- 短期：使用 symlink 隔离
- 中期：考虑 Git submodule
- 长期：等待 MineStudio 上游统一 CPU/GPU 接口

---

## ✅ 修复验证

运行以下命令验证修复是否成功：

```bash
cd /mnt/shared-storage-user/leishanzhe/repo/raycraft

# 1. 验证 symlink
ls -la MineStudio_gpu/minestudio/simulator/entry.py
# 应该存在

# 2. 验证 import
export PYTHONPATH=$PWD:$PWD/MineStudio_gpu:$PYTHONPATH
python3 -c "from MineStudio_gpu.minestudio.simulator.entry import MinecraftSim; print('✅ Import 成功')"

# 3. 运行测试
python raycraft_gpu/mc_simulator.py
```

---

**现在重新运行测试！所有问题应该已解决。** 🚀
