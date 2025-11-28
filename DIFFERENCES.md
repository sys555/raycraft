# CPU vs GPU 版本差异追踪

**目的：** 记录 `raycraft/` (CPU) 和 `raycraft_gpu/` (GPU) 之间的所有代码差异

**更新规则：**
- ✅ 每次修改必须更新此文档
- ✅ 记录差异原因和未来是否可合并
- ✅ 标记哪些是临时差异，哪些是永久差异

**最后更新：** 2025-11-26

---

## 🔴 **重要变更：MineStudio_gpu 从 Symlink 改为完整拷贝**

**日期：** 2025-11-26

**变更原因：** raycraft 需要独立修改 GPU MineStudio，不影响 deepeyes 项目

**变更内容：**
- ❌ **删除：** `MineStudio_gpu` symlink
- ✅ **新增：** `MineStudio_gpu/` 完整拷贝（54MB）
- ✅ **更新：** `.gitignore` 忽略 `MineStudio_gpu/`

**优势：**
- ✅ raycraft 可以独立修改 MineStudio
- ✅ 不影响 deepeyes 项目
- ✅ 更容易维护和调试

---

## 📊 差异统计

| 类别 | 差异文件数 | 差异行数 | 百分比 |
|------|-----------|---------|--------|
| 核心逻辑 | 0 | 0 | 0% |
| 渲染相关 | 0 | 0 | 0% |
| 配置文件 | 0 | 0 | 0% |
| **总计** | **0** | **0** | **0%** |

> **目标：** 保持差异 <20%，否则难以合并

---

## 🔴 核心差异 (Critical)

这些差异是两个版本本质不同的地方，可能永久保留。

### 1. `mc_simulator.py` - 渲染后端初始化

**CPU 版本 (`raycraft/mc_simulator.py`):**
```python
# 待填充 - 目前两个版本还未分离
```

**GPU 版本 (`raycraft_gpu/mc_simulator.py`):**
```python
# 待填充 - 开发时记录
```

**差异原因：**
- GPU 需要初始化 VirtualGL 环境
- 需要设置 `DISPLAY`, `VGL_DISPLAY` 等环境变量
- 需要检测 GPU 可用性

**是否可合并：** ✅ 可以 - 通过 backend 参数选择

**合并方案：**
```python
# 未来统一代码
class MCSimulator:
    def __init__(self, backend='auto'):
        if backend == 'gpu' or (backend == 'auto' and gpu_available()):
            self._init_gpu()
        else:
            self._init_cpu()
```

---

### 2. `MineStudio` Submodule - GPU 分支

**CPU 版本:**
- Submodule: `MineStudio/` → CPU 优化 commit

**GPU 版本:**
- Submodule: `MineStudio_gpu/` → GPU 优化 commit (或同一 submodule 的不同分支)

**差异原因：**
- MineStudio 内部大量文件需要 GPU 适配
- 渲染管线完全不同

**是否可合并：** ❓ 待定 - 取决于 MineStudio 上游是否支持统一接口

---

## 🟡 次要差异 (Minor)

这些差异是实现细节，容易合并。

### 1. `__init__.py` - 版本标识

**CPU 版本 (`raycraft/__init__.py`):**
```python
__version__ = "1.0.0"
__backend__ = "cpu"
```

**GPU 版本 (`raycraft_gpu/__init__.py`):**
```python
__version__ = "1.0.0-gpu"
__backend__ = "gpu"
```

**差异原因：** 标识不同版本

**是否可合并：** ✅ 可以 - 运行时检测

---

### 2. `ray/actors.py` - GPU 资源分配

**CPU 版本:**
```python
@ray.remote
class MCEnvActor:
    pass
```

**GPU 版本 (预期):**
```python
@ray.remote(num_gpus=0.1)  # 每个环境占用 0.1 GPU
class MCEnvActor:
    pass
```

**差异原因：** GPU 版本需要声明 GPU 资源需求

**是否可合并：** ✅ 可以 - 通过配置参数

**合并方案：**
```python
def create_actor(backend='cpu'):
    if backend == 'gpu':
        return ray.remote(num_gpus=0.1)(MCEnvActor)
    return ray.remote(MCEnvActor)
```

---

## 🟢 已同步部分 (Synced)

这些部分在两个版本完全相同，无需差异处理。

### 1. `ray/client.py` - 客户端接口

**状态：** ✅ 完全相同

**原因：** 客户端 API 必须保持一致，这是铁律

**测试：**
```python
# 这段代码在两个版本必须完全相同
client_cpu = raycraft.MCRayClient(uuid="...")
client_gpu = raycraft_gpu.MCRayClient(uuid="...")

assert type(client_cpu.reset()) == type(client_gpu.reset())
assert client_cpu.step.__signature__ == client_gpu.step.__signature__
```

---

### 2. `ray/pool.py` - 环境池管理

**状态：** ✅ 完全相同

**原因：** UUID 管理逻辑与渲染后端无关

---

### 3. `utils/` - 工具函数

**状态：** ✅ 完全相同

**原因：**
- `action_mapping.py` - 动作映射与渲染无关
- `action_converter.py` - 动作转换与渲染无关
- `sim_callbacks_loader.py` - 回调加载与渲染无关

---

## 📋 差异清单 (Checklist)

### 当前已知差异
- [ ] `mc_simulator.py` - 渲染初始化 (待开发)
- [ ] `MineStudio` submodule - GPU 分支 (待配置)
- [ ] `__init__.py` - 版本标识 (待创建)
- [ ] `ray/actors.py` - GPU 资源分配 (待确认是否需要)

### 预期不会有差异
- [x] `ray/client.py` - 客户端接口
- [x] `ray/pool.py` - 环境池
- [x] `utils/action_*.py` - 动作工具

---

## 🔄 同步流程

### 当 CPU 版本修改时

1. **Bug 修复：**
   ```bash
   # 在 master 分支修复
   git checkout master
   # 修复 bug...
   git commit -m "fix: xxx"

   # 合并到 gpu 分支
   git checkout gpu
   git cherry-pick <commit-hash>
   # 手动解决冲突（如果有）
   ```

2. **功能添加：**
   - 如果功能与渲染无关 → 直接合并
   - 如果功能涉及渲染 → 在两个版本分别实现，更新 `DIFFERENCES.md`

### 当 GPU 版本修改时

1. **GPU 特定功能：** 只在 GPU 版本开发，记录到 `DIFFERENCES.md`
2. **通用 Bug 修复：** Cherry-pick 回 master 分支

---

## 🎯 合并准备度

### 合并到统一 Backend 的条件

当以下条件满足时，可以考虑合并：

- [ ] **差异可控：** 代码差异 <20%
- [ ] **接口统一：** 所有 public API 完全相同
- [ ] **测试覆盖：** 跨版本测试通过率 100%
- [ ] **性能验证：** GPU 版本性能优势明显 (>3x)
- [ ] **文档完整：** GPU 环境搭建文档完善
- [ ] **稳定性：** GPU 版本连续运行 100 小时无故障

### 合并方案草图

```python
# raycraft/__init__.py (统一后)
def MCRayClient(backend='auto', **kwargs):
    if backend == 'auto':
        backend = 'gpu' if gpu_available() else 'cpu'

    if backend == 'gpu':
        from .backends.gpu import MCRayClientGPU
        return MCRayClientGPU(**kwargs)
    else:
        from .backends.cpu import MCRayClientCPU
        return MCRayClientCPU(**kwargs)
```

---

## 📝 维护日志

### 2025-11-20
- ✅ 创建 `DIFFERENCES.md`
- ✅ 定义差异追踪规则
- ⏳ GPU 版本开发尚未开始

### [待填充 - 开发时更新]

---

## 🚨 警告

**如果差异超过 30%，立即停止并重新评估架构！**

> "如果你发现自己在复制粘贴代码，你已经做错了。" - Linus Torvalds

超过 30% 差异意味着：
- 可能是两个完全不同的项目，应该独立维护
- 或者抽象层设计有问题，需要重构
- 或者 MineStudio 需要更好的 backend 支持

**行动方案：**
1. 停止开发
2. 重新审视 `docs/gpu-design.md`
3. 考虑重构 MineStudio 或分离为独立项目
