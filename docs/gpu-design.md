# Raycraft GPU 版本设计文档

**状态:** 草稿
**分支:** `gpu`
**作者:** 开发团队
**日期:** 2025-11-20

---

## 🎯 为什么需要 GPU 版本？

### 核心问题

CPU 版本使用软件渲染，存在性能瓶颈：
- **渲染速度慢** - 软件渲染 ~10 FPS，无法满足大规模训练
- **视觉质量差** - CPU 渲染无法提供高质量图像
- **生产环境需求** - 无头服务器需要 VirtualGL + GPU 硬件加速

### CPU vs GPU 版本核心差异

| 维度 | CPU 版本 | GPU 版本 |
|------|---------|---------|
| 渲染方式 | 软件渲染 (LLVMpipe/Mesa) | 硬件加速 (NVIDIA GPU + VirtualGL) |
| MineStudio | CPU 优化分支 | GPU 优化分支 |
| 依赖复杂度 | 简单 | VirtualGL, CUDA, X server |
| 部署方式 | 普通容器 | GPU 容器 |
| 性能 | ~10 FPS | ~60 FPS (目标) |

---

## 📍 当前开发阶段

### 现状（2025-11-20）

**已有基础：**
- ✅ GPU 版本的 `mc_simulator.py` 已实现
- ✅ 支持单个 MC 环境运行
- ✅ VirtualGL + GPU 渲染已调通

**缺失能力：**
- ❌ 不支持多环境并行
- ❌ 缺少 Ray 分布式架构
- ❌ 缺少批量创建接口

**第一阶段目标：**
```
移植 CPU 版本的 Ray 并行架构 → GPU 版本
```

**具体任务：**
1. 复制 `raycraft/ray/` → `raycraft_gpu/ray/`
2. 复制 `raycraft/utils/` → `raycraft_gpu/utils/`
3. 适配 GPU simulator 到 Ray actors
4. 实现 `MCRayClient.create_batch()` 批量创建

**暂不实施：**
- ⏸️ CPU 测试在 GPU 版本运行（第二阶段）
- ⏸️ 跨版本兼容性测试（第二阶段）
- ⏸️ 性能对比基准测试（第二阶段）

---

## 🏗️ 架构设计

### 目录结构

```
raycraft/              # CPU 版本（不变）
raycraft_gpu/          # GPU 版本（隔离）
  ├── ray/             # 从 raycraft/ray/ 复制
  ├── utils/           # 从 raycraft/utils/ 复制
  ├── mc_simulator.py  # GPU 特定修改
  └── __init__.py      # GPU 版本标识

MineStudio/            # CPU 版本 submodule
MineStudio_gpu/        # GPU 版本 submodule（或切换分支）
```

### 为什么用独立目录？

**短期隔离 - 降低复杂环境风险：**
- GPU 技术栈（VirtualGL, X11, CUDA）调试复杂
- 需要独立测试，避免破坏 CPU 版本
- MineStudio 内部需要大量修改

**长期计划：**
- GPU 版本稳定后，考虑 backend 抽象
- 合并到统一代码库，运行时选择
- 通过 `DIFFERENCES.md` 跟踪合并准备度

---

## 🔧 技术栈变化

### GPU 渲染栈

```
用户代码
  └─→ MCRayClient (GPU)
       └─→ MCEnvActor (Ray)
            └─→ MCSimulator (GPU)
                 └─→ MineStudio (GPU)
                      └─→ Minecraft + VirtualGL + Xvfb
```

**新增依赖：**
- `VirtualGL` - OpenGL 转发到 GPU
- `Xvfb` - 虚拟帧缓冲
- `nvidia-docker` - 容器内访问 GPU
- `CUDA` - 如果后续添加神经渲染

### 需要修改的组件

#### 1. `mc_simulator.py`
- GPU 设备初始化
- VirtualGL 环境配置
- 帧缓冲设置

#### 2. `MineStudio` (Submodule)
- OpenGL 渲染管线
- GPU 内存管理
- Display server 配置

#### 3. `ray/actors.py` (可能)
- Ray 资源要求：每环境 `num_gpus=0.1`
- GPU 感知调度

---

## 🔒 API 兼容性保证

**铁律：GPU 版本必须保持 100% API 兼容**

```python
# 这段代码在两个版本必须完全相同
from raycraft_gpu import MCRayClient  # 只有 import 不同

uuids = MCRayClient.create_batch(num_envs=10, config_path="...")
client = MCRayClient(uuid=uuids[0])
obs = client.reset()
result = client.step('[{"action": "forward"}]')
client.close()
```

**兼容性测试：**
```bash
# 相同测试套件在两个版本运行
pytest tests/ --backend=cpu
pytest tests/ --backend=gpu
```

---

## 🧪 测试策略

### 第一阶段：单环境验证
1. GPU 检测和初始化
2. VirtualGL 渲染正常工作
3. 单次 `reset()` 和 `step()` 循环

### 第二阶段：批量创建
1. 并行创建 10 个环境
2. GPU 内存不溢出
3. Ray 调度带 GPU 资源

### 第三阶段：长时稳定性
1. 1000+ episode 运行
2. 无内存泄漏
3. 崩溃时正确清理

### 第四阶段：跨版本验证
1. 相同配置产生相似奖励
2. 相同动作产生相似观察
3. 性能基准对比

---

## 📊 性能目标

| 指标 | CPU 基线 | GPU 目标 |
|------|---------|---------|
| FPS (单环境) | ~10 | ~60 |
| 批量创建 (10 envs) | ~2 分钟 | ~1 分钟 |
| GPU 内存/环境 | N/A | <500 MB |
| CPU 开销 | 100% | <20% |

---

## 🚧 已知挑战

### 1. VirtualGL 配置复杂性
- **问题：** Xvfb + VGL 配置容易出错
- **缓解：** 详细记录环境变量
- **后备：** 提供预配置 Docker 镜像

### 2. GPU 资源竞争
- **问题：** 多环境共享单 GPU
- **缓解：** Ray 的分数 GPU 分配
- **后备：** 限制单 GPU 并发环境数

### 3. MineStudio GPU 支持
- **问题：** Submodule 可能需要 GPU 特定补丁
- **缓解：** 在 MineStudio 维护独立 GPU 分支
- **后备：** 如果上游不接受，fork 仓库

---

## 🗺️ 未来迁移路径

### GPU 版本稳定后

**方案 A：Backend 抽象**
```python
from raycraft import MCRayClient

client = MCRayClient(backend='gpu')  # 如果可用自动检测
```

**方案 B：独立包**
```bash
pip install raycraft-cpu  # 最小依赖
pip install raycraft-gpu  # 完整 GPU 栈
```

**方案 C：条件导入**
```python
try:
    from raycraft_gpu import MCRayClient
except ImportError:
    from raycraft import MCRayClient  # 回退到 CPU
```

### 合并标准

将 `raycraft_gpu/` → `raycraft/backends/gpu/` 当满足：
- [ ] 所有 API 兼容性测试通过
- [ ] 达到性能目标
- [ ] 连续 100 小时稳定运行
- [ ] 文档完整
- [ ] `DIFFERENCES.md` 显示 <10% 代码差异

---

## 📝 开发工作流

### 日常开发
1. 在 `raycraft_gpu/` 开发
2. 每次修改后更新 `DIFFERENCES.md`
3. 每周运行跨版本测试

### Bug 修复
1. CPU 版本发现的 bug → 检查是否适用于 GPU
2. GPU 版本发现的 bug → 如果相关，回移到 CPU

### 功能添加
1. 如果可能，先添加到 CPU 版本
2. 移植到 GPU 版本
3. 保持接口一致

---

## 📚 文档要求

### 必须维护
- [ ] `docs/gpu-design.md` (本文件)
- [ ] `DIFFERENCES.md` (CPU vs GPU 差异跟踪)
- [ ] `docs/gpu-setup.md` (环境搭建指南)
- [ ] `docs/gpu-troubleshooting.md` (常见问题)

### 变更时更新
- [ ] README.md (提及 GPU 版本)
- [ ] API 参考文档 (如有后端差异需注明)

---

## 🎓 Linus 的智慧

> "糟糕的程序员担心代码。优秀的程序员担心数据结构和它们的关系。"

**我们的数据结构：**
- **EnvPool** (不变) - UUID → Actor 映射
- **MCEnvActor** (微调) - 添加 GPU 资源规格
- **MCSimulator** (GPU 特定) - 渲染后端替换
- **Config** (不变) - 相同的 YAML 格式

**我们的关系：**
- Client ↔ Actor: 相同的 Ray RPC
- Actor ↔ Simulator: 相同的方法签名
- Simulator ↔ MineStudio: GPU 渲染初始化

**消除复杂性：**
- 客户端代码无特殊情况
- GPU 只是不同的 Actor 配置
- 用户看不到差异（除了性能）

---

## ✅ 成功标准

GPU 版本生产就绪需满足：

1. **功能对等**
   - [ ] 所有 CPU 测试在 GPU 版本通过
   - [ ] 用户代码无需 API 修改

2. **性能**
   - [ ] FPS 比 CPU 提升 5 倍
   - [ ] 单 GPU 支持 50+ 并行环境

3. **稳定性**
   - [ ] 7 天连续运行无崩溃
   - [ ] GPU OOM 有正确错误处理

4. **可维护性**
   - [ ] 清晰的文档
   - [ ] 与 CPU 版本代码差异 <20%
   - [ ] 自动化跨版本测试

---

## 🔗 相关文档

- [DIFFERENCES.md](../DIFFERENCES.md) - CPU vs GPU 详细代码差异
- [GPU 环境搭建](gpu-setup.md) - 安装和配置指南
- [整体架构](architecture.md) - 系统设计
- [Ray 设计](ray-design.md) - 分布式计算层
