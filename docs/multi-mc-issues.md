# 多 MC 环境并发问题分析

**文件:** `MineStudio_gpu/minestudio/simulator/minerl/env/launchClient.sh`
**日期:** 2025-11-20
**严重程度:** 🔴 致命 - 必须修复才能支持多实例

---

## 🎯 核心问题总结

当前的 `launchClient.sh` 脚本**无法支持多实例并发运行**，存在 7 个严重问题。

**根本原因：** 脚本假设单实例运行，缺少资源隔离机制。

---

## 🔴 问题 1：全局 X11 Socket 清理（最致命）

### 代码位置
```bash
# Line 33
rm -rf /tmp/.X*
```

### 问题描述
- **破坏性操作：** 删除所有 X11 Unix socket
- **影响范围：** 杀死所有正在运行的 Xvfb 和 X11 session
- **并发场景：**
  - 实例 A 启动 → 创建 `/tmp/.X11-unix/X0`
  - 实例 B 启动 → 执行 `rm -rf /tmp/.X*` → **删除实例 A 的 socket**
  - 实例 A 崩溃或渲染失败

### 影响
- ❌ 已运行的 MC 实例崩溃
- ❌ 只有最后启动的实例能正常工作
- ❌ 渲染输出黑屏或冻结

### Linus 评价
> "这是什么垃圾代码？删除全局共享资源？写这代码的人懂什么叫多进程吗？"

### 修复方案
```bash
# ❌ 错误
rm -rf /tmp/.X*

# ✅ 方案 1：只删除自己的 socket
rm -f /tmp/.X11-unix/X${port}

# ✅ 方案 2：完全不删除，让 Xvfb 处理
# （推荐，Xvfb 会自动清理）
```

### 优先级
🔴 **P0 - 必须立即修复**

---

## 🔴 问题 2：DISPLAY 端口冲突

### 代码位置
```bash
# Line 38-39
export DISPLAY=":$port"
Xvfb "${DISPLAY}" -ac -screen "0" "1920x1200x24" ... &
```

### 问题描述
- 每个 Xvfb 需要**唯一的 DISPLAY 端口**（如 `:0`, `:1`, `:2`）
- 如果两个实例使用相同的 `$port`，第二个 Xvfb 启动失败

### 并发场景
```
实例 A: export DISPLAY=":0" → Xvfb :0 启动成功
实例 B: export DISPLAY=":0" → Xvfb :0 失败（端口已占用）
```

### 影响
- ❌ 第二个实例启动失败
- ❌ 错误信息：`Fatal server error: Server is already active for display 0`

### 修复方案

#### 方案 A：调用者保证端口唯一
```python
# Ray Actor 分配唯一端口
display_port = 9000 + actor_id  # 9000, 9001, 9002...
subprocess.run([
    "launchClient.sh",
    "-port", str(display_port)
])
```

#### 方案 B：脚本内自动查找可用端口
```bash
# 查找第一个可用的 DISPLAY 端口
for port in {0..99}; do
    if ! [ -S "/tmp/.X11-unix/X${port}" ]; then
        export DISPLAY=":${port}"
        break
    fi
done
```

#### 方案 C：使用 UUID 作为端口偏移（推荐）
```python
# 基于 UUID 生成唯一端口
display_port = 9000 + (hash(uuid) % 1000)
```

### 优先级
🔴 **P0 - 必须立即修复**

---

## 🟠 问题 3：工作目录冲突

### 代码位置
```bash
# Line 74-75
export INST_DIR=$working_dir/versions/1.16.5-Forge
export INST_MC_DIR=$working_dir
```

### 问题描述
- 如果多个实例共享同一个 `$working_dir`，会写入相同的文件
- Minecraft 会在工作目录创建：
  - `saves/` - 存档文件
  - `logs/latest.log` - 日志文件
  - `config/` - 配置文件
  - `world_data/` - 世界数据

### 并发场景
```
实例 A 写入: working_dir/logs/latest.log
实例 B 覆盖: working_dir/logs/latest.log  # ← 冲突！
```

### 影响
- ❌ 存档文件损坏
- ❌ 日志混乱，无法调试
- ❌ 配置文件竞争导致行为异常

### 修复方案

#### 方案 A：每个实例独立目录
```bash
working_dir="/tmp/mc-instance-${uuid}"
mkdir -p "$working_dir"
```

#### 方案 B：基于端口的目录
```bash
working_dir="/tmp/mc-display-${port}"
```

#### 方案 C：Ray Actor 创建临时目录（推荐）
```python
import tempfile
working_dir = tempfile.mkdtemp(prefix=f"mc-{uuid}-")
# 退出时清理
shutil.rmtree(working_dir)
```

### 优先级
🟠 **P1 - 高优先级**

---

## 🟡 问题 4：Minecraft 环境端口冲突

### 代码位置
```bash
# Line 92, 94
--envPort=$port
```

### 问题描述
- `--envPort` 是 Minecraft MalmoEnv 的服务器端口
- 多个实例使用相同端口会导致 "Address already in use"

### 并发场景
```
实例 A: 监听 localhost:9000 成功
实例 B: 监听 localhost:9000 失败（端口占用）
```

### 影响
- ❌ 第二个实例启动失败
- ❌ 客户端连接错误

### 修复方案

#### 方案 A：分配端口范围
```python
# 为每个实例分配唯一的 envPort
env_port = 10000 + actor_id  # 10000, 10001, 10002...
```

#### 方案 B：端口池管理
```python
class PortPool:
    def __init__(self, start=10000, end=11000):
        self.available = set(range(start, end))
        self.lock = threading.Lock()

    def allocate(self):
        with self.lock:
            port = self.available.pop()
            return port

    def release(self, port):
        with self.lock:
            self.available.add(port)
```

### 优先级
🟡 **P1 - 高优先级**

---

## 🟡 问题 5：GPU 资源竞争

### 代码位置
```bash
# Line 47, 94
export VGL_DISPLAY="egl"
vglrun -d $device /usr/lib/jvm/java-11-openjdk-amd64/bin/java ...
```

### 问题描述
- 所有实例共享同一个 GPU 设备（`egl`）
- 没有显式的 GPU 内存限制
- 没有并发控制

### 并发场景
```
10 个实例 × 500MB GPU 内存 = 5GB
如果 GPU 只有 4GB → OOM
```

### 影响
- ⚠️ GPU 内存溢出（OOM）
- ⚠️ 渲染性能下降
- ⚠️ CUDA 错误

### 修复方案

#### 方案 A：限制并发实例数量
```python
# 最多允许 8 个实例共享 GPU
MAX_INSTANCES_PER_GPU = 8
```

#### 方案 B：Ray GPU 资源分配（推荐）
```python
@ray.remote(num_gpus=0.125)  # 每个实例 12.5% GPU
class MCEnvActor:
    pass
```

#### 方案 C：监控 GPU 内存
```python
import pynvml
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)
mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
if mem_info.used > threshold:
    raise RuntimeError("GPU OOM")
```

### 优先级
🟡 **P2 - 中优先级**

---

## 🟢 问题 6：硬编码路径

### 代码位置
```bash
# Line 9
MyCustomMap=/mnt/shared-storage-user/luozhihao/simluater_test/engine/templete/new

# Line 56
export MINESTUDIO_DIR=/mnt/shared-storage-user/leishanzhe/repo/deepeyes/verl/workers/agent/envs/mc/MineStudio
```

### 问题描述
- 用户名硬编码（`luozhihao`, `leishanzhe`）
- 绝对路径硬编码
- 不可移植

### 影响
- ⚠️ 其他用户无法运行
- ⚠️ 部署到其他机器失败
- ⚠️ Docker 容器无法使用

### 修复方案

#### 方案 A：使用环境变量
```bash
export MINESTUDIO_DIR=${MINESTUDIO_DIR:-$(pwd)/MineStudio_gpu}
export MyCustomMap=${CUSTOM_MAP:-/tmp/mc-map}
```

#### 方案 B：相对路径
```bash
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export MINESTUDIO_DIR="${SCRIPT_DIR}/../../../.."
```

#### 方案 C：从参数传入
```bash
./launchClient.sh -minestudio_dir /path/to/MineStudio
```

### 优先级
🟢 **P3 - 低优先级**

---

## 🟠 问题 7：内存分配不合理

### 代码位置
```bash
# Line 6
maxMem="12G"
```

### 问题描述
- 每个实例默认 12GB 内存
- 10 个实例 = 120GB 内存
- 大多数机器没有这么多内存

### 并发场景
```
服务器总内存: 64GB
10 实例 × 12GB = 120GB → OOM → 系统崩溃
```

### 影响
- ❌ 内存不足，系统卡死
- ❌ OOM Killer 杀死进程

### 修复方案

#### 方案 A：降低默认值
```bash
maxMem="2G"  # 10 实例 = 20GB
```

#### 方案 B：根据实例数量动态分配
```bash
total_mem=$(free -g | awk '/^Mem:/{print $2}')
num_instances=10
maxMem="$((total_mem / num_instances - 2))G"
```

#### 方案 C：从参数传入
```bash
./launchClient.sh -maxMem 2G
```

### 优先级
🟠 **P1 - 高优先级**

---

## 📊 问题汇总表

| 问题 | 严重程度 | 影响范围 | 修复复杂度 | 优先级 |
|------|---------|---------|-----------|--------|
| **全局 X11 Socket 清理** | 🔴 致命 | 杀死所有实例 | 低（删除 1 行） | P0 |
| **DISPLAY 端口冲突** | 🔴 致命 | 启动失败 | 中（端口管理） | P0 |
| **工作目录冲突** | 🟠 严重 | 数据损坏 | 低（独立目录） | P1 |
| **Env 端口冲突** | 🟡 中等 | 启动失败 | 中（端口池） | P1 |
| **GPU 资源竞争** | 🟡 中等 | 性能下降 | 高（监控+限制） | P2 |
| **硬编码路径** | 🟢 轻微 | 不可移植 | 低（环境变量） | P3 |
| **内存分配** | 🟠 严重 | OOM | 低（修改默认值） | P1 |

---

## ✅ 修复策略：Ray Actor 层面隔离（方案 C）

### 核心思路
**不修改 `launchClient.sh`，在 Ray Actor 层面管理所有资源。**

### 优势
- ✅ 不依赖脚本修改
- ✅ Ray 天然支持资源管理
- ✅ 更容易测试和调试
- ✅ 更好的错误恢复

### 需要实现
1. **端口池管理** - 为每个 Actor 分配唯一端口
2. **工作目录隔离** - 创建独立临时目录
3. **资源监控** - GPU 内存、端口占用
4. **清理机制** - Actor 退出时释放资源

---

## 🎯 下一步行动

### Phase 1: 设计（文档阶段）
- [x] 问题分析文档（本文件）
- [ ] Ray Actor 资源管理设计
- [ ] 端口池设计
- [ ] 清理机制设计

### Phase 2: 实现（代码阶段）
- [ ] 实现 `PortPool` 类
- [ ] 实现 `ResourceManager` 类
- [ ] 修改 `MCEnvActor` 添加资源管理
- [ ] 修改 `mc_simulator.py` 集成资源管理

### Phase 3: 测试（验证阶段）
- [ ] 单实例测试
- [ ] 3 实例并发测试
- [ ] 10 实例压力测试
- [ ] 资源泄漏测试

---

## 📝 相关文件

- **问题脚本:** `MineStudio_gpu/minestudio/simulator/minerl/env/launchClient.sh`
- **待修改:** `raycraft_gpu/ray/actors.py`
- **待创建:** `raycraft_gpu/ray/resource_manager.py`

---

## 🔗 参考资料

- [Ray Resource Management](https://docs.ray.io/en/latest/ray-core/scheduling/resources.html)
- [VirtualGL Multi-Instance](https://virtualgl.org/Documentation/HeadlessNV)
- [Xvfb Multiple Displays](https://www.x.org/releases/X11R7.6/doc/man/man1/Xvfb.1.xhtml)

---

**文档版本:** v1.0
**最后更新:** 2025-11-20
**负责人:** Development Team
