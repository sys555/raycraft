# GPU RayCraft HTTP Server 使用指南

## 概述

GPU RayCraft HTTP Server 是基于 GPU MineStudio 的高性能 Minecraft 环境 HTTP API 服务。

### 主要特性

- ✅ **GPU 加速**：使用 VirtualGL + CUDA 进行硬件加速渲染
- ✅ **资源管理**：自动管理 DISPLAY 端口、Env 端口、工作目录
- ✅ **视频录制**：120 FPS 高帧率视频自动录制
- ✅ **RESTful API**：完整的 REST API 接口
- ✅ **并发支持**：支持多个环境并发运行
- ✅ **自动清理**：环境关闭时自动释放资源

---

## 快速开始

### 1. 安装依赖

```bash
pip install ray fastapi uvicorn pillow numpy
```

### 2. 启动服务器

```bash
cd /mnt/shared-storage-user/leishanzhe/repo/raycraft

# 方法 1: 使用启动脚本（推荐）
bash scripts/start_gpu_server.sh

# 方法 2: 直接运行
export PYTHONPATH=/mnt/shared-storage-user/leishanzhe/repo/raycraft:/mnt/shared-storage-user/leishanzhe/repo/raycraft/MineStudio_gpu:$PYTHONPATH
python3 -m uvicorn raycraft_gpu.http_server:app --host 0.0.0.0 --port 8000
```

### 3. 验证服务

```bash
# 健康检查
curl http://localhost:8000/health

# 查看 API 文档
open http://localhost:8000/docs
```

---

## API 接口

### 1. 健康检查

**请求**：
```bash
GET /health
```

**响应**：
```json
{
  "status": "healthy",
  "ray_initialized": true,
  "num_environments": 0
}
```

---

### 2. 批量创建环境

**请求**：
```bash
POST /batch/envs
Content-Type: application/json

{
  "count": 2,
  "env_name": "minecraft",
  "env_kwargs": {
    "obs_width": 640,
    "obs_height": 360,
    "preferred_spawn_biome": "plains",
    "action_type": "env",
    "seed": 42,
    "reward_conf": {
      "event": "None",
      "gt_position": [0, 0, 0],
      "gt_rotation": [0, 0]
    }
  }
}
```

**响应**：
```json
{
  "env_ids": [
    "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "b2c3d4e5-f6a7-8901-bcde-f12345678901"
  ]
}
```

**说明**：
- `count`: 要创建的环境数量
- `env_kwargs`: 环境配置参数
  - `obs_width`, `obs_height`: 观察图像尺寸
  - `preferred_spawn_biome`: 出生生物群系
  - `action_type`: 动作类型 (`"env"` 或 `"agent"`)
  - `seed`: 随机种子
  - `reward_conf`: 奖励函数配置

---

### 3. Reset 环境

**请求**：
```bash
POST /envs/{env_id}/reset
```

**响应**：
```json
{
  "observation": {
    "rgb": {
      "type": "jpeg",
      "data": "base64_encoded_jpeg_data..."
    }
  },
  "info": {}
}
```

**说明**：
- 图像数据以 JPEG 格式压缩并 base64 编码
- 第一次 reset 可能需要 5-15 分钟（MC 启动时间）

---

### 4. Step 环境

**请求**：
```bash
POST /envs/{env_id}/step
Content-Type: application/json

{
  "action": "[{\"action\": \"forward\"}]"
}
```

**响应**：
```json
{
  "observation": {
    "rgb": {
      "type": "jpeg",
      "data": "base64_encoded_jpeg_data..."
    }
  },
  "reward": 0.0,
  "terminated": false,
  "truncated": false,
  "info": {}
}
```

**说明**：
- `action`: JSON 格式的动作字符串
- 支持的动作类型取决于 `action_type` 配置

---

### 5. 关闭环境

**请求**：
```bash
DELETE /envs/{env_id}
```

**响应**：
```
204 No Content
```

**说明**：
- 关闭环境会释放所有资源（端口、工作目录等）
- 录制的视频文件会被保留在工作目录

---

## Python 客户端示例

### 基础使用

```python
import requests
import base64
import io
from PIL import Image

BASE_URL = "http://localhost:8000"

# 1. 健康检查
response = requests.get(f"{BASE_URL}/health")
print(response.json())

# 2. 创建环境
create_response = requests.post(
    f"{BASE_URL}/batch/envs",
    json={
        "count": 1,
        "env_kwargs": {
            "obs_width": 640,
            "obs_height": 360,
            "action_type": "env",
            "seed": 42
        }
    }
)
env_id = create_response.json()["env_ids"][0]
print(f"Created environment: {env_id}")

# 3. Reset 环境
reset_response = requests.post(f"{BASE_URL}/envs/{env_id}/reset")
obs_data = reset_response.json()

# 解码图像
jpeg_data = base64.b64decode(obs_data["observation"]["rgb"]["data"])
image = Image.open(io.BytesIO(jpeg_data))
print(f"Image size: {image.size}")

# 4. Step 环境
step_response = requests.post(
    f"{BASE_URL}/envs/{env_id}/step",
    json={"action": '[{"action": "forward"}]'}
)
step_data = step_response.json()
print(f"Reward: {step_data['reward']}, Done: {step_data['terminated']}")

# 5. 关闭环境
requests.delete(f"{BASE_URL}/envs/{env_id}")
print("Environment closed")
```

### 批量环境处理

```python
import requests
import concurrent.futures

BASE_URL = "http://localhost:8000"

# 创建多个环境
response = requests.post(
    f"{BASE_URL}/batch/envs",
    json={"count": 5, "env_kwargs": {"seed": 42}}
)
env_ids = response.json()["env_ids"]

def process_env(env_id):
    # Reset
    requests.post(f"{BASE_URL}/envs/{env_id}/reset")

    # 执行多个 steps
    total_reward = 0
    for _ in range(10):
        response = requests.post(
            f"{BASE_URL}/envs/{env_id}/step",
            json={"action": '[{"action": "forward"}]'}
        )
        total_reward += response.json()["reward"]

    # Close
    requests.delete(f"{BASE_URL}/envs/{env_id}")

    return total_reward

# 并行处理
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
    rewards = list(executor.map(process_env, env_ids))

print(f"Total rewards: {rewards}")
```

---

## 配置说明

### 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `HOST` | `0.0.0.0` | 监听地址 |
| `PORT` | `8000` | 监听端口 |
| `LOG_LEVEL` | `info` | 日志级别 |
| `MC_INIT_TIMEOUT` | `900` | MC 初始化超时（秒） |

### 启动选项

```bash
bash scripts/start_gpu_server.sh --help

# 自定义端口
bash scripts/start_gpu_server.sh --port 9000

# 自定义日志级别
bash scripts/start_gpu_server.sh --log-level debug
```

---

## 资源管理

### 默认配置

- **DISPLAY 端口范围**: 9000-9099 (100 个端口)
- **Env 端口范围**: 10000-10099 (100 个端口)
- **工作目录**: `/mnt/shared-storage-user/leishanzhe/record/`
- **最大并发环境数**: 100

### 查看资源使用

```bash
# 查看 GPU 使用情况
nvidia-smi

# 查看端口占用
netstat -tulnp | grep :9000
netstat -tulnp | grep :10000

# 查看工作目录
du -sh /mnt/shared-storage-user/leishanzhe/record/
```

---

## 视频录制

### 自动录制

GPU MineStudio 会自动录制每个 episode 的视频：

- **帧率**: 120 FPS
- **格式**: H.264/MP4
- **位置**: `{工作目录}/mc-{uuid}/output/mc_{port}.mp4`

### 查看录制

```bash
# 使用便捷脚本
bash scripts/view_recordings.sh

# 手动查找
find /mnt/shared-storage-user/leishanzhe/record -name "mc_*.mp4"
```

### 下载视频

```bash
# 从服务器下载到本地
scp user@server:/mnt/shared-storage-user/leishanzhe/record/mc-*/output/*.mp4 ./downloads/
```

---

## 故障排除

### 问题 1: 环境创建超时

**错误**: `Failed to create environment: timeout`

**解决方案**:
```bash
# 增加超时时间
export MC_INIT_TIMEOUT=1800  # 30 分钟
bash scripts/start_gpu_server.sh
```

### 问题 2: 端口已被占用

**错误**: `Address already in use`

**解决方案**:
```bash
# 查看占用端口的进程
lsof -i:8000

# 杀死进程
kill -9 <PID>

# 或使用其他端口
bash scripts/start_gpu_server.sh --port 9000
```

### 问题 3: GPU 不可用

**错误**: `CUDA device not available`

**解决方案**:
```bash
# 检查 GPU
nvidia-smi

# 检查 CUDA
nvcc --version

# 检查 VirtualGL
vglrun glxinfo | grep "OpenGL version"
```

### 问题 4: Ray 连接问题

**错误**: `Failed to connect to Ray`

**解决方案**:
```bash
# 重启 Ray
ray stop
ray start --head

# 或在代码中重新初始化
python3 -c "import ray; ray.shutdown(); ray.init()"
```

---

## 性能优化

### 1. 并发限制

GPU 版本建议串行创建环境，避免资源竞争：

```python
# 不推荐：并发创建
for env_id in env_ids:
    threading.Thread(target=create_env, args=(env_id,)).start()

# 推荐：串行创建
for env_id in env_ids:
    create_env(env_id)
```

### 2. 显存优化

如果显存不足，减少并发环境数：

```python
# 每个环境约占用 1-2GB 显存
max_envs = gpu_memory_gb // 2
```

### 3. 网络优化

对于大图像，使用压缩：

- API 已自动压缩为 JPEG (quality=85)
- 可在客户端进一步压缩或调整分辨率

---

## 生产部署

### Docker 部署

```dockerfile
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

# 安装依赖
RUN apt-get update && apt-get install -y \
    python3-pip \
    nvidia-utils-535 \
    && rm -rf /var/lib/apt/lists/*

# 复制代码
COPY . /app
WORKDIR /app

# 安装 Python 包
RUN pip3 install -r requirements.txt

# 启动服务
CMD ["bash", "scripts/start_gpu_server.sh"]
```

### Kubernetes 部署

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: raycraft-gpu-server
spec:
  containers:
  - name: server
    image: raycraft-gpu:latest
    ports:
    - containerPort: 8000
    resources:
      limits:
        nvidia.com/gpu: 1
    env:
    - name: PORT
      value: "8000"
```

---

## 总结

GPU RayCraft HTTP Server 提供了完整的 GPU 加速 Minecraft 环境 API 服务，支持：

- ✅ RESTful API 接口
- ✅ GPU 硬件加速渲染
- ✅ 自动资源管理
- ✅ 高帧率视频录制
- ✅ 并发环境支持

开始使用：

```bash
bash scripts/start_gpu_server.sh
curl http://localhost:8000/health
```

查看更多文档：
- [GPU 迁移指南](./gpu-migration-plan.md)
- [视频录制机制](./gpu-recording-mechanism.md)
- [资源管理设计](./ray-actor-resource-design.md)
