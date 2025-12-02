# RayCraft GPU - HTTP Server

**GPU 加速的 Minecraft 环境 HTTP API 服务器**

基于 FastAPI 和 Ray 的分布式 GPU 加速 Minecraft 强化学习环境服务器，提供 RESTful API 接口。

---

## 🌟 特性

- 🚀 **GPU 硬件加速** - 使用 VirtualGL + NVIDIA GPU 进行渲染加速
- 🌐 **HTTP API** - 标准 RESTful 接口，易于集成
- ⚡ **Ray 分布式** - 基于 Ray 的分布式环境管理
- 🎮 **批量创建** - 支持批量并行创建多个环境
- 📦 **资源隔离** - 每个环境独立的 DISPLAY 端口、工作目录和 Minecraft 端口
- 🎬 **自动录制** - 支持环境交互视频自动录制
- 🔄 **Gym 兼容** - 标准 Gym 接口（reset/step）

---

## 🚀 快速开始

### 启动服务器

```bash
# 方式 1: 直接运行
python -m raycraft_gpu.http_server

# 方式 2: 使用 uvicorn
uvicorn raycraft_gpu.http_server:app --host 0.0.0.0 --port 8000

# 方式 3: 指定端口
uvicorn raycraft_gpu.http_server:app --host 0.0.0.0 --port 8000 --workers 1
```

服务器启动后，默认监听 `http://0.0.0.0:8000`

### 健康检查

```bash
curl http://localhost:8000/health
```

响应示例：
```json
{
  "status": "healthy",
  "ray_initialized": true,
  "num_environments": 0
}
```

---

## 📡 API 接口

### 1. 健康检查

**GET** `/health`

检查服务器状态和 Ray 初始化情况。

**响应：**
```json
{
  "status": "healthy",
  "ray_initialized": true,
  "num_environments": 5
}
```

---

### 2. 批量创建环境

**POST** `/batch/envs`

批量创建多个 Minecraft 环境实例。

**请求体：**
```json
{
  "count": 5,
  "env_name": "minecraft",
  "env_kwargs": {
    "obs_width": 640,
    "obs_height": 360,
    "preferred_spawn_biome": "plains",
    "timestep_limit": 1000,
    "seed": 42
  }
}
```

**响应：**
```json
{
  "env_ids": [
    "550e8400-e29b-41d4-a716-446655440000",
    "550e8400-e29b-41d4-a716-446655440001",
    ...
  ]
}
```

**参数说明：**
- `count` (int, >=1): 要创建的环境数量
- `env_name` (str): 环境名称，默认为 "minecraft"
- `env_kwargs` (dict): 环境配置参数
  - `obs_width` / `obs_height`: 观察图像尺寸
  - `preferred_spawn_biome`: 生成生物群系
  - `timestep_limit`: 最大时间步数
  - `seed`: 随机种子

---

### 3. 重置环境

**POST** `/envs/{env_id}/reset`

重置指定环境到初始状态。

**响应：**
```json
{
  "observation": {
    "rgb": {
      "type": "jpeg",
      "data": "base64_encoded_image_data..."
    },
    "inventory": [...],
    ...
  },
  "info": {
    "step_count": 0,
    ...
  }
}
```

**注意：**
- `rgb` 图像以 JPEG 格式编码为 base64 字符串返回
- 其他 numpy 数组自动转换为列表格式

---

### 4. 执行动作

**POST** `/envs/{env_id}/step`

在指定环境中执行一个动作。

**请求体：**
```json
{
  "action": "[{\"action\": \"forward\", \"yaw\": 0.0, \"pitch\": 0.0}]"
}
```

**响应：**
```json
{
  "observation": {
    "rgb": {
      "type": "jpeg",
      "data": "base64_encoded_image_data..."
    },
    ...
  },
  "reward": 0.001,
  "terminated": false,
  "truncated": false,
  "info": {
    "step_count": 1,
    ...
  }
}
```

**动作格式：**
- 支持 LLM 字符串格式：`<think>...</think><answer>[{"action": "forward"}]</answer>`
- 支持标准 JSON 数组格式：`[{"action": "forward", "yaw": 0.0, "pitch": 0.0}]`

**可用动作：**
- 基础动作：`attack`, `use`, `drop`, `jump`, `inventory`
- 移动：`forward`, `back`, `left`, `right`, `sprint`, `sneak`
- 快捷栏：`hotbar.1` ~ `hotbar.9`
- 视角：`yaw` (-180 ~ 180), `pitch` (-90 ~ 90)

---

### 5. 关闭环境

**DELETE** `/envs/{env_id}`

关闭并清理指定环境，释放资源。

**响应：** 204 No Content

---

## 🏗️ 架构设计

```
HTTP Client
  └─→ FastAPI Server (http_server.py)
       └─→ GlobalEnvPool (Ray Named Actor)
            └─→ MCEnvActor (Ray Actor, per env)
                 └─→ MCSimulator
                      └─→ MinecraftSim (GPU)
                           └─→ VirtualGL + NVIDIA GPU
```

**核心组件：**

1. **FastAPI Server** (`http_server.py`)
   - 提供 HTTP REST API
   - 处理请求序列化/反序列化
   - 管理 Ray 生命周期

2. **GlobalEnvPool** (`ray/global_pool.py`)
   - 全局环境池管理器（Ray Named Actor）
   - 跨进程共享，支持多客户端
   - 环境 UUID 注册表

3. **MCEnvActor** (`ray/actors.py`)
   - 每个环境的 Ray Actor 封装
   - 资源隔离（DISPLAY 端口、工作目录、Minecraft 端口）
   - GPU 资源限制（每个实例 0.1 GPU）

4. **ResourceManager** (`ray/resource_manager.py`)
   - 全局资源管理器
   - 分配/释放 DISPLAY 端口、Minecraft 端口、工作目录

5. **MCSimulator** (`mc_simulator.py`)
   - GPU 版本的 Minecraft 模拟器
   - 支持 LLM action string 和标准 action 格式
   - 与 CPU 版本 API 兼容

---

## ⚙️ 配置说明

### 环境变量

- `DISPLAY`: X11 显示端口（由 ResourceManager 自动分配）
- `MC_ENV_PORT`: Minecraft 环境端口（由 ResourceManager 自动分配）
- `MC_OUTPUT_DIR`: 输出目录（视频、日志等）

### Ray 初始化

服务器启动时自动初始化 Ray：
```python
ray.init(num_gpus=1, ignore_reinit_error=True)
```

### 资源管理配置

在 `ray/global_pool.py` 中配置：
- `display_port_range`: DISPLAY 端口范围（默认 9000-9100）
- `env_port_range`: Minecraft 端口范围（默认 10000-10100）
- `working_dir_base`: 工作目录基础路径

---

## 📦 依赖要求

### 系统要求

- **NVIDIA GPU** - 支持 CUDA
- **VirtualGL** - GPU 渲染加速
- **X11** - 显示服务器

### Python 依赖

```txt
fastapi
uvicorn
ray
pillow
numpy
```

---

## 🔧 使用示例

### Python 客户端示例

```python
import requests
import base64
from PIL import Image
import io

BASE_URL = "http://localhost:8000"

# 1. 创建环境
response = requests.post(
    f"{BASE_URL}/batch/envs",
    json={
        "count": 1,
        "env_kwargs": {
            "obs_width": 640,
            "obs_height": 360,
            "preferred_spawn_biome": "plains"
        }
    }
)
env_id = response.json()["env_ids"][0]

# 2. 重置环境
response = requests.post(f"{BASE_URL}/envs/{env_id}/reset")
obs_data = response.json()["observation"]

# 解码图像
if "rgb" in obs_data and obs_data["rgb"]["type"] == "jpeg":
    img_data = base64.b64decode(obs_data["rgb"]["data"])
    img = Image.open(io.BytesIO(img_data))
    img.save("observation.jpg")

# 3. 执行动作
response = requests.post(
    f"{BASE_URL}/envs/{env_id}/step",
    json={"action": '[{"action": "forward", "yaw": 0.0, "pitch": 0.0}]'}
)
result = response.json()
print(f"Reward: {result['reward']}, Done: {result['terminated']}")

# 4. 关闭环境
requests.delete(f"{BASE_URL}/envs/{env_id}")
```

### cURL 示例

```bash
# 创建环境
ENV_ID=$(curl -X POST http://localhost:8000/batch/envs \
  -H "Content-Type: application/json" \
  -d '{"count": 1}' | jq -r '.env_ids[0]')

# 重置环境
curl -X POST http://localhost:8000/envs/$ENV_ID/reset

# 执行动作
curl -X POST http://localhost:8000/envs/$ENV_ID/step \
  -H "Content-Type: application/json" \
  -d '{"action": "[{\"action\": \"forward\"}]"}'

# 关闭环境
curl -X DELETE http://localhost:8000/envs/$ENV_ID
```

---

## 🐛 故障排除

### 常见问题

1. **Ray 初始化失败**
   - 检查 GPU 是否可用：`nvidia-smi`
   - 检查 Ray 版本兼容性

2. **环境创建失败**
   - 检查 DISPLAY 端口是否被占用
   - 检查工作目录权限
   - 查看 Ray Actor 日志：`logs/actor_log_*.txt`

3. **GPU 资源不足**
   - 每个环境占用 0.1 GPU，最多可创建 10 个环境（单 GPU）
   - 调整 `num_gpus` 参数或使用多 GPU 节点

4. **图像编码问题**
   - 确保 PIL/Pillow 已正确安装
   - 检查观察数据格式

---

## 📝 注意事项

1. **资源隔离**：每个环境使用独立的 DISPLAY 端口和工作目录，避免冲突
2. **GPU 限制**：每个 MCEnvActor 占用 0.1 GPU，注意总资源限制
3. **生命周期**：环境池使用 `lifetime="detached"`，即使创建者退出也保持存活
4. **并发限制**：默认 `max_concurrency=100`，可根据需求调整
5. **大对象优化**：超过 1MB 的对象自动存储到 Ray Object Store

---

## 🔗 相关文档

- [主项目 README](../README.md) - RayCraft 整体介绍
- [GPU 设置文档](../docs/gpu-setup.md) - GPU 环境配置指南
- [API 参考文档](../docs/api_reference.md) - 完整 API 文档

---

## 📄 License

MIT License

