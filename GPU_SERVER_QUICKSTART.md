# GPU RayCraft HTTP Server - 快速开始

## 一键启动

```bash
cd /mnt/shared-storage-user/leishanzhe/repo/raycraft
bash scripts/start_gpu_server.sh
```

服务启动后访问：http://localhost:8000/docs

---

## 测试 API

### 1. 健康检查

```bash
curl http://localhost:8000/health
```

### 2. 创建环境

```bash
curl -X POST http://localhost:8000/batch/envs \
  -H "Content-Type: application/json" \
  -d '{
    "count": 1,
    "env_kwargs": {
      "obs_width": 640,
      "obs_height": 360,
      "seed": 42
    }
  }'
```

返回环境 ID，例如：`{"env_ids":["a1b2c3d4-..."]}`

### 3. Reset 环境

```bash
ENV_ID="<从上一步获取的环境ID>"
curl -X POST http://localhost:8000/envs/$ENV_ID/reset
```

**注意**: 第一次 reset 可能需要 5-15 分钟等待 MC 启动

### 4. Step 环境

```bash
curl -X POST http://localhost:8000/envs/$ENV_ID/step \
  -H "Content-Type: application/json" \
  -d '{"action": "[{\"action\": \"forward\"}]"}'
```

### 5. 关闭环境

```bash
curl -X DELETE http://localhost:8000/envs/$ENV_ID
```

---

## Python 客户端

```python
import requests

BASE_URL = "http://localhost:8000"

# 创建环境
response = requests.post(
    f"{BASE_URL}/batch/envs",
    json={"count": 1, "env_kwargs": {"seed": 42}}
)
env_id = response.json()["env_ids"][0]

# Reset
requests.post(f"{BASE_URL}/envs/{env_id}/reset")

# Step
for _ in range(5):
    response = requests.post(
        f"{BASE_URL}/envs/{env_id}/step",
        json={"action": '[{"action": "forward"}]'}
    )
    print(f"Reward: {response.json()['reward']}")

# Close
requests.delete(f"{BASE_URL}/envs/{env_id}")
```

---

## 查看录制的视频

```bash
# 查看所有录制
bash scripts/view_recordings.sh

# 或手动查找
find /mnt/shared-storage-user/leishanzhe/record -name "mc_*.mp4"
```

---

## 架构组件

创建的文件：

```
raycraft_gpu/
├── ray/
│   ├── pool.py          # GPU 环境池（支持资源管理）
│   ├── global_pool.py   # 全局环境池（Named Actor）
│   └── resource_manager.py  # 资源管理器（已存在）
├── http_server.py       # FastAPI HTTP 服务
scripts/
└── start_gpu_server.sh  # 启动脚本
docs/
└── gpu-http-server.md   # 详细文档
```

---

## 详细文档

- [完整 API 文档](docs/gpu-http-server.md)
- [GPU 录制机制](docs/gpu-recording-mechanism.md)
- [资源管理设计](docs/ray-actor-resource-design.md)

---

## 故障排除

### 端口已占用

```bash
# 使用其他端口
bash scripts/start_gpu_server.sh --port 9000
```

### MC 启动超时

```bash
# 增加超时时间（30 分钟）
export MC_INIT_TIMEOUT=1800
bash scripts/start_gpu_server.sh
```

### GPU 不可用

```bash
# 检查 GPU
nvidia-smi

# 检查 CUDA
nvcc --version
```

---

## 关键特性

✅ **GPU 加速**: VirtualGL + CUDA 硬件加速渲染
✅ **资源管理**: 自动管理端口和工作目录
✅ **视频录制**: 120 FPS 高质量录制
✅ **RESTful API**: 完整的 HTTP API
✅ **并发支持**: 最多 100 个并发环境

开始使用：

```bash
bash scripts/start_gpu_server.sh
```
