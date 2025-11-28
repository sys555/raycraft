# Ray Actor 资源隔离设计

**目标:** 在 Ray Actor 层面实现多 MC 实例的资源隔离
**方案:** 方案 C - 不修改 launchClient.sh，在 Python 层管理所有资源
**日期:** 2025-11-20

---

## 🎯 设计目标

### 功能目标
1. ✅ 支持 10+ 个 MC 实例并发运行
2. ✅ 自动资源分配（端口、目录、GPU）
3. ✅ 资源隔离（互不干扰）
4. ✅ 自动清理（Actor 退出时释放资源）
5. ✅ 错误恢复（资源泄漏检测）

### 性能目标
- 单 GPU 支持 8-10 个实例
- 每实例 GPU 内存 <500MB
- 创建时间 <10s/实例
- 零资源泄漏

---

## 🏗️ 架构设计

### 整体架构

```
GlobalResourceManager (Ray Actor)
    ├── PortPool (DISPLAY ports: 9000-9099)
    ├── PortPool (Env ports: 10000-10099)
    ├── WorkingDirManager (临时目录管理)
    └── GPUMonitor (GPU 使用监控)

MCEnvActor (Ray Actor × N)
    ├── 从 GlobalResourceManager 申请资源
    ├── 启动 MC 实例（使用分配的资源）
    ├── 包装 MCSimulator
    └── 退出时释放资源
```

### 数据流

```
1. 用户调用 MCRayClient.create_batch(10)
2. 创建 10 个 MCEnvActor
3. 每个 Actor 向 GlobalResourceManager 申请资源
   - display_port: 9000, 9001, 9002...
   - env_port: 10000, 10001, 10002...
   - working_dir: /tmp/mc-{uuid}/
4. Actor 启动 MC 实例
5. Actor 退出时释放资源
```

---

## 📦 核心组件设计

### 1. PortPool - 端口池管理

#### 功能
- 分配唯一的端口
- 避免端口冲突
- 释放端口回池

#### 接口设计

```python
class PortPool:
    """
    线程安全的端口池

    用法：
        pool = PortPool(start=9000, end=9100)
        port = pool.allocate()  # 获取一个端口
        pool.release(port)       # 释放端口
    """

    def __init__(self, start: int, end: int):
        """
        初始化端口池

        Args:
            start: 起始端口（包含）
            end: 结束端口（不包含）
        """
        self.available = set(range(start, end))
        self.allocated = set()
        self.lock = threading.Lock()

    def allocate(self) -> int:
        """
        分配一个端口

        Returns:
            int: 分配的端口号

        Raises:
            RuntimeError: 如果没有可用端口
        """
        with self.lock:
            if not self.available:
                raise RuntimeError(f"No available ports in range")
            port = self.available.pop()
            self.allocated.add(port)
            return port

    def release(self, port: int):
        """
        释放一个端口

        Args:
            port: 要释放的端口号
        """
        with self.lock:
            if port in self.allocated:
                self.allocated.remove(port)
                self.available.add(port)

    def is_available(self, port: int) -> bool:
        """检查端口是否可用"""
        with self.lock:
            return port in self.available

    def get_stats(self) -> dict:
        """获取统计信息"""
        with self.lock:
            return {
                "total": len(self.available) + len(self.allocated),
                "available": len(self.available),
                "allocated": len(self.allocated),
            }
```

#### 使用示例

```python
# 创建端口池
display_pool = PortPool(start=9000, end=9100)
env_pool = PortPool(start=10000, end=10100)

# 分配端口
display_port = display_pool.allocate()  # 9000
env_port = env_pool.allocate()          # 10000

# 使用端口
# ...

# 释放端口
display_pool.release(display_port)
env_pool.release(env_port)
```

---

### 2. WorkingDirManager - 工作目录管理

#### 功能
- 创建独立的工作目录
- 自动清理临时目录
- 防止目录冲突

#### 接口设计

```python
class WorkingDirManager:
    """
    工作目录管理器

    用法：
        manager = WorkingDirManager(base_dir="/tmp")
        working_dir = manager.create(uuid="abc123")
        # 使用 working_dir
        manager.cleanup(uuid="abc123")
    """

    def __init__(self, base_dir: str = "/tmp"):
        """
        初始化管理器

        Args:
            base_dir: 基础目录
        """
        self.base_dir = Path(base_dir)
        self.directories = {}  # uuid -> path
        self.lock = threading.Lock()

    def create(self, uuid: str) -> Path:
        """
        创建工作目录

        Args:
            uuid: 实例的唯一标识

        Returns:
            Path: 创建的目录路径
        """
        with self.lock:
            if uuid in self.directories:
                return self.directories[uuid]

            working_dir = self.base_dir / f"mc-{uuid}"
            working_dir.mkdir(parents=True, exist_ok=True)

            self.directories[uuid] = working_dir
            return working_dir

    def cleanup(self, uuid: str):
        """
        清理工作目录

        Args:
            uuid: 实例的唯一标识
        """
        with self.lock:
            if uuid not in self.directories:
                return

            working_dir = self.directories[uuid]
            if working_dir.exists():
                shutil.rmtree(working_dir)

            del self.directories[uuid]

    def get_stats(self) -> dict:
        """获取统计信息"""
        with self.lock:
            total_size = sum(
                sum(f.stat().st_size for f in d.rglob('*') if f.is_file())
                for d in self.directories.values()
                if d.exists()
            )
            return {
                "count": len(self.directories),
                "total_size_mb": total_size / 1024 / 1024,
            }
```

---

### 3. GlobalResourceManager - 全局资源管理器

#### 功能
- 统一管理所有资源池
- 提供统一的资源申请接口
- 资源泄漏检测

#### 接口设计

```python
@ray.remote
class GlobalResourceManager:
    """
    全局资源管理器（Ray Actor）

    用法：
        manager = GlobalResourceManager.remote()
        resources = ray.get(manager.allocate_resources.remote(uuid="abc"))
        # 使用资源
        ray.get(manager.release_resources.remote(uuid="abc"))
    """

    def __init__(
        self,
        display_port_range=(9000, 9100),
        env_port_range=(10000, 10100),
        working_dir_base="/tmp",
    ):
        """
        初始化资源管理器

        Args:
            display_port_range: DISPLAY 端口范围
            env_port_range: Minecraft 环境端口范围
            working_dir_base: 工作目录基础路径
        """
        self.display_pool = PortPool(*display_port_range)
        self.env_pool = PortPool(*env_port_range)
        self.working_dir_manager = WorkingDirManager(working_dir_base)

        # 记录每个 UUID 分配的资源
        self.allocations = {}  # uuid -> {display_port, env_port, working_dir}

    def allocate_resources(self, uuid: str) -> dict:
        """
        为一个实例分配所有资源

        Args:
            uuid: 实例的唯一标识

        Returns:
            dict: {
                "display_port": int,
                "env_port": int,
                "working_dir": str,
            }

        Raises:
            RuntimeError: 如果资源不足
        """
        if uuid in self.allocations:
            raise RuntimeError(f"UUID {uuid} already has resources allocated")

        try:
            display_port = self.display_pool.allocate()
            env_port = self.env_pool.allocate()
            working_dir = self.working_dir_manager.create(uuid)

            self.allocations[uuid] = {
                "display_port": display_port,
                "env_port": env_port,
                "working_dir": str(working_dir),
            }

            return self.allocations[uuid]

        except Exception as e:
            # 回滚已分配的资源
            self._rollback_allocation(uuid)
            raise RuntimeError(f"Failed to allocate resources: {e}")

    def release_resources(self, uuid: str):
        """
        释放一个实例的所有资源

        Args:
            uuid: 实例的唯一标识
        """
        if uuid not in self.allocations:
            return

        resources = self.allocations[uuid]

        # 释放端口
        self.display_pool.release(resources["display_port"])
        self.env_pool.release(resources["env_port"])

        # 清理工作目录
        self.working_dir_manager.cleanup(uuid)

        # 移除记录
        del self.allocations[uuid]

    def get_stats(self) -> dict:
        """获取资源使用统计"""
        return {
            "display_ports": self.display_pool.get_stats(),
            "env_ports": self.env_pool.get_stats(),
            "working_dirs": self.working_dir_manager.get_stats(),
            "active_instances": len(self.allocations),
        }

    def _rollback_allocation(self, uuid: str):
        """回滚失败的资源分配"""
        if uuid in self.allocations:
            self.release_resources(uuid)
```

---

### 4. MCEnvActor - 环境 Actor（修改版）

#### 功能
- 申请资源
- 启动 MC 实例
- 释放资源

#### 接口设计

```python
@ray.remote(num_gpus=0.1)  # 每实例占用 0.1 GPU
class MCEnvActor:
    """
    Minecraft 环境 Actor（带资源管理）

    用法：
        actor = MCEnvActor.remote(uuid="abc", config_path="...")
        obs = ray.get(actor.reset.remote())
        result = ray.get(actor.step.remote(action))
        ray.get(actor.close.remote())
    """

    def __init__(
        self,
        uuid: str,
        config_path: str,
        resource_manager: GlobalResourceManager,
    ):
        """
        初始化 Actor

        Args:
            uuid: 实例唯一标识
            config_path: 配置文件路径
            resource_manager: 全局资源管理器
        """
        self.uuid = uuid
        self.config_path = config_path
        self.resource_manager = resource_manager
        self.simulator = None
        self.resources = None

    def _allocate_resources(self):
        """申请资源"""
        self.resources = ray.get(
            self.resource_manager.allocate_resources.remote(self.uuid)
        )

        print(f"[{self.uuid[:8]}] Allocated resources:")
        print(f"  DISPLAY: :{self.resources['display_port']}")
        print(f"  Env Port: {self.resources['env_port']}")
        print(f"  Working Dir: {self.resources['working_dir']}")

    def reset(self):
        """重置环境"""
        if self.simulator is None:
            # 首次 reset：申请资源并初始化
            self._allocate_resources()

            # 创建 simulator（传入资源）
            self.simulator = MCSimulator(
                config_path=self.config_path,
                display_port=self.resources['display_port'],
                env_port=self.resources['env_port'],
                working_dir=self.resources['working_dir'],
            )

        return self.simulator.reset()

    def step(self, action):
        """执行一步"""
        if self.simulator is None:
            raise RuntimeError("Must call reset() first")

        return self.simulator.step(action)

    def close(self):
        """关闭环境并释放资源"""
        if self.simulator:
            self.simulator.close()
            self.simulator = None

        if self.resources:
            ray.get(self.resource_manager.release_resources.remote(self.uuid))
            self.resources = None

    def __del__(self):
        """析构时确保资源释放"""
        self.close()
```

---

## 🔄 完整工作流程

### 创建流程

```python
# 1. 初始化全局资源管理器
resource_manager = GlobalResourceManager.remote(
    display_port_range=(9000, 9100),
    env_port_range=(10000, 10100),
)

# 2. 批量创建 Actor
actors = [
    MCEnvActor.remote(
        uuid=str(uuid.uuid4()),
        config_path="configs/kill/kill_zombie.yaml",
        resource_manager=resource_manager,
    )
    for _ in range(10)
]

# 3. 每个 Actor 自动申请资源
obs_futures = [actor.reset.remote() for actor in actors]
obs_list = ray.get(obs_futures)

# 4. 并行运行
for step in range(100):
    futures = [actor.step.remote(action) for actor in actors]
    results = ray.get(futures)
```

### 清理流程

```python
# 5. 关闭所有 Actor
close_futures = [actor.close.remote() for actor in actors]
ray.get(close_futures)

# 6. 检查资源是否完全释放
stats = ray.get(resource_manager.get_stats.remote())
assert stats["active_instances"] == 0
```

---

## 🧪 测试计划

### 单元测试

```python
def test_port_pool():
    """测试端口池"""
    pool = PortPool(9000, 9010)

    # 分配
    p1 = pool.allocate()
    assert p1 in range(9000, 9010)

    # 重复分配不同端口
    p2 = pool.allocate()
    assert p2 != p1

    # 释放
    pool.release(p1)
    p3 = pool.allocate()
    assert p3 == p1  # 复用释放的端口

def test_working_dir_manager():
    """测试工作目录管理"""
    manager = WorkingDirManager("/tmp/test")

    # 创建
    dir1 = manager.create("uuid1")
    assert dir1.exists()

    # 清理
    manager.cleanup("uuid1")
    assert not dir1.exists()
```

### 集成测试

```python
def test_resource_allocation():
    """测试资源分配"""
    ray.init()

    manager = GlobalResourceManager.remote()

    # 分配资源
    resources = ray.get(manager.allocate_resources.remote("uuid1"))
    assert "display_port" in resources
    assert "env_port" in resources
    assert "working_dir" in resources

    # 释放资源
    ray.get(manager.release_resources.remote("uuid1"))

    # 统计应该为 0
    stats = ray.get(manager.get_stats.remote())
    assert stats["active_instances"] == 0
```

### 压力测试

```python
def test_10_concurrent_instances():
    """测试 10 个并发实例"""
    ray.init()

    manager = GlobalResourceManager.remote()
    actors = [
        MCEnvActor.remote(f"uuid{i}", "config.yaml", manager)
        for i in range(10)
    ]

    # 并行 reset
    futures = [actor.reset.remote() for actor in actors]
    obs_list = ray.get(futures)

    assert len(obs_list) == 10

    # 清理
    for actor in actors:
        ray.get(actor.close.remote())
```

---

## 📈 性能优化

### 1. 端口池预分配

```python
# 启动时预先分配端口，避免运行时竞争
class PreAllocatedPortPool(PortPool):
    def __init__(self, start, end, pre_allocate=10):
        super().__init__(start, end)
        self.pre_allocated = [self.allocate() for _ in range(pre_allocate)]

    def fast_allocate(self):
        if self.pre_allocated:
            return self.pre_allocated.pop()
        return self.allocate()
```

### 2. 资源缓存

```python
# 保留最近释放的资源，快速复用
class CachedResourceManager(GlobalResourceManager):
    def __init__(self, *args, cache_size=5, **kwargs):
        super().__init__(*args, **kwargs)
        self.resource_cache = []  # 缓存最近释放的资源
```

---

## 🔐 安全性考虑

### 1. 资源泄漏检测

```python
def detect_leaks(self):
    """检测资源泄漏"""
    # 检查孤儿进程
    for uuid, resources in self.allocations.items():
        if not check_process_alive(resources["env_port"]):
            print(f"Warning: Leaked resources for {uuid}")
            self.release_resources(uuid)
```

### 2. 超时保护

```python
@timeout(30)  # 30 秒超时
def allocate_resources(self, uuid):
    # 防止死锁
    ...
```

---

## 📝 下一步

- [ ] 实现 `PortPool` 类
- [ ] 实现 `WorkingDirManager` 类
- [ ] 实现 `GlobalResourceManager` Ray Actor
- [ ] 修改 `MCEnvActor` 集成资源管理
- [ ] 修改 `MCSimulator` 接受资源参数
- [ ] 编写单元测试
- [ ] 编写集成测试
- [ ] 10 实例压力测试

---

**文档版本:** v1.0
**最后更新:** 2025-11-20
