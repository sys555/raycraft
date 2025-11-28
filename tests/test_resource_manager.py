"""
测试资源管理系统

测试内容：
1. PortPool - 端口分配与释放
2. WorkingDirManager - 工作目录管理
3. GlobalResourceManager - 全局资源管理
4. MCEnvActor - 集成资源管理的环境
"""

import sys
import time
import uuid
from pathlib import Path

import ray

# 确保项目根目录在 sys.path 中
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from raycraft_gpu.ray.resource_manager import (
    PortPool,
    WorkingDirManager,
    GlobalResourceManager,
)
from raycraft_gpu.ray.actors import MCEnvActor


def test_port_pool():
    """测试端口池基本功能"""
    print("\n" + "=" * 60)
    print("测试 1: PortPool 基本功能")
    print("=" * 60)

    # 创建小范围端口池
    pool = PortPool(start=9000, end=9010, name="TestPool")

    # 分配 5 个端口
    ports = []
    for i in range(5):
        port = pool.allocate()
        ports.append(port)
        print(f"  ✓ 分配端口: {port}")

    # 获取统计
    stats = pool.get_stats()
    print(f"\n  统计: {stats}")
    assert stats["allocated"] == 5, "应该分配了 5 个端口"
    assert stats["available"] == 5, "应该还有 5 个端口可用"

    # 释放 3 个端口
    for i in range(3):
        pool.release(ports[i])
        print(f"  ✓ 释放端口: {ports[i]}")

    stats = pool.get_stats()
    print(f"\n  统计: {stats}")
    assert stats["allocated"] == 2, "应该还有 2 个端口被占用"
    assert stats["available"] == 8, "应该有 8 个端口可用"

    print("\n✅ PortPool 测试通过")


def test_working_dir_manager():
    """测试工作目录管理"""
    print("\n" + "=" * 60)
    print("测试 2: WorkingDirManager 基本功能")
    print("=" * 60)

    # 创建管理器（使用测试目录）
    manager = WorkingDirManager(base_dir="/tmp/raycraft_test")

    # 创建 3 个工作目录
    uuids = [str(uuid.uuid4())[:8] for _ in range(3)]
    dirs = []

    for uid in uuids:
        working_dir = manager.create(uid)
        dirs.append(working_dir)
        print(f"  ✓ 创建目录: {working_dir}")
        assert working_dir.exists(), f"目录应该存在: {working_dir}"

    # 获取统计
    stats = manager.get_stats()
    print(f"\n  统计: {stats}")
    assert stats["count"] == 3, "应该有 3 个工作目录"

    # 清理目录
    for uid in uuids:
        manager.cleanup(uid)
        print(f"  ✓ 清理目录: mc-{uid}")

    stats = manager.get_stats()
    print(f"\n  统计: {stats}")
    assert stats["count"] == 0, "应该没有工作目录了"

    print("\n✅ WorkingDirManager 测试通过")


def test_global_resource_manager():
    """测试全局资源管理器（Ray Actor）"""
    print("\n" + "=" * 60)
    print("测试 3: GlobalResourceManager Ray Actor")
    print("=" * 60)

    # 初始化 Ray（如果还未初始化）
    if not ray.is_initialized():
        ray.init(num_gpus=1, ignore_reinit_error=True)

    # 创建全局资源管理器
    manager = GlobalResourceManager.remote(
        display_port_range=(9000, 9010),
        env_port_range=(10000, 10010),
        working_dir_base="/tmp/raycraft_test"
    )

    # 分配 3 个实例的资源
    uuids = [str(uuid.uuid4()) for _ in range(3)]
    allocations = []

    for uid in uuids:
        resources = ray.get(manager.allocate_resources.remote(uid))
        allocations.append(resources)
        print(f"\n  ✓ 分配资源 ({uid[:8]}):")
        print(f"    - DISPLAY: :{resources['display_port']}")
        print(f"    - Env Port: {resources['env_port']}")
        print(f"    - Working Dir: {resources['working_dir']}")

    # 获取统计
    stats = ray.get(manager.get_stats.remote())
    print(f"\n  统计:")
    print(f"    - Active Instances: {stats['active_instances']}")
    print(f"    - DISPLAY Ports: {stats['display_ports']}")
    print(f"    - Env Ports: {stats['env_ports']}")

    assert stats["active_instances"] == 3, "应该有 3 个活动实例"
    assert stats["display_ports"]["allocated"] == 3, "应该分配了 3 个 DISPLAY 端口"
    assert stats["env_ports"]["allocated"] == 3, "应该分配了 3 个 Env 端口"

    # 释放所有资源
    for uid in uuids:
        ray.get(manager.release_resources.remote(uid))
        print(f"  ✓ 释放资源: {uid[:8]}")

    stats = ray.get(manager.get_stats.remote())
    print(f"\n  统计: {stats}")
    assert stats["active_instances"] == 0, "应该没有活动实例"

    print("\n✅ GlobalResourceManager 测试通过")


def test_mc_env_actor_integration():
    """测试 MCEnvActor 集成资源管理"""
    print("\n" + "=" * 60)
    print("测试 4: MCEnvActor 资源管理集成")
    print("=" * 60)

    # 初始化 Ray（如果还未初始化）
    if not ray.is_initialized():
        ray.init(num_gpus=1, ignore_reinit_error=True)

    # 创建全局资源管理器
    manager = GlobalResourceManager.remote(
        display_port_range=(9000, 9010),
        env_port_range=(10000, 10010),
        working_dir_base="/tmp/raycraft_test"
    )

    # 创建测试配置
    test_config = {
        "obs_width": 640,
        "obs_height": 360,
        "preferred_spawn_biome": "plains",
        "action_type": "agent",
        "timestep_limit": 100,
        "seed": 42
    }

    # 创建 3 个 MCEnvActor
    actors = []
    uuids_list = []

    print("\n  创建 3 个 MCEnvActor:")
    for i in range(3):
        uid = str(uuid.uuid4())
        uuids_list.append(uid)

        actor = MCEnvActor.remote(
            uuid=uid,
            config=test_config,
            resource_manager=manager
        )
        actors.append(actor)
        print(f"    ✓ Actor {i+1} 创建: {uid[:8]}")

    # 检查资源管理器状态
    stats = ray.get(manager.get_stats.remote())
    print(f"\n  资源管理器统计（创建后）:")
    print(f"    - Active Instances: {stats['active_instances']}")
    assert stats["active_instances"] == 0, "资源应该在首次 reset 时才分配"

    # 注意：如果真的要调用 reset()，需要有完整的 GPU 环境
    # 这里只测试资源分配逻辑，不实际运行环境
    print("\n  ⚠️  跳过实际 reset() 调用（需要完整 GPU 环境）")
    print("     如需完整测试，请运行 test_gpu_single_env.py")

    # 清理（调用 close）
    print("\n  清理 Actors:")
    for i, actor in enumerate(actors):
        try:
            ray.get(actor.close.remote())
            print(f"    ✓ Actor {i+1} 关闭")
        except Exception as e:
            print(f"    ⚠️  Actor {i+1} 关闭失败 (expected): {e}")

    print("\n✅ MCEnvActor 集成测试通过（基本逻辑）")


def run_all_tests():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("Ray Actor 资源管理系统测试")
    print("=" * 60)

    start_time = time.time()

    try:
        # 测试 1: PortPool
        test_port_pool()

        # 测试 2: WorkingDirManager
        test_working_dir_manager()

        # 测试 3: GlobalResourceManager
        test_global_resource_manager()

        # 测试 4: MCEnvActor 集成
        test_mc_env_actor_integration()

        elapsed = time.time() - start_time

        print("\n" + "=" * 60)
        print(f"✅ 所有测试通过！耗时: {elapsed:.2f}s")
        print("=" * 60)

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"❌ 测试失败: {e}")
        print("=" * 60)
        raise

    finally:
        # 清理 Ray
        if ray.is_initialized():
            ray.shutdown()


if __name__ == "__main__":
    run_all_tests()
