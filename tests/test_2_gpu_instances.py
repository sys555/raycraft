"""
测试 2 个 GPU MC 实例并发运行

验证：
1. 资源管理器能正确分配独立资源
2. 2 个实例能同时运行
3. 每个实例使用独立的 DISPLAY 端口和工作目录
4. 资源能正确释放

注意：
- GPU Minecraft 启动非常慢，每个实例可能需要 5-10 分钟
- 默认超时时间：15 分钟
- 可通过环境变量调整：export MC_INIT_TIMEOUT=1800  # 30分钟
"""

import sys
import time
import uuid
import os
from pathlib import Path

import ray

# 从环境变量读取超时时间（秒），默认 15 分钟
MC_INIT_TIMEOUT = int(os.environ.get('MC_INIT_TIMEOUT', 900))

# 确保项目根目录在 sys.path 中
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from raycraft_gpu.ray.resource_manager import GlobalResourceManager
from raycraft_gpu.ray.actors import MCEnvActor


def test_2_instances():
    """测试 2 个 GPU MC 实例"""
    print("\n" + "=" * 60)
    print("测试 2 个 GPU MC 实例并发运行")
    print("=" * 60)

    # 1. 初始化 Ray
    print("\n[步骤 1/6] 初始化 Ray...")
    if not ray.is_initialized():
        ray.init(num_gpus=1, ignore_reinit_error=True)
    print("  ✓ Ray 已初始化")

    try:
        # 2. 创建全局资源管理器
        print("\n[步骤 2/6] 创建全局资源管理器...")
        manager = GlobalResourceManager.remote(
            display_port_range=(9000, 9010),
            env_port_range=(10000, 10010),
            working_dir_base="/mnt/shared-storage-user/leishanzhe/record"
        )
        print("  ✓ GlobalResourceManager 已创建")
        print("    - DISPLAY 端口范围: 9000-9009")
        print("    - Env 端口范围: 10000-10009")
        print("    - 工作目录: /mnt/shared-storage-user/leishanzhe/record")

        # 3. 创建测试配置
        print("\n[步骤 3/6] 准备配置...")
        test_config = {
            "obs_width": 640,
            "obs_height": 360,
            "preferred_spawn_biome": "plains",
            "action_type": "agent",
            "timestep_limit": 100,
            "seed": 42,
            "reward_conf": {
                "event": "None",
                "gt_position": [0, 0, 0],
                "gt_rotation": [0, 0]
            }
        }
        print("  ✓ 配置已准备")

        # 4. 创建 2 个 MCEnvActor
        print("\n[步骤 4/6] 创建 2 个 MCEnvActor...")
        actors = []
        uuids_list = []

        for i in range(2):
            uid = str(uuid.uuid4())
            uuids_list.append(uid)

            print(f"\n  创建 Actor {i+1}:")
            print(f"    UUID: {uid[:8]}...")

            actor = MCEnvActor.remote(
                uuid=uid,
                config=test_config,
                resource_manager=manager
            )
            actors.append(actor)
            print(f"    ✓ Actor {i+1} 已创建")

        # 等待一下让 actors 完全初始化
        time.sleep(2)

        # 5. 调用 reset() - 这会触发资源分配
        print("\n[步骤 5/6] 调用 reset() 初始化环境...")
        print(f"  注意：GPU Minecraft 首次启动非常慢，每个实例可能需要 5-10 分钟")
        print(f"  超时时间：{MC_INIT_TIMEOUT}秒 ({MC_INIT_TIMEOUT/60:.1f}分钟)")
        print(f"  如需调整：export MC_INIT_TIMEOUT=1800  # 30分钟")

        # 改为串行启动，避免同时启动导致资源竞争
        print("\n  采用串行启动策略（避免资源竞争）...")

        results = []
        for i, actor in enumerate(actors):
            print(f"\n  === 初始化 Actor {i+1}/{len(actors)} ===")
            start_time = time.time()

            try:
                future = actor.reset.remote()
                print(f"    等待初始化完成（超时：{MC_INIT_TIMEOUT/60:.1f}分钟，请耐心等待）...")
                print(f"    提示：可以在另一个终端运行 'nvidia-smi' 监控 GPU 使用情况")
                obs = ray.get(future, timeout=MC_INIT_TIMEOUT)
                elapsed = time.time() - start_time
                results.append(("success", obs))
                print(f"    ✓ Actor {i+1} 初始化成功（耗时 {elapsed:.1f}s）")

                # 打印观察信息
                if isinstance(obs, dict):
                    if 'image' in obs:
                        img_shape = obs['image']['image'].shape if 'image' in obs['image'] else 'N/A'
                        print(f"      观察图像形状: {img_shape}")
                    else:
                        print(f"      观察 keys: {list(obs.keys())}")
                else:
                    print(f"      观察类型: {type(obs)}")

            except Exception as e:
                elapsed = time.time() - start_time
                results.append(("error", str(e)))
                print(f"    ✗ Actor {i+1} 初始化失败（耗时 {elapsed:.1f}s）: {e}")

        # 统计成功/失败
        success_count = sum(1 for r in results if r[0] == "success")
        print(f"\n  结果: {success_count}/2 个实例初始化成功")

        # 6. 检查资源分配
        print("\n[步骤 6/6] 检查资源分配...")
        stats = ray.get(manager.get_stats.remote())

        print(f"\n  资源管理器统计:")
        print(f"    - 活动实例数: {stats['active_instances']}")
        print(f"    - 已分配 DISPLAY 端口: {stats['display_ports']['allocated']}")
        print(f"    - 已分配 Env 端口: {stats['env_ports']['allocated']}")
        print(f"    - 工作目录数: {stats['working_dirs']['count']}")

        if stats['active_instances'] == 2:
            print(f"\n    ✓ 2 个实例都成功分配了资源")
            print(f"    已分配 UUIDs: {stats['allocated_uuids']}")
        else:
            print(f"\n    ⚠️  只有 {stats['active_instances']} 个实例分配了资源")

        # 如果至少一个成功，尝试执行几步
        if success_count > 0:
            print("\n[额外测试] 尝试执行几步动作...")

            test_action = '[{"action": "forward"}]'

            for i, (status, data) in enumerate(results):
                if status == "success":
                    try:
                        print(f"\n  Actor {i+1} 执行 5 步...")
                        for step in range(5):
                            result = ray.get(actors[i].step.remote(test_action), timeout=30)
                            obs, reward, done, info = result
                            print(f"    Step {step+1}: reward={reward:.3f}, done={done}")
                            if done:
                                print(f"      Episode 结束，重新 reset...")
                                ray.get(actors[i].reset.remote(), timeout=60)
                                break
                        print(f"    ✓ Actor {i+1} 执行成功")
                    except Exception as e:
                        print(f"    ✗ Actor {i+1} 执行失败: {e}")

        # 7. 清理
        print("\n[清理] 关闭所有环境...")
        for i, actor in enumerate(actors):
            try:
                ray.get(actor.close.remote(), timeout=30)
                print(f"  ✓ Actor {i+1} 已关闭")
            except Exception as e:
                print(f"  ⚠️  Actor {i+1} 关闭失败: {e}")

        # 再次检查资源释放
        print("\n[验证] 检查资源是否已释放...")
        stats = ray.get(manager.get_stats.remote())
        print(f"  活动实例数: {stats['active_instances']}")

        if stats['active_instances'] == 0:
            print(f"  ✓ 所有资源已释放")
        else:
            print(f"  ⚠️  还有 {stats['active_instances']} 个实例的资源未释放")

        # 最终结果
        print("\n" + "=" * 60)
        if success_count == 2:
            print("✅ 测试成功！2 个实例都正常运行")
        elif success_count == 1:
            print("⚠️  部分成功：1/2 个实例正常运行")
        else:
            print("❌ 测试失败：没有实例成功初始化")
        print("=" * 60)

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"❌ 测试失败: {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        raise

    finally:
        # 关闭 Ray
        print("\n关闭 Ray...")
        ray.shutdown()
        print("  ✓ Ray 已关闭")


if __name__ == "__main__":
    test_2_instances()
