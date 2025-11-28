#!/usr/bin/env python3
"""
测试最多能创建多少个 GPU MC 实例

策略：
- 串行创建实例，避免资源竞争
- 只执行 reset()，不执行 step()
- 记录成功创建的实例数量
- 遇到错误时停止并报告
"""

import sys
import time
import os
import uuid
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


def test_max_instances():
    """测试最多能创建多少个实例"""

    print("\n" + "="*80)
    print("  测试最大 GPU MC 实例数量")
    print("="*80)

    # 1. 初始化 Ray
    print("\n[步骤 1] 初始化 Ray...")
    if ray.is_initialized():
        ray.shutdown()
    ray.init(num_gpus=1, ignore_reinit_error=True)
    print("  ✓ Ray 已初始化")

    actors = []
    success_count = 0

    try:
        # 2. 创建全局资源管理器（支持更多端口）
        print("\n[步骤 2] 创建全局资源管理器...")
        manager = GlobalResourceManager.remote(
            display_port_range=(9000, 9100),  # 100 个 DISPLAY 端口
            env_port_range=(10000, 10100),    # 100 个 Env 端口
            working_dir_base="/mnt/shared-storage-user/leishanzhe/record"
        )
        print("  ✓ GlobalResourceManager 已创建")
        print("    - DISPLAY 端口范围: 9000-9099 (100个)")
        print("    - Env 端口范围: 10000-10099 (100个)")
        print("    - 工作目录: /mnt/shared-storage-user/leishanzhe/record")

        # 3. 准备配置
        print("\n[步骤 3] 准备配置...")
        test_config = {
            "obs_width": 640,
            "obs_height": 360,
            "preferred_spawn_biome": "plains",
            "action_type": "env",
            "seed": 42,
            "reward_conf": {
                "event": "None",
                "gt_position": [0, 0, 0],
                "gt_rotation": [0, 0]
            },
            "timestep_limit": 1000,
        }
        print("  ✓ 配置已准备")

        # 4. 串行创建实例，直到失败
        print("\n[步骤 4] 串行创建实例...")
        print("  提示: 按 Ctrl+C 可以提前终止测试\n")

        max_attempts = 100  # 最多尝试 100 个实例

        for i in range(max_attempts):
            try:
                print(f"\n  === 尝试创建实例 #{i+1} ===")
                start_time = time.time()

                # 生成唯一 UUID
                instance_uuid = str(uuid.uuid4())

                # 创建 Actor
                print(f"    [1/2] 创建 MCEnvActor...")
                actor = MCEnvActor.remote(
                    uuid=instance_uuid,
                    config=test_config,
                    resource_manager=manager
                )
                actors.append(actor)

                # 初始化（reset）
                print(f"    [2/2] 初始化环境 (timeout={MC_INIT_TIMEOUT}s)...")
                obs = ray.get(actor.reset.remote(), timeout=MC_INIT_TIMEOUT)

                elapsed = time.time() - start_time
                success_count += 1

                print(f"    ✓ 实例 #{i+1} 创建成功！耗时: {elapsed:.1f}s")
                print(f"    当前成功: {success_count}/{i+1}")

                # 显示资源使用情况
                if (i + 1) % 5 == 0:  # 每 5 个实例显示一次统计
                    stats = ray.get(manager.get_stats.remote())
                    print(f"\n  📊 资源统计 (创建了 {i+1} 个实例):")
                    print(f"    - DISPLAY 端口已用: {stats['display_ports']['allocated']}/{stats['display_ports']['total']}")
                    print(f"    - Env 端口已用: {stats['env_ports']['allocated']}/{stats['env_ports']['total']}")
                    print(f"    - 活跃实例: {stats['active_instances']}")

            except Exception as e:
                elapsed = time.time() - start_time
                print(f"    ✗ 实例 #{i+1} 创建失败！耗时: {elapsed:.1f}s")
                print(f"    错误: {type(e).__name__}: {str(e)[:200]}")
                print(f"\n  ⚠️  达到限制！最多可创建 {success_count} 个实例")
                break

        # 5. 最终统计
        print("\n" + "="*80)
        print("  测试完成")
        print("="*80)
        print(f"\n  📈 结果统计:")
        print(f"    - 成功创建: {success_count} 个实例")
        print(f"    - 失败次数: {len(actors) - success_count}")
        print(f"    - 成功率: {success_count}/{len(actors)} ({100*success_count/max(len(actors),1):.1f}%)")

        # 显示最终资源使用
        stats = ray.get(manager.get_stats.remote())
        print(f"\n  📊 最终资源使用:")
        print(f"    - DISPLAY 端口: {stats['display_ports']['allocated']}/{stats['display_ports']['total']}")
        print(f"    - Env 端口: {stats['env_ports']['allocated']}/{stats['env_ports']['total']}")
        print(f"    - 活跃实例: {stats['active_instances']}")
        print(f"    - 工作目录总大小: {stats['working_dirs']['total_size_mb']:.1f} MB")

        # 6. 询问是否清理
        print("\n" + "="*80)
        print("  实例已创建，保持运行状态")
        print("="*80)
        print(f"\n  💡 提示:")
        print(f"    - 所有实例仍在运行")
        print(f"    - 工作目录: /mnt/shared-storage-user/leishanzhe/record/")
        print(f"    - 视频文件: /mnt/shared-storage-user/leishanzhe/record/mc-*/output/mc_*.mp4")
        print(f"\n  按 Enter 清理所有实例...")
        input()

    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断测试")
        print(f"  已成功创建: {success_count} 个实例")

    finally:
        # 7. 清理
        print("\n[清理] 关闭所有环境...")
        for i, actor in enumerate(actors):
            try:
                print(f"  关闭实例 #{i+1}...", end="")
                ray.get(actor.close.remote(), timeout=30)
                print(" ✓")
            except Exception as e:
                print(f" ✗ ({e})")

        print("\n关闭 Ray...")
        ray.shutdown()

        print("\n✓ 测试结束")
        print(f"  最大实例数: {success_count}")


if __name__ == "__main__":
    test_max_instances()
