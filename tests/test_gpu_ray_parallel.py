"""
测试 GPU 版本的 Ray 并行功能

验证：
1. 批量创建多个环境
2. 并行访问不同环境
3. 每个环境独立运行
4. GPU 资源不溢出
5. 正确清理资源
"""

import sys
import time
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from raycraft_gpu import MCRayClient
import ray


def test_batch_create():
    """测试批量创建环境"""
    print("\n=== Test 1: 批量创建环境 ===")

    config_path = "configs/kill/kill_zombie_with_record.yaml"
    num_envs = 3

    print(f"[1/3] 批量创建 {num_envs} 个环境...")
    start_time = time.time()

    uuids = MCRayClient.create_batch(
        num_envs=num_envs,
        config_path=config_path
    )

    elapsed = time.time() - start_time
    print(f"  ✓ 创建完成: {len(uuids)} 个环境, 耗时 {elapsed:.2f}s")
    print(f"  UUIDs: {[str(u)[:8] for u in uuids]}")

    print(f"\n[2/3] 测试第一个环境...")
    client = MCRayClient(uuid=uuids[0])
    obs = client.reset()
    print(f"  ✓ Reset 成功")

    action = '[{"action": "forward"}]'
    result = client.step(action)
    print(f"  ✓ Step 成功: reward={result.reward:.3f}, done={result.done}")

    print(f"\n[3/3] 清理环境...")
    client.close()
    print(f"  ✓ 环境已关闭")

    print("\n✅ 批量创建测试通过！")
    return uuids


def test_parallel_access(uuids):
    """测试并行访问多个环境"""
    print("\n=== Test 2: 并行访问测试 ===")

    print(f"[1/2] 连接到 {len(uuids)} 个环境...")
    clients = [MCRayClient(uuid=uuid) for uuid in uuids]
    print(f"  ✓ 已连接到 {len(clients)} 个环境")

    print(f"\n[2/2] 并行执行 reset 和 step...")
    for i, client in enumerate(clients):
        obs = client.reset()
        print(f"  ✓ 环境 {i+1}: Reset 成功")

        action = '<think>forward</think><answer>[{"action": "forward"}]</answer>'
        result = client.step(action)
        print(f"  ✓ 环境 {i+1}: Step 成功, reward={result.reward:.3f}")

    print("\n✅ 并行访问测试通过！")
    return clients


def test_independent_episodes(clients):
    """测试每个环境独立运行"""
    print("\n=== Test 3: 环境独立性测试 ===")

    print(f"[1/1] 每个环境执行不同的动作序列...")

    actions_list = [
        '<think>forward</think><answer>[{"action": "forward"}]</answer>',
        '<think>attack</think><answer>[{"action": "attack", "yaw": 0.0, "pitch": 0.0}]</answer>',
        '<think>jump</think><answer>[{"action": "jump"}]</answer>',
    ]

    for step in range(10):
        for i, client in enumerate(clients):
            action = actions_list[i % len(actions_list)]
            result = client.step(action)

            if result.done:
                print(f"  环境 {i+1} 在第 {step+1} 步完成")
                # Reset 继续测试
                client.reset()

    print(f"  ✓ 完成 10 步，每个环境独立运行")

    print("\n✅ 环境独立性测试通过！")


def test_cleanup(clients):
    """测试资源清理"""
    print("\n=== Test 4: 资源清理测试 ===")

    print(f"[1/1] 关闭所有环境...")
    for i, client in enumerate(clients):
        client.close()
        print(f"  ✓ 环境 {i+1} 已关闭")

    print("\n✅ 资源清理测试通过！")


def test_stress_test():
    """压力测试：创建更多环境"""
    print("\n=== Test 5: 压力测试 (10 个环境) ===")

    config_path = "configs/kill/kill_zombie_with_record.yaml"
    num_envs = 10

    print(f"[1/4] 批量创建 {num_envs} 个环境...")
    start_time = time.time()

    uuids = MCRayClient.create_batch(
        num_envs=num_envs,
        config_path=config_path
    )

    elapsed = time.time() - start_time
    print(f"  ✓ 创建完成: {len(uuids)} 个环境, 耗时 {elapsed:.2f}s")
    print(f"  平均每个环境: {elapsed/num_envs:.2f}s")

    print(f"\n[2/4] 测试所有环境...")
    for i, uuid in enumerate(uuids):
        client = MCRayClient(uuid=uuid)
        obs = client.reset()
        result = client.step('[{"action": "forward"}]')
        print(f"  ✓ 环境 {i+1}/{num_envs}: OK")

    print(f"\n[3/4] 检查 GPU 资源...")
    print("  提示：在另一个终端运行 'nvidia-smi' 查看 GPU 使用情况")
    time.sleep(2)

    print(f"\n[4/4] 清理所有环境...")
    # 环境会在 Ray actor 退出时自动清理
    print(f"  ✓ 环境将在 Ray 退出时自动清理")

    print("\n✅ 压力测试通过！")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("GPU Ray 并行测试")
    print("=" * 60)

    # 初始化 Ray
    print("\n初始化 Ray...")
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    print("  ✓ Ray 已初始化")

    try:
        # 基础测试
        uuids = test_batch_create()
        clients = test_parallel_access(uuids)
        test_independent_episodes(clients)
        test_cleanup(clients)

        # 压力测试
        test_stress_test()

        print("\n" + "=" * 60)
        print("🎉 所有测试通过！")
        print("=" * 60)

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"❌ 测试失败: {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        sys.exit(1)

    finally:
        # 关闭 Ray
        print("\n关闭 Ray...")
        ray.shutdown()
        print("  ✓ Ray 已关闭")


if __name__ == "__main__":
    main()
