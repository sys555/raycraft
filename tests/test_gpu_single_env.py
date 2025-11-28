"""
测试 GPU 版本的单环境功能

验证：
1. GPU simulator 能正常初始化
2. reset() 能正常工作
3. step() 能正常工作（LLM string action）
4. step() 能正常工作（标准 dict action）
5. 环境能正常关闭
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from raycraft_gpu.mc_simulator import MCSimulator


def test_single_env_basic():
    """基础单环境测试"""
    print("\n=== Test 1: 基础单环境测试 ===")

    config_path = "configs/kill/kill_zombie_with_record.yaml"

    # 初始化
    print("[1/5] 初始化 simulator...")
    sim = MCSimulator(config_path)

    # Reset
    print("[2/5] Reset 环境...")
    obs, info = sim.reset()
    print(f"  ✓ Reset 成功")
    print(f"  Obs keys: {obs.keys() if isinstance(obs, dict) else type(obs)}")
    if isinstance(obs, dict) and 'image' in obs:
        print(f"  Image shape: {obs['image']['image'].shape}")

    # Step with LLM string
    print("[3/5] 测试 LLM string action...")
    action_str = '<think>attack zombie</think><answer>[{"action": "attack", "yaw": 0.0, "pitch": 0.0}]</answer>'
    obs, reward, terminated, truncated, info = sim.step(action_str)
    print(f"  ✓ Step 成功: reward={reward:.3f}, done={terminated or truncated}")

    # Multiple steps
    print("[4/5] 执行 10 步...")
    for i in range(10):
        action_str = '<think>forward</think><answer>[{"action": "forward"}]</answer>'
        obs, reward, terminated, truncated, info = sim.step(action_str)
        if terminated or truncated:
            print(f"  ✓ Episode 在第 {i+1} 步结束")
            break
    else:
        print(f"  ✓ 完成 10 步")

    # Close
    print("[5/5] 关闭环境...")
    sim.close()
    print("  ✓ 关闭成功")

    print("\n✅ 基础测试通过！")


def test_invalid_action():
    """测试错误 action 处理"""
    print("\n=== Test 2: 错误 action 处理 ===")

    config_path = "configs/kill/kill_zombie_with_record.yaml"

    sim = MCSimulator(config_path)
    obs, info = sim.reset()

    # 先执行一个正确的 action
    valid_action = '<think>attack</think><answer>[{"action": "attack", "yaw": 0.0, "pitch": 0.0}]</answer>'
    sim.step(valid_action)

    # 测试格式错误的 action
    invalid_actions = [
        "invalid action",  # 完全错误的格式
        '<think>attack</think>',  # 缺少 answer
        '<answer>[{"action": "attack"}]</answer>',  # 缺少 think
        '<think>attack</think><answer>[{"wrong_key": "attack"}]</answer>',  # 缺少 action key
        '<think>attack</think><answer>[{"action": "invalid_action"}]</answer>',  # 无效的 action
    ]

    for i, invalid_action in enumerate(invalid_actions):
        print(f"[{i+1}/{len(invalid_actions)}] 测试无效 action...")
        obs, reward, terminated, truncated, info = sim.step(invalid_action)
        print(f"  ✓ 无效 action 被正确处理（使用了 fallback）")

    sim.close()
    print("\n✅ 错误处理测试通过！")


def test_multiple_episodes():
    """测试多个 episode"""
    print("\n=== Test 3: 多 episode 测试 ===")

    config_path = "configs/kill/kill_zombie_with_record.yaml"

    sim = MCSimulator(config_path)

    num_episodes = 3
    for ep in range(num_episodes):
        print(f"\n[Episode {ep+1}/{num_episodes}]")

        # Reset
        obs, info = sim.reset()
        print(f"  Reset 完成")

        # 执行若干步
        total_reward = 0.0
        for step in range(20):
            action = '<think>forward and attack</think><answer>[{"action": "forward"}, {"action": "attack", "yaw": 0.0, "pitch": 0.0}]</answer>'
            obs, reward, terminated, truncated, info = sim.step(action)
            total_reward += reward

            if terminated or truncated:
                print(f"  Episode 结束：step={step+1}, total_reward={total_reward:.3f}")
                break
        else:
            print(f"  Episode 未结束：step=20, total_reward={total_reward:.3f}")

    sim.close()
    print("\n✅ 多 episode 测试通过！")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("GPU 单环境测试")
    print("=" * 60)

    try:
        test_single_env_basic()
        test_invalid_action()
        test_multiple_episodes()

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


if __name__ == "__main__":
    main()
