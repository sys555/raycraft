# 查看 GPU MC 实例的记录

## 📹 记录保存位置

每个 MC 实例的记录保存在其独立的工作目录中：

```
/mnt/shared-storage-user/leishanzhe/record/
├── mc-{uuid-1}/
│   └── output/
│       └── mc_9000.mp4     # 视频记录（端口号为文件名）
└── mc-{uuid-2}/
    └── output/
        └── mc_9001.mp4
```

**注意**：视频文件名使用 DISPLAY 端口号，不是 episode 编号。例如 `mc_9000.mp4` 表示使用 DISPLAY=:9000 的实例。

---

## 🔍 查找记录

### 方法 1: 列出所有工作目录

```bash
ls -lh /mnt/shared-storage-user/leishanzhe/record/
```

**输出示例：**
```
drwxr-xr-x 3 root root 4.0K mc-c8cbbd1c-xxxx-xxxx/  # Actor 1
drwxr-xr-x 3 root root 4.0K mc-34a26f7d-xxxx-xxxx/  # Actor 2
```

### 方法 2: 查找所有视频文件

```bash
find /mnt/shared-storage-user/leishanzhe/record -name "*.mp4" -type f
```

**输出示例：**
```
/mnt/shared-storage-user/leishanzhe/record/mc-c8cbbd1c-xxxx/output/mc_9000.mp4
/mnt/shared-storage-user/leishanzhe/record/mc-34a26f7d-xxxx/output/mc_9001.mp4
```

### 方法 3: 查看目录结构

```bash
tree /mnt/shared-storage-user/leishanzhe/record -L 3
```

---

## 🎬 记录内容

### 视频文件

**格式**: MP4 (H.264 编码)
**位置**: `{working_dir}/output/episode_0.mp4`
**帧率**: 20 FPS（默认）
**内容**: 第一人称视角 (POV) 的游戏画面

### 其他可能的记录

如果配置了额外选项，还可能包含：

- **`episode_0_action.json`** - 动作序列
- **`episode_0_info.json`** - 环境信息
- **`episode_0.npy`** - 原始观察数组
- **`position_log.jsonl`** - 位置日志

---

## 📥 下载/查看视频

### 在服务器上查看

```bash
# 检查视频文件大小
ls -lh /mnt/shared-storage-user/leishanzhe/record/*/output/*.mp4

# 查看视频信息
ffprobe /mnt/shared-storage-user/leishanzhe/record/mc-xxxxx/output/mc_9000.mp4
```

### 下载到本地

```bash
# 使用 scp 下载（在本地机器运行）
scp user@server:/mnt/shared-storage-user/leishanzhe/record/mc-*/output/*.mp4 ./downloads/

# 或使用 rsync（更好）
rsync -avz --progress user@server:/mnt/shared-storage-user/leishanzhe/record/ ./mc_recordings/
```

### 转换格式（可选）

如果需要更小的文件：

```bash
# 压缩视频
ffmpeg -i episode_0.mp4 -crf 28 episode_0_compressed.mp4

# 转换为 GIF
ffmpeg -i episode_0.mp4 -vf "fps=5,scale=320:-1" episode_0.gif
```

---

## 🛠️ 测试脚本中查看记录

在测试成功后，脚本会输出工作目录位置：

```python
# tests/test_2_gpu_instances.py 的输出会显示：
[MCSimulator] Using working_dir=/mnt/shared-storage-user/leishanzhe/record/mc-xxxxx
[MCSimulator] Using output_dir=/mnt/shared-storage-user/leishanzhe/record/mc-xxxxx/output
```

你可以直接去这些目录查看。

---

## 📊 检查记录是否生成

### 在测试运行时

```bash
# 监控 output 目录
watch -n 5 'find /mnt/shared-storage-user/leishanzhe/record -name "*.mp4" -exec ls -lh {} \;'
```

### 测试完成后

```bash
# 统计视频数量和大小
find /mnt/shared-storage-user/leishanzhe/record -name "*.mp4" -exec du -h {} \; | sort -h
```

**预期输出：**
```
15M  /mnt/shared-storage-user/leishanzhe/record/mc-xxxxx/output/mc_9000.mp4
18M  /mnt/shared-storage-user/leishanzhe/record/mc-yyyyy/output/mc_9001.mp4
```

---

## 🎥 视频内容说明

### GPU MineStudio 录制机制

GPU 版本的 MineStudio 使用 **ffmpeg x11grab** 直接从 X11 display 抓取屏幕：

```python
# XvfbRecorder 类使用 ffmpeg 命令
ffmpeg -y -f x11grab \
  -probesize 32M \
  -flush_packets 0 \
  -r 120 \
  -s {width}x{height} \
  -i :{display_port} \
  -c:v libx264 \
  -preset ultrafast \
  -crf 12 \
  {output_file}
```

**关键特性**：
- **实时抓屏**：直接从 Xvfb 的 X11 display 抓取，不需要额外的渲染
- **高帧率**：默认 120 FPS（可配置）
- **硬件加速**：使用 GPU 渲染，CPU 只负责视频编码
- **自动保存**：通过环境变量 `MC_OUTPUT_DIR` 指定保存位置

**路径配置流程**：
1. `mc_simulator.py` 设置 `os.environ['MC_OUTPUT_DIR'] = '/mnt/shared-storage-user/leishanzhe/record/mc-{uuid}/output'`
2. `_multiagent.py` 读取环境变量构建视频文件路径
3. XvfbRecorder 保存到 `{MC_OUTPUT_DIR}/mc_{port}.mp4`

### 记录时机

- ✅ **自动记录**：从 reset() 开始就自动录制
- ✅ **保存时机**：
  - Episode 结束时 (done=True)
  - 调用 close() 时
  - ffmpeg 进程会自动 flush 缓冲区

### 帧内容

- **分辨率**：取决于 Xvfb 配置（默认 640x360）
- **视角**：第一人称 POV
- **帧率**：120 FPS（XvfbRecorder 默认）

---

## 🔧 如果没有视频生成

### 原因 1: Episode 太短

如果实例启动后立即关闭，可能没有足够的帧：

```python
# 在测试脚本中增加步数
for step in range(100):  # 增加到 100 步
    result = ray.get(actor.step.remote(action))
```

### 原因 2: 没有调用 close()

确保测试脚本调用了 `close()`：

```python
ray.get(actor.close.remote())  # 这会触发视频保存
```

### 原因 3: 权限问题

```bash
# 检查目录权限
ls -la /mnt/shared-storage-user/leishanzhe/record/

# 如果权限不足
chmod -R 755 /mnt/shared-storage-user/leishanzhe/record/
```

---

## 🚀 快速查看脚本

创建一个便捷脚本查看所有记录：

```bash
#!/bin/bash
# view_recordings.sh

echo "=== MC 实例记录查看 ==="
echo ""

WORKING_DIR="/mnt/shared-storage-user/leishanzhe/record"

# 统计工作目录
echo "工作目录数量："
ls -d $WORKING_DIR/mc-* 2>/dev/null | wc -l

echo ""
echo "视频文件："
find $WORKING_DIR -name "*.mp4" -exec ls -lh {} \; 2>/dev/null

echo ""
echo "总大小："
du -sh $WORKING_DIR/ 2>/dev/null
```

运行：
```bash
chmod +x scripts/view_recordings.sh
bash scripts/view_recordings.sh
```

---

## 📋 清理记录

测试完成后清理：

```bash
# 删除所有记录
rm -rf /mnt/shared-storage-user/leishanzhe/record/

# 或只删除某个实例
rm -rf /mnt/shared-storage-user/leishanzhe/record/mc-xxxxx/
```

---

## ✅ 验证记录正常

成功的标志：

- [x] 每个实例都有独立的工作目录
- [x] output 目录存在
- [x] episode_0.mp4 文件存在且 > 1MB
- [x] 视频可以用 ffmpeg/vlc 播放
- [x] 视频显示 Minecraft 游戏画面

---

**现在运行测试后，就可以去查看录制的视频了！** 🎬
