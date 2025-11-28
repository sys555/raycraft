#!/bin/bash
# 查看 MC 实例录制的视频

echo "=========================================="
echo "  MC 实例录制查看工具"
echo "=========================================="
echo ""

# 检查工作目录是否存在
WORKING_DIR="/mnt/shared-storage-user/leishanzhe/record"
if [ ! -d "$WORKING_DIR" ]; then
    echo "❌ 未找到工作目录 $WORKING_DIR"
    echo "   可能原因："
    echo "   1. 还没有运行过测试"
    echo "   2. 测试失败，未创建工作目录"
    echo "   3. 目录已被清理"
    exit 1
fi

# 统计实例数量
instance_count=$(ls -d $WORKING_DIR/mc-* 2>/dev/null | wc -l)
echo "📁 找到 $instance_count 个实例工作目录"
echo ""

if [ $instance_count -eq 0 ]; then
    echo "❌ 没有实例目录"
    exit 1
fi

# 列出所有实例
echo "📋 实例列表："
echo "----------------------------------------"
for dir in $WORKING_DIR/mc-*; do
    if [ -d "$dir" ]; then
        uuid=$(basename "$dir" | sed 's/mc-//')
        short_uuid=$(echo "$uuid" | cut -d'-' -f1)

        echo "  🔹 实例: $short_uuid"
        echo "     目录: $dir"

        # 检查 output 目录
        if [ -d "$dir/output" ]; then
            video_count=$(ls "$dir/output"/mc_*.mp4 2>/dev/null | wc -l)
            if [ $video_count -gt 0 ]; then
                echo "     视频: ✅ $video_count 个"
                for video in "$dir/output"/mc_*.mp4; do
                    size=$(du -h "$video" | cut -f1)
                    name=$(basename "$video")
                    # 提取端口号
                    port=$(echo "$name" | sed 's/mc_\([0-9]*\)\.mp4/\1/')
                    echo "        - $name ($size) [DISPLAY=$port]"
                done
            else
                echo "     视频: ❌ 未生成"
            fi
        else
            echo "     视频: ❌ output 目录不存在"
        fi
        echo ""
    fi
done

# 总大小统计
echo "----------------------------------------"
total_size=$(du -sh $WORKING_DIR/ 2>/dev/null | cut -f1)
echo "💾 总占用空间: $total_size"
echo ""

# 视频详情
video_files=$(find $WORKING_DIR -name "*.mp4" 2>/dev/null)
if [ -n "$video_files" ]; then
    echo "🎬 视频文件详情："
    echo "----------------------------------------"
    while IFS= read -r video; do
        if [ -f "$video" ]; then
            size=$(du -h "$video" | cut -f1)
            echo "  📹 $video"
            echo "     大小: $size"

            # 如果有 ffprobe，显示视频信息
            if command -v ffprobe &> /dev/null; then
                duration=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$video" 2>/dev/null)
                if [ -n "$duration" ]; then
                    duration_formatted=$(printf "%.1f" "$duration")
                    echo "     时长: ${duration_formatted}秒"
                fi

                resolution=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$video" 2>/dev/null)
                if [ -n "$resolution" ]; then
                    echo "     分辨率: $resolution"
                fi
            fi
            echo ""
        fi
    done <<< "$video_files"
else
    echo "❌ 未找到视频文件"
fi

echo "=========================================="
echo ""
echo "💡 提示："
echo "  - 下载视频: scp user@server:$WORKING_DIR/mc-*/output/*.mp4 ./local_path/"
echo "  - 播放视频: vlc $WORKING_DIR/mc-*/output/*.mp4"
echo "  - 清理记录: rm -rf $WORKING_DIR/"
echo ""
