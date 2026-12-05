# CPU 网格视频生成

视频流程分为两个阶段：

1. `gait_eval.py` 运行策略并记录 `bodies.npz`、`traces.npz` 和 `episodes.csv`。
2. `render_recording.sh` 读取上述文件，使用 G1 STL 网格渲染 MP4。

渲染阶段不导入 Isaac Gym、PyTorch 或策略检查点，也不使用 CUDA。默认设置 `PYOPENGL_PLATFORM=osmesa`，可在仅有 CPU 的 Linux 节点运行。

## 一次性依赖

依赖只需在新环境中安装一次，运行脚本本身不会调用 `apt-get` 或 `pip`：

```bash
apt-get update
apt-get install -y libosmesa6 libosmesa6-dev libglu1-mesa ffmpeg fonts-noto-cjk

python -m pip install -r \
  /data/260010257/3stage_curriculum/video/requirements-video.txt
python -m pip install --no-deps "pyrender==0.1.45"
```

## 生成完整 B/D/F 视频

```bash
cd /data/260010257/3stage_curriculum
bash GENERATE_VIDEOS_CPU.sh
```

脚本会选择代表性 B/D/F 检查点，为训练分布和独立测试各导出六类动作。B 没有保留的成功样本，因此生成代表性失败视频；D、F 默认选择成功样本。

## 渲染已有轨迹

```bash
export PROJECT_ROOT=/data/260010257/3stage_curriculum
export PYOPENGL_PLATFORM=osmesa
source /data/260010257/miniconda3/etc/profile.d/conda.sh
conda activate homie_curriculum

bash "$PROJECT_ROOT/video/render_recording.sh" \
  F test \
  "$PROJECT_ROOT/runs/three_stage/seed_1621/test/F/54720" \
  "$PROJECT_ROOT/runs/three_stage/seed_1621/entity_videos/F/test"
```

## CPU 冒烟测试

```bash
bash "$PROJECT_ROOT/video/smoke_test_cpu.sh"
```

测试会隐藏 CUDA，为 B、D、F 各渲染 12 帧严格直行动作，并使用 `ffprobe` 验证 MP4，成功时以 `CPU_VIDEO_SMOKE_OK` 结束。默认输出到 `/tmp/homie_video_cpu_smoke`。
