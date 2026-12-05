# 实验二可执行源码

本目录是实验二经本地—远端核对后的最新版实现，可将其中内容直接复制到 Linux 训练机的 `/data/260010257/3stage_curriculum`。

## 主要组成

- `experiments/`：环境、策略结构、三阶段课程、训练 worker、评估和网格轨迹记录。
- `cci/`：B、D、F 独立启动器及 F 延长训练入口。
- `OpenHomie/`：HomieRL、Unitree G1 模型资源和上游许可证。
- `video/`：仅使用 CPU 的离线网格视频渲染工具。
- `prepare_conda_env.sh`：一次性 Conda 环境准备脚本。
- `CCI启动命令.md`：三种方法的完整启动命令。

## 一次性环境准备

```bash
SHARED_ROOT=/data/260010257 \
ISAAC_GYM_ROOT=/data/260010257/isaacgym \
bash /data/260010257/3stage_curriculum/prepare_conda_env.sh
```

Isaac Gym Preview 4 是外部依赖，本压缩包不重新分发。

## 训练启动

在独立任务中分别使用 `cci/start_B.sh`、`cci/start_D.sh` 和 `cci/start_F.sh`。三者共享结果根目录，但使用各自的方法目录和锁。若另行提供兼容检查点，启动器会自动续训；本包没有 `.pt` 文件，因此干净解压后默认从头训练。

本目录旁边的保留结果仅用于分析，不应直接作为实时训练输出目录。
