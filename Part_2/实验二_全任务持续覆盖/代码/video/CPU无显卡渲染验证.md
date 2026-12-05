# CPU 无显卡视频生成验证

- 验证日期：2026-12-04
- 环境：无可见 CUDA 设备的 CCI Linux 容器
- 强制变量：`CUDA_VISIBLE_DEVICES=`、`NVIDIA_VISIBLE_DEVICES=void`
- OpenGL 后端：`PYOPENGL_PLATFORM=osmesa`
- 输入：B/54720、D/54720、F/54720 最终测试的 `bodies.npz`、`traces.npz`、`episodes.csv`
- 范围：每种方法严格直行动作的前 12 帧

实际结果：

```text
OFFSCREEN_BACKEND=osmesa
PYRENDER_VERSION=0.1.45
TRIMESH_VERSION=4.4.9
VIDEO_RENDERER=mesh
VIDEO_GPU_REQUIRED=no
codec_name=h264
width=1280
height=720
nb_frames=12
CPU_VIDEO_SMOKE_OK
```

三种方法均成功生成 H.264 视频并通过 `ffprobe` 检查。只要已有 NPZ 回放数据，离线 G1 网格渲染不需要 GPU、Isaac Gym 或 PyTorch；从策略检查点重新生成 NPZ 属于另一个评估步骤。

验证中处理了两个环境问题：Linux 还需要 `libglu1-mesa`；相机 `look_at()` 在原位归一化前必须把整数坐标数组转换为浮点数。
