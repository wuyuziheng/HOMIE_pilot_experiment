# CCI 三个独立任务启动命令

以下命令分别放入三个单卡 CCI 任务。它们共用项目目录、Conda 安装和结果根目录，不重复安装软件、不启动 SSH、不修改 `.bashrc`。请先用 `prepare_conda_env.sh` 准备一次 `homie_curriculum` 环境。每个单卡任务内部均使用可见设备 `cuda:0`。

## B：全身单策略 PPO

```bash
set -e
export SHARED_ROOT=/data/260010257
export PROJECT_ROOT=/data/260010257/3stage_curriculum
export TASK_WALLTIME=4h
export SEED=1621
export END=54720
bash /data/260010257/3stage_curriculum/cci/start_B.sh
```

## D：上下肢 IPPO

```bash
set -e
export SHARED_ROOT=/data/260010257
export PROJECT_ROOT=/data/260010257/3stage_curriculum
export TASK_WALLTIME=4h
export SEED=1621
export END=54720
bash /data/260010257/3stage_curriculum/cci/start_D.sh
```

## F：上下肢 CTDE MAPPO

```bash
set -e
export SHARED_ROOT=/data/260010257
export PROJECT_ROOT=/data/260010257/3stage_curriculum
export TASK_WALLTIME=4h
export SEED=1621
export END=54720
bash /data/260010257/3stage_curriculum/cci/start_F.sh
```

当 `TASK_WALLTIME=4h` 到期时，启动器会调用 `/mnt/afs/share/stop-cci --workspace share-space`。若存在对应方法的检查点，重新创建任务并运行相同命令会从最新检查点继续。需要不限时运行时可取消 `TASK_WALLTIME`；若不希望脚本停止工作区，可设置 `STOP_CCI_ON_EXIT=0`。
