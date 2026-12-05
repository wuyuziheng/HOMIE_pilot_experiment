# Part I · HOMIE G1 课程学习实验代码与材料清单

本清单由 AI 辅助整理，依据为项目使用的 OpenHomie 源码、两批 ACP 训练记录与 Part I 报告。报告比较 **9 个独立训练的策略，每种方法使用 1 个训练种子**。第一批运行了原版 HOMIE 和三种仅调整上肢采样的课程。第二批补跑五档均匀上肢对照 `uniform5`，并运行四种上下肢联合课程。按报告的科学问题分组时，`uniform5` 应与第一批的四种方法一起比较。

下文的图 1–5 和表 1 采用 Part I 独立 PDF 的编号，在课程总报告中依次对应**图 2–6 和表 2**。所有路径均从 ZIP 解压后的 `HOMIE_Part_I/` 起算。

| 简称 | 包内目录 |
|---|---|
| `H/` | `RL/RL_FinalProject/Codes/homie/` |
| `A/` | `RL/学习辅助/HOMIE课程采样测试/` |
| `R/` | `A/项目报告_课程学习/` |
| `D/` | `A/联合课程结果_JumR1BGt/输入/` |
| `M/` | `A/课程难度分析_7YTlRK/` |

## 文件与报告的对应关系

| 要核对的内容 | 包内文件或目录 | 这些文件提供什么 |
|---|---|---|
| 提交入口与团队分工 | 根目录 `README.md`、`RESULTS.md`、`CONTRIBUTIONS.md`、`SHA256SUMS.txt` | 运行说明、结果索引、贡献说明、文件 SHA-256 校验清单。组员应在提交前核实姓名和各自承担的工作。 |
| Part I 正文、结果出处与参考文献 | `R/report.pdf`、`R/provenance.pdf`、`R/result_values.csv`、`R/HOMIE_TeX/` | 正文的 E1–E6 标记对应出处说明。CSV 列明每个数值的来源文件、字段、筛选条件、单位和统计方式。TeX 与 BibTeX 记录原版 HOMIE、LP、ALP 和失败驱动采样的文献来源。 |
| G1 模型、指令和奖励 | `H/code/OpenHomie-main/HomieRL/legged_gym/`，重点为 `legged_gym/envs/g1/g1_29dof_config.py`、`legged_gym/envs/base/legged_robot.py` 和 `resources/robots/g1_description/g1.urdf`（三者均相对于本行的 `legged_gym/`） | 提供 G1 关节与几何模型、原版 HOMIE 上肢目标采样及插值、下肢速度与高度指令、物理环境和奖励计算。 |
| 状态估计与 PPO 更新 | `H/code/OpenHomie-main/HomieRL/rsl_rl/rsl_rl/` 下的 `modules/`、`algorithms/him_ppo.py`、`runners/him_on_policy_runner.py` 和 `storage/` | 提供 actor、critic、HIM 状态估计器、轨迹缓存和 PPO 更新。阅读此处可区分原有的策略优化算法与本项目修改的指令采样过程。上游许可证随源码保留。 |
| 第一批 · 原版与仅上肢自适应课程 | `H/acl_v1/run.sh`、`experiment.py`、`curriculum.py`、`g1_adapter.py`（后三者同目录） | 重现 `homie`、`lp`、`alp`、`f`。后三者在五个上肢采样级别 ρ ∈ {0, 0.25, 0.5, 0.75, 1} 间分配概率，沿用原下肢指令分布。LP 取平滑评分的有符号增量，ALP 取其绝对值，F 取提前终止率。 |
| 第二批 · 上肢均匀对照与 25 格联合课程 | `H/acl_v2/run.sh`、`experiment.py`、`curriculum.py`、`joint_commands.py`、`g1_adapter.py`（后四者同目录） | `uniform5` 按每档 20% 抽取上肢 ρ，下肢仍按原版方式抽取。`joint_fixed`、`joint_lp`、`joint_alp`、`joint_f` 将五个 ρ 与站立、浅蹲、深蹲、慢走、快走相交。下蹲按较站立高度下降是否达到 0.35 m 分组，行走按指令平面速度是否达到 0.8 m/s 分组。固定参照的五类下肢边际概率依次为 1/6、1/6、1/6、1/4、1/4，每类内五个 ρ 初始等概率。 |
| 基线配置与终点评估 | 两批各自的 `baseline.py`、`reference_config.json`、`reference_sources.json`、`evaluate_g1_reference.py` 和 `check_results.py`，分别位于 `H/acl_v1/`、`H/acl_v2/` | 将环境配置和核心源码与基线清单比对。独立终点评估使用种子 42，在 1,000 个环境中对最终检查点 `model_1999.pt` 运行至首次终止或 20 秒，再汇总平面速度、偏航角速度、高度误差、动作对称性损失和存活时间。 |
| 上肢改变目标时的运动量和后续误差 | `H/acl_v1/motion.py`、`H/acl_v1/heatmaps.py`（第二批也有同名脚本），`M/event_features.pkl.gz`、`M/paired_rho.csv`、`M/rho_interaction.csv` | 训练端记录目标切换附近的运动和终止事件。事件级特征表可重新统计每个计划转角与指令角速度变化区间的一秒失败率。配对表比较同一下肢指令在 ρ=0 与 ρ=1 时的误差增量。 |
| 训练曲线、采样概率和评估结果的原始输入 | `D/v1/`、`D/v2/` 各自的 `console.log`、`exit-code.txt` 和方法子目录 | `console.log` 给出每轮平均训练回报。方法目录内 `config.json`、`baseline_alignment.json` 记录配置与代码核验，`target_curve.csv` 给出固定测试指令下的曲线，`curriculum.csv` 记录各课程格的测量，`old_protocol/` 保存终点评估协议、逐环境明细和汇总。可从报告表格回查测试种子、检查点摘要和统计对象。 |
| 正文表格与五张图 | `R/audit_results.py`、`R/plot_figures.py`、`R/plot_motion.py`、`R/plot_paired_response.py`，以及 `R/figure_data/`、`R/HOMIE_TeX/figures/` | `audit_results.py` 从两批输入重算数值索引。图 1 `learning_curves`、图 4 `sampling`、图 5 `task_response` 由 `plot_figures.py` 生成。图 2 `motion_boundaries` 和图 3 `paired_response` 分别由另两个绘图脚本生成。每个图名均对应一份作图 CSV 和一份排版用 PDF。 |
| Linux 训练环境 | `H/scripts/install_env.sh`、`H/scripts/runtime_common.sh`、`H/scripts/constraints.txt`、`H/scripts/check_runtime.py` | 定位训练项目目录，按项目使用的 Python 和 PyTorch 版本安装依赖并检查 Isaac Gym。重新训练要准备 Linux x86-64、兼容的 NVIDIA GPU 与驱动，并自行取得 Isaac Gym Preview 4 Linux 包和 Miniforge 安装程序。已有结果的核对及绘图可在 CPU 上执行。 |

## 怎样核验

- **核对一个表格数字。** 在 `R/result_values.csv` 中筛选 `result_id = E2.homie.height_error`，顺着该行所列路径检查 1,000 个环境的高度误差统计。记录值约 0.03170 m，对应正文终点表的 3.17 cm。
- **核对一个联合课程。** 在 `D/v2/joint_f/curriculum.csv` 中查找更新 250、快走、ρ=1 的记录。对照 `R/figure_data/sampling.csv` 和图 4，可检查该格更新后的抽样概率约为 27.62%，适用于接下来的 25 轮 PPO 更新。
- **重跑报告对应的九个方法。** 在 Linux GPU 环境把 `Miniforge3-Linux-x86_64.sh` 和 `IsaacGym_Preview_4_Package.tar` 放入 `H/packages/`。进入 `H/`，依次运行 `bash scripts/install_env.sh`、`bash acl_v1/run.sh full all 1`、`bash acl_v2/run.sh full with_fixed 1`。第二批用 `with_fixed` 才会运行 `joint_fixed`。每条课程训练均用 4,096 个并行环境、每轮 50 个控制步、2,000 轮 PPO 更新。各训练种子均为 1，跨方法差异的可重复性仍需用其他训练种子检验。
