# HOMIE G1 curriculum experiments · Part I

This archive accompanies the course-report section *What does a curriculum teach the HOMIE locomotion policy?* It contains the code and retained evidence for nine G1 locomotion policies. The experiment changes which upper-body motions and lower-body commands provide training data for proximal policy optimization (PPO). Use the CPU instructions to check a reported number or redraw a figure. Use the GPU instructions to train new policies.

## Find the material behind a result

Use the [result-by-result index](RESULTS.md) for a figure or table cited in the final report, or the [Chinese file inventory](Part_I_实验代码清单.md) for a directory-by-directory guide. Figures 2–6 and Table 2 in the integrated final report correspond to Figures 1–5 and Table 1 in the standalone Part I PDF.

| Question | Material in this archive |
|---|---|
| Which methods, comparisons and limitations does the report describe? | [Report section (PDF)](RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/report.pdf) · [English TeX source](RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/HOMIE_TeX/curriculum_section.tex) |
| Which observations produced a number? | [Experimental provenance, E1–E6](RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/provenance.pdf) · [Numeric ledger](RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/result_values.csv) · [Audit script](RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/audit_results.py) |
| Where are the training, sampling and evaluation records? | [Native HOMIE and three upper-only curricula](RL/学习辅助/HOMIE课程采样测试/联合课程结果_JumR1BGt/输入/v1/) · [Uniform upper-body reference and four joint curricula](RL/学习辅助/HOMIE课程采样测试/联合课程结果_JumR1BGt/输入/v2/) |
| How are task probabilities applied? | [Upper-only sampling and updates](RL/RL_FinalProject/Codes/homie/acl_v1/curriculum.py) · [Joint updates](RL/RL_FinalProject/Codes/homie/acl_v2/curriculum.py) · [Lower-command sampling and occupancy counting](RL/RL_FinalProject/Codes/homie/acl_v2/joint_commands.py) |
| Where are tracking errors and falls measured? | [Common final evaluation](RL/RL_FinalProject/Codes/homie/acl_v1/evaluate_g1_reference.py) · [Upper-target switch measurements](RL/RL_FinalProject/Codes/homie/acl_v1/motion.py) · [Event-level analysis and paired estimates](RL/学习辅助/HOMIE课程采样测试/课程难度分析_7YTlRK/) |
| What should be credited to the team? | [Member contribution record and confirmation fields](CONTRIBUTIONS.md) |

A worked lookup: find `E2.joint_f.height_error` in the ledger, follow its path relative to the report directory, and use the listed column and reduction. That entry is in metres. Multiply by 100 for the endpoint table in centimetres. The five figures have corresponding CSVs and vector PDFs with identical stems: `learning_curves`, `motion_boundaries`, `paired_response`, `sampling` and `task_response`. [Figure inputs](RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/figure_data/) · [Rendered figures](RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/HOMIE_TeX/figures/)

## Check the archived results on a CPU

Extract the ZIP with its full directory tree. In the extracted `HOMIE_Part_I/` directory, run `sha256sum -c SHA256SUMS.txt` on Linux. Each listed file should print `OK`. The following Bash commands start in that same directory and use the archived event-feature table and two suites of evaluation records. Run them in a working copy because the analysis scripts write their output tables and figures to the report directory. [Checksum manifest](SHA256SUMS.txt)

```bash
cd 'RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习'
python3.10 -m venv .analysis-env
source .analysis-env/bin/activate
python -m pip install numpy==2.2.6 pandas==2.3.3 matplotlib==3.10.6
python audit_results.py
python plot_figures.py
python plot_motion.py
python plot_paired_response.py
```

The CPU check used Python 3.10.18. To rerun the additional statistical analyses in `课程难度分析_7YTlRK/analyze.py` and `sensitivity.py`, also install `scipy==1.15.3 scikit-learn==1.7.1 threadpoolctl==3.5.0` in this CPU environment.

The audit checks that both archived jobs exited successfully, each method logged 2,000 PPO iterations and the nine methods used the same command bank for the common test. It writes 1,031 records with distinct result IDs to `result_values.csv`. The three plotting programs together produce all five figure PDFs. To redraw only the angle-change and paired-response figures from their published plotting tables, run `python plot_motion.py --from-csv` and `python plot_paired_response.py --from-csv`. To typeset the standalone English report after inspecting or redrawing the figures, run the following from the same report directory with TeX Live and latexmk installed.

```bash
cd HOMIE_TeX
latexmk -pdf curriculum_section.tex
```

## Re-run the nine policies on a GPU

1. **CCI or equivalent Linux x86-64 terminal.** Extract the archive onto persistent storage. Start in the extracted directory and run the following. The printed absolute directory is the working directory to use in the ACP startup commands.

   ```bash
   cd RL/RL_FinalProject/Codes/homie
   mkdir -p packages
   pwd
   ```

2. **Place the two external installers in that directory's `packages/` subdirectory.** Obtain the Linux Preview 4 archive from NVIDIA and the Linux x86-64 Miniforge installer. The install script recognizes `IsaacGym_Preview_4_Package.tar`, `IsaacGym_Preview_4_Package.tar.gz` or `isaacgym_preview4.tar.gz`; retain the downloaded name if it matches one of these. The required Miniforge filename is `Miniforge3-Linux-x86_64.sh`. These two installers are external prerequisites. [NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym) · [Miniforge releases](https://github.com/conda-forge/miniforge/releases)

3. **Install once on the mounted filesystem.** Run the following from the `homie` directory on Linux. The script creates `runtime/py38-cu118-v1/`, checks system libraries and installs the pinned training dependencies. Allow access to the configured package repositories. Use the same absolute mount path for installation and training. [Installer](RL/RL_FinalProject/Codes/homie/scripts/install_env.sh) · [Python package constraints](RL/RL_FinalProject/Codes/homie/scripts/constraints.txt)

   ```bash
   bash scripts/install_env.sh
   ```

4. **ACP job with one NVIDIA GPU.** Set the working directory to the absolute `homie` path from step 1, or add `cd '/your/absolute/path/to/homie'` using that path as the first line of the job. Run the device check and small tests before scheduling the full budgets. Look for `GPU_PHYSICS_PASS` in the device check. Each small suite uses 64 parallel environments and six PPO updates per method. Each of the two logs should end in `ACL_SUITE_PASS` and the corresponding `exit-code.txt` should contain `0`.

   ```bash
   set -e
   bash scripts/run_acp.sh check
   bash acl_v1/run.sh smoke all 1
   bash acl_v2/run.sh smoke with_fixed 1
   ```

5. **ACP full training and evaluation.** From the same `homie` directory, this single startup block runs the native baseline, LP, ALP and F in the first suite, then `uniform5`, `joint_fixed`, `joint_lp`, `joint_alp` and `joint_f` in the second. The `with_fixed` argument includes the fixed joint-distribution control. [Suite 1 entry point](RL/RL_FinalProject/Codes/homie/acl_v1/run.sh) · [Suite 2 entry point](RL/RL_FinalProject/Codes/homie/acl_v2/run.sh)

   ```bash
   set -e
   bash acl_v1/run.sh full all 1
   bash acl_v2/run.sh full with_fixed 1
   ```

Each policy receives 4,096 environments × 50 control steps × 2,000 PPO updates = **409.6 million training transitions**. Frozen-policy evaluation runs separately. For each suite, `ACL_OUTPUT` prints a newly created `runs/acl_v{1,2}_full_s1.*` directory. Check its `console.log` for `ACL_SUITE_PASS` and its `exit-code.txt` for `0`. Each method should have a `target_curve.csv` with 81 measurement nodes (updates 0, 25, …, 2000) and an `old_protocol/` directory with the common final-checkpoint evaluation (seed 42, 1,000 environments). Each full run generates new policy weights, including `model_1999.pt` under the method's training directory.

## Scope and attribution

The two archived suites supply the reported measurements. Redrawing figures and recomputing the ledger reuse those measurements. A new GPU job trains one more policy per selected method and seed. There is one independent training seed per method in the report. The intervals over evaluation command replicas quantify variation in the evaluated commands; variation between independently trained policies requires additional training seeds. Evaluation covers the simulated G1 locomotion controller on level ground. The supplied measurements do not evaluate hardware deployment.

The project uses the HOMIE authors' released G1 environment, robot description and state-estimator/PPO training code. The upper-only and joint schedulers, evaluation adapters, measurements and report analysis are course-project additions. The archive was assembled with AI assistance from the course workspace. The HOMIE code is credited to its upstream authors. [HOMIE paper](https://roboticsproceedings.org/rss21/p070.html) · [OpenHomie repository](https://github.com/InternRobotics/OpenHomie) · [Report bibliography](RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/HOMIE_TeX/curriculum_refs.bib)

Two license descriptions appear in the supplied upstream source. The top-level and HomieRL `LICENSE` files specify **CC BY-NC 4.0**. Both upstream READMEs specify **CC BY-NC-SA 4.0**. Consult the original notices for the component in use. The `legged_gym` and `rsl_rl` subtrees also carry separate license and copyright notices. [OpenHomie LICENSE](RL/RL_FinalProject/Codes/homie/code/OpenHomie-main/LICENSE) · [OpenHomie README](RL/RL_FinalProject/Codes/homie/code/OpenHomie-main/README.md) · [HomieRL LICENSE](RL/RL_FinalProject/Codes/homie/code/OpenHomie-main/HomieRL/LICENSE) · [HomieRL README](RL/RL_FinalProject/Codes/homie/code/OpenHomie-main/HomieRL/README.md) · [legged_gym license](RL/RL_FinalProject/Codes/homie/code/OpenHomie-main/HomieRL/legged_gym/LICENSE) · [rsl_rl license](RL/RL_FinalProject/Codes/homie/code/OpenHomie-main/HomieRL/rsl_rl/LICENSE)
