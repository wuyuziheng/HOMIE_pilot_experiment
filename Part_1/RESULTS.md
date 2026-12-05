# Part I results and figure sources

Part I measures how choosing upper-body motion difficulty and lower-body commands affects the Unitree G1 locomotion policy trained with PPO. The standalone curriculum section numbers its five figures 1–5 and its endpoint table 1. In the integrated final report these are **Figures 2–6 and Table 2**. The integrated Figure 1 is the overview of both parts of the project.

## Experiments behind the comparisons

| Question | Method directories and archived suite | What varied |
|---|---|---|
| How does adaptive upper-body sampling compare with the released HOMIE schedule? | `v1/{homie,lp,alp,f}` in `acl_v1_full_s1.7YTlRK` | HOMIE used its native global upper-body curriculum. LP, ALP and F selected among five upper sampler settings, ρ = 0, 0.25, 0.5, 0.75 and 1. The setting controls the distribution from which joint targets are drawn. The lower sampler remained native. |
| Does sampling the same five settings uniformly explain the difference? | `v2/uniform5` in `acl_v2_full_s1.mzffPV` | Each upper setting has probability 0.2, with native lower commands. Although collected in v2, this is the fixed control for the upper-only comparison. |
| How does changing the joint distribution affect tracking? | `v2/{joint_fixed,joint_lp,joint_alp,joint_f}` in the same v2 suite | The 25 cells cross the five upper settings with stand, shallow squat, deep squat, slow walk and fast walk. Their initial lower probabilities are 1/6, 1/6, 1/6, 1/4 and 1/4. Each lower probability is multiplied by 0.2 for each upper level. `joint_fixed` keeps this mixture. |

For the adaptive teachers, frozen evaluations every 25 updates provide a score and a non-timeout failure rate for each cell. LP uses the signed change of the exponentially smoothed score. ALP takes its absolute value. F uses the current failure rate. These statistics determine the next sampling probabilities. Each policy used training seed 1 and collected 4,096 environments × 50 control steps × 2,000 PPO updates = **409.6 million training transitions**. [Upper-only teacher](RL/RL_FinalProject/Codes/homie/acl_v1/curriculum.py) · [Joint teacher](RL/RL_FinalProject/Codes/homie/acl_v2/curriculum.py) · [Joint command sampling](RL/RL_FinalProject/Codes/homie/acl_v2/joint_commands.py)

## Trace each reported result

Paths below start at the extracted ZIP root. **D** denotes the [two suites of archived training and evaluation records](RL/学习辅助/HOMIE课程采样测试/联合课程结果_JumR1BGt/输入/), **M** the [motion-event analysis](RL/学习辅助/HOMIE课程采样测试/课程难度分析_7YTlRK/), and **R** the [report analysis directory](RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/). Each figure links to the exact table of plotted values under `R/figure_data/`. The plotting scripts write PDFs under `R/HOMIE_TeX/figures/`. The integrated manuscript uses the same five plot stems prefixed by `part1_`.

| Standalone / integrated | Analysis script | Inputs and operation | Plotted values / output |
|---|---|---|---|
| Fig. 1 / Fig. 2 · training and common test | [plot_figures.py][plots] | Read each suite’s `D/v*/console.log` for update-level `Mean reward` and use a 25-update trailing mean. Read `D/v*/<method>/target_curve.csv` for unsmoothed common-bank score and height error at updates 0, 25, …, 2000. The bank fixes ρ = 1 and reuses 32 lower-command replicas. | [19,458 points][learning] → `learning_curves.pdf` |
| Table 1 / Table 2 · nine final policies | [audit_results.py][audit] | Read each method’s `old_protocol/{per_environment.csv,protocol.json}`. Average the 1,000 first-episode records for `model_1999.pt`, evaluation seed 42, up to 20 s. Reconcile against the suite’s `final_comparison.csv`. The return column uses the final 25 logged update means. The mean common score uses trapezoidal integration of all 81 common-bank scores divided by 2,000 updates. | [Ledger][ledger], filter `result_id` by `E2.` |
| Fig. 2 / Fig. 3 · response to a target switch | [plot_motion.py][motionplot] | From `M/event_features.pkl.gz`, select native HOMIE, ρ = 1, updates 100 and 2000. Retain switches with known slope history, no flagged pushes or lower-command changes in the checked window, and uncensored one-second outcomes. Bin by RMS planned joint displacement (degrees) and RMS change in commanded angular velocity (degrees/s). Count eligible switches and non-timeout failures, and average the event-level planar errors in each bin. | [32 bins][motion] → `motion_boundaries.pdf` |
| Fig. 3 / Fig. 4 · paired response to ρ | [plot_paired_response.py][pairplot] | Read `M/paired_rho.csv` and `M/rho_interaction.csv`. Pair ρ = 0 and 1 within the same v1 policy, update, segment and command replica and verify matching lower commands. Use updates 500, 600, …, 2000. Deep means at least 0.35 m commanded drop and fast means at least 0.8 m/s planar command speed. [sensitivity.py][sensitivity] estimates the within-class changes and between-class contrasts. | [Six estimates and intervals][paired] → `paired_response.pdf` |
| Fig. 4 / Fig. 5 · sampling decisions | [plot_figures.py][plots] | Read `D/v2/{joint_lp,joint_alp,joint_f}/curriculum.csv`, field `next_probability`. Each time column gives probabilities over 25 cells for the next 25 updates. There are 80 applied decisions per method at updates 0 through 1975. For realized draws, compare each decision with `draws_since_probe` at the next probe. | [6,000 probabilities][sampling] → `sampling.pdf` |
| Fig. 5 / Fig. 6 · late command-specific errors | [plot_figures.py][plots] | Use `D/v2/<method>/curriculum.csv` for all five v2 policies. At each fixed class and ρ, give equal weight to 21 evaluations from 1500 to 2000, each with 32 replicas and a 20 s limit. Plot height error for squats and planar error for walks. The plotted grid omits stand. | [100 class-level means][response] → `task_response.pdf` |

## Reading the metrics and uncertainty

* **Reward and score.** Each printed training return averages up to 100 recently completed training episodes under that policy’s current sampling distribution. The fixed-bank score averages bounded forward, lateral, yaw and height tracking rewards at each live step and divides their sum by the full 1,000-step horizon. Remaining steps contribute zero after termination.
* **Physical errors.** The planar tracking error is the Euclidean norm of the difference between commanded and measured body-frame planar velocity (m/s). Yaw and height use mean absolute error. Height is measured relative to the lower foot with the ankle-to-sole offset. Within each evaluation episode, average over observed steps and then weight replicas equally. For the paired figure, squat height uses a segment of up to 51 steps and walk velocity uses the first 50. Convert recorded metres to centimetres for height displays. The independent endpoint table counts `terminated_within_window` as defined by its protocol. Feedback-probe failure uses a non-timeout termination.
* **Interpretation.** In the paired figure the deep-minus-shallow difference in error increments is **+1.06 cm** (95% interval +0.31 to +2.03). The fast-minus-slow difference is **+0.0394 m/s** (−0.0115 to +0.0919). These intervals resample 32 command-replica IDs 1,200 times, using shared weights for the two groups. The walking interval includes zero. The four v1 policies contribute repeated observations, each from one training seed. Neither interval estimates between-seed variation. The plotted switch statistics also depend on which states each policy visited.

## Recalculate and verify

Run the following commands in a writable extracted copy, starting at the package root. Python with NumPy, pandas and Matplotlib is sufficient for these four commands on CPU.

```sh
cd "RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习"
python audit_results.py
python plot_figures.py
python plot_motion.py
python plot_paired_response.py
```

The audit checks the suite completion markers and transition counts, copies the recorded checkpoint SHA-256 from each terminal protocol, recomputes terminal metrics and paired contrasts, and writes `result_values.csv`. Each row identifies the source file, fields, selection, statistic and unit. The prefixes identify protocols and budgets (E1), endpoints (E2), training and common-test curves (E3), sampling probabilities, draws and occupancy (E4), conditional error and failure (E5), and target-switch outcomes (E6). For a numerical check, `E2.homie.height_error` is approximately 0.03170 m, reported as 3.17 cm. The paired figure table has four within-class increments and two between-class contrasts. In `sampling.csv`, sum `value` over the 25 rows sharing `method` and `block_start_update` to obtain 100 percent. The event-table analysis can be repeated from the retained event features. Re-extracting those features from the original per-joint trajectories requires the v1 raw run archive, which is outside this package.

[plots]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/plot_figures.py
[audit]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/audit_results.py
[motionplot]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/plot_motion.py
[pairplot]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/plot_paired_response.py
[sensitivity]: RL/学习辅助/HOMIE课程采样测试/课程难度分析_7YTlRK/sensitivity.py
[ledger]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/result_values.csv
[learning]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/figure_data/learning_curves.csv
[motion]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/figure_data/motion_boundaries.csv
[paired]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/figure_data/paired_response.csv
[sampling]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/figure_data/sampling.csv
[response]: RL/学习辅助/HOMIE课程采样测试/项目报告_课程学习/figure_data/task_response.csv
