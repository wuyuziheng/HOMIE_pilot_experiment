"""Rebuild six-scenario curriculum figures and paired inference tables from the archive."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures'
METHODS = ('B', 'D', 'F')
CASES = ('straight', 'gentle_turn', 'reverse_turn', 'stop_restart',
         'turn_stop_restart', 'pivot_stop_restart')
CASE_NAMES = ('恒速直行（严格步态）', '行走中缓转', '行走中反向转向',
              '直行急停再起步', '转弯中急停再起步', '停步转身再起步')
LABELS = {'B': 'B  全身 PPO', 'D': 'D  双策略 IPPO', 'F': 'F  双策略 MAPPO'}
COLORS = {'B': '#49546e', 'D': '#00756c', 'F': '#ba4f25'}
SIGNATURE = ('env', 'case', 'offset_x', 'offset_y', 'commanded_total_m',
             'turn1_cmd_rad', 'turn2_cmd_rad', 'pivot_cmd_rad')


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_rows(path, columns, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def pass_field(case):
    return 'gait_pass' if case == 'straight' else 'success'


def inference(folder_name, iteration):
    folder = ROOT / folder_name
    paired = []
    counts = {case: {} for case in CASES}
    for method in METHODS:
        data = read_rows(folder / method / 'episodes.csv')
        meta = json.loads((folder / method / 'summary.json').read_text())
        weights = ROOT / 'weights' / method / f'model_{iteration:06d}.pt'
        assert meta['sha256'] == hashlib.sha256(weights.read_bytes()).hexdigest()
        assert meta['seed'] == 820117 and meta['wrist_tray_contact'] and meta['limit_carry_targets']
        assert len(data) == 288 and [int(row['env']) for row in data] == list(range(288))
        signatures = [{key: row[key] for key in SIGNATURE} for row in data]
        if not paired:
            paired = [row.copy() for row in signatures]
        for target, signature, sample in zip(paired, signatures, data):
            assert all(target[key] == value for key, value in signature.items())
            target[method] = int(sample[pass_field(sample['case'])] == 'True')
        for case in CASES:
            values = [row[method] for row in paired if row['case'] == case]
            assert len(values) == 48
            counts[case][method] = sum(values)
            assert sum(values) == meta['groups'][case][pass_field(case)]
    write_rows(folder / 'paired_six.csv', [*SIGNATURE, *METHODS], paired)
    summary = [dict(case=case, trials_per_method=48, **counts[case]) for case in CASES]
    summary.append(dict(case='six_scenarios', trials_per_method=288,
                        **{m: sum(values[m] for values in counts.values()) for m in METHODS}))
    write_rows(folder / f'summary_{iteration}.csv', ['case', 'trials_per_method', *METHODS], summary)


def training_curves():
    by_method = {}
    records = []
    for method in METHODS:
        training = ROOT / 'raw_training'
        with (training / method / 'iterations.jsonl').open() as stream:
            logs = [(x['iteration'], x['curriculum_stage'], x['drop_step'], x['stop_fraction'])
                    for x in map(json.loads, stream)]
        x = np.asarray(logs)
        assert np.array_equal(x[:, 0], np.arange(1, len(logs) + 1))
        by_method[method] = x
        checkpoints = sorted((training / 'dev' / method).glob('*/summary.json'),
                             key=lambda path: int(path.parent.name))
        updates = [int(path.parent.name) for path in checkpoints]
        assert updates == [0, 80, *range(240, updates[-1] + 1, 240)]
        for filename, iteration in zip(checkpoints, updates):
            meta = json.loads(filename.read_text())
            assert meta['seed'] == 168091 and set(meta['groups']) == set(CASES)
            assert all(meta['groups'][case]['n'] == 16 for case in CASES)
            passes = {case: meta['groups'][case][pass_field(case)] for case in CASES}
            records.append(dict(method=method, iteration=iteration, steps=iteration * 3072,
                                trained_stage=int(x[iteration-1, 1]) if iteration else 0,
                                trials_per_case=16, **passes, six_scenarios=sum(passes.values()),
                                trials_total=96, source=filename.relative_to(ROOT).as_posix()))
    write_rows(FIG / 'development_six.csv', list(records[0]), records)
    return records, by_method


def format_axis(ax):
    ax.set_xlabel('PPO 更新轮次')
    ax.grid(axis='y', color='#ced6d9', alpha=.65)
    ax.spines[['right', 'top']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#879296')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value:,.0f}'))
    ax.tick_params(labelsize=9)


def finish(fig, title, name):
    fig.suptitle(title, fontsize=15, weight='bold')
    fig.savefig(FIG / (name + '.png'), dpi=160)
    plt.close(fig)


def pass_axis(ax):
    format_axis(ax)
    ax.set_ylim(-.035, 1.04)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))


def scenario_panels(per_method, stop, name):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.9), layout='constrained')
    for ax, case, label in zip(axes.flat, CASES, CASE_NAMES):
        for method, rows in per_method.items():
            selected = [row for row in rows if row['iteration'] <= stop]
            ax.plot([row['iteration'] for row in selected], [row[case] / 16 for row in selected],
                    label=LABELS[method], color=COLORS[method], lw=1.45)
        pass_axis(ax)
        ax.set_title(label, loc='left', fontsize=12)
        ax.set_xticks([0, 2500, 5000, 7500, 10560] if stop == 10560 else [0, 10000, 20000, 30000, 40320])
    axes[0, 0].legend(fontsize=8)
    finish(fig, f'固定开发集各动作通过率 · 截至第 {stop:,} 轮 · 每项 16 回合', name)


def plot(records, training):
    for font in Path('/usr/share/fonts/opentype/noto').glob('NotoSansCJK-*.ttc'):
        font_manager.fontManager.addfont(font)
    candidates = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'Microsoft YaHei', 'SimHei']
    chosen = next((name for name in candidates if name in font_manager.get_font_names()), None)
    if chosen is None:
        raise RuntimeError('Install a Chinese sans-serif font (for example Noto Sans CJK) to render the figures.')
    plt.rcParams['font.family'] = chosen
    per_method = {m: [row for row in records if row['method'] == m] for m in METHODS}
    common = min(rows[-1]['iteration'] for rows in per_method.values())
    scenario_panels(per_method, 10560, 'development_10560')
    scenario_panels(per_method, common, 'development_by_task_long')

    fig, axes = plt.subplots(3, 1, figsize=(11.2, 7.1), sharex=True, layout='constrained')
    for ax, (m, rows) in zip(axes, per_method.items()):
        xs = [row['iteration'] for row in rows]
        ys = [row['six_scenarios'] / 96 for row in rows]
        ax.axvspan(common, max(r[-1]['iteration'] for r in per_method.values()),
                   color='#e4e7e8', alpha=.85, zorder=0)
        ax.plot(xs, ys, color=COLORS[m], lw=1.6)
        for point in (10560, 28800):
            ax.axvline(point, lw=.8, ls=':', color='#747c80')
            ax.scatter(point, ys[xs.index(point)], s=24, color=COLORS[m], zorder=3)
        ax.scatter(xs[-1], ys[-1], s=24, color=COLORS[m], zorder=3, clip_on=False)
        ax.set_title(f'{LABELS[m]}  ·  最后开发集评估 {xs[-1]:,} 轮', loc='left', fontsize=11)
        pass_axis(ax)
        ax.set_ylabel('通过率')
        ax.set_xlabel('')
        ax.set_xticks([0, 5000, 10560, 15000, 20000, 25000, 28800, 35000, common])
    axes[-1].set_xlabel(f'PPO 更新轮次（灰区超过三组共同评估终点 {common:,} 轮）')
    finish(fig, '课程长训的六项联合表现 · 每个检查点 96 回合', 'development_long')

    for early in (True, False):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8), layout='constrained')
        for m, data in training.items():
            x = data[:10560] if early else data
            axes[0].step(x[:, 0], x[:, 1], where='post', color=COLORS[m], label=LABELS[m], lw=1.7)
            # Each point averages up to 240 logged PPO updates. Show the full final partial block.
            blocks = [x[i:i + 240] for i in range(0, len(x), 240)]
            axes[1].plot([block[-1, 0] for block in blocks],
                         [np.mean(block[:, 2 if early else 3]) for block in blocks],
                         color=COLORS[m], label=LABELS[m], lw=1.45)
        for ax in axes:
            format_axis(ax)
        axes[0].set_title('实际训练阶段', loc='left', fontsize=12)
        axes[0].set_yticks([0, 1, 2] if early else [0, 1, 2, 3])
        axes[0].legend(fontsize=8)
        metric = '每环境步掉球率' if early else '零前进速度指令占环境步的比例'
        axes[1].set_title(f'{metric} · 240 轮均值', loc='left', fontsize=12)
        axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=2 if early else 0))
        finish(fig, '前 10,560 轮的实际训练采样' if early else '逐轮训练日志 · 课程进度与制动指令采样',
               'training_10560' if early else 'training_long')


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    inference('inference', 10560)
    inference('later_check', 28800)
    inference('long_check', 40320)
    plot(*training_curves())
