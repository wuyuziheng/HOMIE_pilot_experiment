"""Compare six equal-budget trajectories on the fixed development and paired test sets."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from itertools import groupby
from pathlib import Path

from worker import BASELINE, DEV_SEED, END, INTERVAL, METHODS, REQUIRED, ROOT, TEST_SEED, evaluate_checkpoint, promotion

REPO = ROOT.parents[1]
EXPORT = Path('/mnt/data')
SOURCES = {'mixed': BASELINE, 'course': ROOT}
CASES = {'straight': '直行', 'gentle_turn': '缓弯', 'reverse_turn': '反向转向',
         'stop_restart': '急停再起步', 'turn_stop_restart': '转弯中急停',
         'pivot_stop_restart': '急停同时保持转向'}
RECORDED = ((0, 'straight'), (1, 'reverse_turn'), (2, 'stop_restart'), (4, 'pivot_stop_restart'))
NSTEP = 96 * 32


def read(path):
    return json.loads(path.read_text())


def points():
    return [0, 80, *range(INTERVAL, END + 1, INTERVAL)]


def trial_inputs(rows):
    fields = ('env', 'case', 'offset_x', 'offset_y', 'commanded_total_m',
              'turn1_cmd_rad', 'turn2_cmd_rad', 'pivot_cmd_rad')
    return [tuple(row.get(k, '') for k in fields) for row in rows]


def collect(final, verify_trials=False):
    curves = {}
    reference = None
    for it in points():
        paths = {(name, m): src/'dev'/m/str(it)/'summary.json'
                 for name, src in SOURCES.items() for m in METHODS}
        if not all(path.is_file() for path in paths.values()):
            if final:
                raise RuntimeError(f'Missing common evaluation at {it}')
            break
        for (name, m), path in paths.items():
            result = read(path)
            groups = result['groups']
            assert result['seed'] == DEV_SEED and set(groups) == set(CASES)
            assert all(g['n'] == 16 for g in groups.values())
            counts = {k: groups[k]['success'] for k in CASES}
            row = dict(training=name, method=m, iteration=it, steps=it*NSTEP,
                       total=sum(counts.values()), gait=groups['straight']['gait_pass'], **counts)
            row['turn_stop_min'] = min(row['reverse_turn'], row['stop_restart'])
            if final or verify_trials:
                model = SOURCES[name]/m/f'model_{it:06d}.pt'
                assert result['sha256'] == hashlib.sha256(model.read_bytes()).hexdigest()
                with path.with_name('episodes.csv').open() as file:
                    trials = list(csv.DictReader(file))
                inputs = trial_inputs(trials)
                if reference is None:
                    reference = inputs
                    assert [int(r['env']) for r in trials] == list(range(96))
                assert inputs == reference
                for case in CASES:
                    subset = [r for r in trials if r['case'] == case]
                    assert len(subset) == 16 and sum(r['success'] == 'True' for r in subset) == counts[case]
                assert sum(r.get('gait_pass') == 'True' for r in trials) == groups['straight']['gait_pass']
                first = [r for r in trials if float(r['duration']) == .02]
                row['first_step_hand_tray'] = sum('True' in (r['left_hand_tray'], r['right_hand_tray']) for r in first)
                row['first_step_both_hands_tray'] = sum(r['left_hand_tray'] == r['right_hand_tray'] == 'True' for r in first)
            curves.setdefault((name, m), []).append(row)
    return curves


def qualifying_step(curve, consecutive=3):
    stream = [r for r in curve if r['iteration'] >= INTERVAL]
    hits = [min(r['reverse_turn'], r['stop_restart']) >= REQUIRED for r in stream]
    first = next((i for i in range(consecutive-1, len(hits))
                  if all(hits[i-consecutive+1:i+1])), None)
    return None if first is None else stream[first]['steps']


def retention(curve, start):
    if start is None:
        return '—'
    tail = [r for r in curve if r['steps'] >= start]
    hits = sum(min(r['reverse_turn'], r['stop_restart']) >= REQUIRED for r in tail)
    return f'{hits}/{len(tail)}'


def recheck_previous_stage(method, gate, iteration):
    """Replay the exact promotion trials with a later checkpoint of the same learner."""
    decision = read(ROOT/'decisions'/method/f'after_{gate}.json')
    stage = decision['trained_stage']
    assert decision['stage'] == stage + 1 and gate < iteration <= END
    original = ROOT/'promotion'/method/str(gate)
    original_meta = read(original/'summary.json')
    assert original_meta['seed'] == decision['trial_seed']
    assert promotion(stage, original_meta) == decision['counts']
    dest = ROOT/'retention'/method/str(gate)/str(iteration)
    model = ROOT/method/f'model_{iteration:06d}.pt'
    result = evaluate_checkpoint(model, dest, 'dev', original_meta['seed'], stage)
    with (original/'episodes.csv').open() as a, (dest/'episodes.csv').open() as b:
        before = trial_inputs(csv.DictReader(a))
        after = trial_inputs(csv.DictReader(b))
    assert len(before) == 96 and before == after
    return promotion(stage, result)


def stop_breakdown(folder):
    with (folder/'episodes.csv').open() as file:
        stops = [r for r in csv.DictReader(file) if r['case'] == 'stop_restart']
    assert len(stops) == 16
    limits = {'pre_stop_gain': (.8, math.inf), 'stop_latency': (0, .8), 'stop_rms': (0, .08),
              'stop_displacement': (0, .22), 'restart_gain': (.8, math.inf)}
    motion = sum(all(r.get(k) and lo <= float(r[k]) <= hi for k, (lo, hi) in limits.items()) for r in stops)
    centered = sum(float(r['ball_rmse']) < .09 for r in stops)
    return f"{sum(r['success'] == 'True' for r in stops)} / {motion} / {centered}"


def braking_exposure(path, end=END):
    """Count executed zero-speed commands within each third of the fixed budget."""
    windows = []
    last_stop = 0
    with path.open() as file:
        for it in range(1, end+1):
            row = json.loads(next(file))
            assert row['iteration'] == it
            if (it-1) % (END//3) == 0:
                windows.append([0, 0, 0])
            stop, pivot = [row[k]*NSTEP for k in ('stop_fraction', 'pivot_fraction')]
            assert 0 <= pivot <= stop <= NSTEP
            assert all(abs(v-round(v)) < .01 for v in (stop, pivot))
            windows[-1][0] += round(stop)
            windows[-1][1] += round(pivot)
            windows[-1][2] += NSTEP
            if stop > 0:
                last_stop = it
    return windows, last_stop


def export_curves(curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    csv_tmp = ROOT/'development.csv.tmp'
    with csv_tmp.open('w') as file:
        rows = [r for curve in curves.values() for r in curve]
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    csv_tmp.replace(ROOT/'development.csv')
    from matplotlib.font_manager import FontProperties
    face = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig, panels = plt.subplots(3, 4, figsize=(14, 7.5), sharex=True, sharey=True)
    for col, (key, title) in enumerate([('gait', '严格直行'), ('reverse_turn', '反向转向'),
                                        ('stop_restart', '急停再起步'), ('turn_stop_min', '转向与急停两者的较低通过率')]):
        for ax, m in zip(panels[:, col], METHODS):
            for name, color in [('mixed', '#a35700'), ('course', '#007372')]:
                curve = curves[name, m]
                ax.plot([r['steps']/1e6 for r in curve], [r[key]*100/16 for r in curve],
                        color=color, lw=1.2, label='课程训练' if name=='course' else '混合训练')
                if key == 'turn_stop_min':
                    hits = [r for r in curve if r['iteration'] >= INTERVAL and r[key] >= REQUIRED]
                    ax.scatter([r['steps']/1e6 for r in hits], [r[key]*100/16 for r in hits],
                               s=14, color=color, zorder=3)
                    confirmation = qualifying_step(curve)
                    if confirmation is not None:
                        match = next(r for r in hits if r['steps'] == confirmation)
                        ax.scatter(confirmation/1e6, match[key]*100/16, s=90, marker='*',
                                   color=color, edgecolors='#252525', linewidths=.5, zorder=4)
            ax.axhline(100*REQUIRED/16, ls=':', lw=.8, c='#777777')
            ax.set_ylim(-4, 104)
            if m == 'B':
                ax.set_title(title, fontproperties=face)
            if col == 0:
                ax.set_ylabel(f'{m}    通过率（%）', fontproperties=face)
            if m == 'F':
                ax.set_xlabel('环境控制步（百万）', fontproperties=face)
    panels[0, 0].legend(prop=face)
    fig.text(.055,.014,'横虚线为 13/16。右列圆点表示同一检查点两项均达标，星号表示首次连续三次达标的确认点。',fontproperties=face)
    fig.tight_layout(rect=(0,.045,1,1))
    png_tmp = ROOT/'development.png.tmp'
    fig.savefig(png_tmp, format='png', dpi=150)
    png_tmp.replace(ROOT/'development.png')
    plt.close(fig)
    EXPORT.mkdir(parents=True, exist_ok=True)
    for ext in ('csv', 'png'):
        target = EXPORT/f'g1-bdf-course-curves.{ext}'
        tmp = target.with_suffix(target.suffix+'.tmp')
        shutil.copy2(ROOT/f'development.{ext}', tmp)
        tmp.replace(target)


def audit(m, end=END):
    import torch
    assert 0 < end <= END and end % INTERVAL == 0
    initial = []
    fixed_config = None
    trained_stages = {}
    for name, src in SOURCES.items():
        run = src/m
        cfg = read(run/'config.json')
        assert cfg['seed'] == 1621 and cfg['lr'] == .00025 and cfg['initial'] is None
        assert cfg['initialization'] == 'random' and cfg['num_envs'] * cfg['horizon'] == NSTEP
        assert cfg['method'] == m and cfg['bimanual'] and cfg['alternating'] and cfg['paired_training']
        assert bool(cfg.get('command_curriculum')) == (name == 'course')
        # max_iterations is the first live budget boundary. The log below checks the actual budget.
        shared = {k:v for k,v in cfg.items() if k not in ('command_curriculum', 'max_iterations')}
        if fixed_config is None:
            fixed_config = shared
        assert shared == fixed_config
        zero = torch.load(run/'model_000000.pt', map_location='cpu')
        assert zero['iteration'] == 0 and 'optimizers' not in zero
        initial.append(zero['policies'])
        ckpt = torch.load(run/f'model_{end:06d}.pt', map_location='cpu')
        assert ckpt['iteration'] == end and ckpt['optimizers']
        for opt in ckpt['optimizers']:
            assert opt['state'] and all(int(v['step']) == end*24 for v in opt['state'].values())
        with (run/'iterations.jsonl').open() as file:
            for it in range(1, end+1):
                row = json.loads(next(file))
                assert row['iteration'] == it and row['steps'] == it*NSTEP
                if name == 'course':
                    stage = row['curriculum_stage']
                    boundary = ((it - 1)//INTERVAL + 1)*INTERVAL
                    assert trained_stages.setdefault(boundary, stage) == stage
                    assert stage > 0 or row['stop_fraction'] == 0
                    assert stage >= 4 or row['pivot_fraction'] == 0
            if name == 'course' and end == END:
                assert not file.read().strip()
    assert len(initial[0]) == len(initial[1])
    for a, b in zip(*initial):
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    stage = streak = 0
    for it in range(INTERVAL, end+1, INTERVAL):
        result = read(ROOT/'promotion'/m/str(it)/'summary.json')
        d = read(ROOT/'decisions'/m/f'after_{it}.json')
        counts = promotion(stage, result)
        assert result['seed'] == d['trial_seed'] == 702001+it//INTERVAL
        assert trained_stages[it] == d['trained_stage'] == stage and d['counts'] == counts
        streak = streak+1 if min(counts.values()) >= REQUIRED else 0
        assert streak == d['streak']
        if stage < 6 and streak >= 3:
            stage += 1
            streak = 0
        assert (stage, streak) == (d['stage'], d['next_streak'])
    return stage


def independent():
    tests = {}
    reference = None
    for name, src in SOURCES.items():
        phase = 'test' if name == 'course' else 'mixed_test'
        for m in METHODS:
            folder = ROOT/phase/m/str(END)
            meta = read(folder/'summary.json')
            model = src/m/f'model_{END:06d}.pt'
            assert meta['seed'] == TEST_SEED and meta['sha256'] == hashlib.sha256(model.read_bytes()).hexdigest()
            with (folder/'episodes.csv').open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 288 and set(meta['groups']) == set(CASES)
            for case, group in meta['groups'].items():
                subset = [r for r in rows if r['case'] == case]
                assert len(subset) == group['n'] == 48
                metrics = ['success', 'fall', 'drop', 'left_hand_tray', 'right_hand_tray',
                           'left_hand_ball', 'right_hand_ball']
                if case == 'straight':
                    metrics.append('gait_pass')
                for metric in metrics:
                    assert sum(r[metric] == 'True' for r in subset) == group[metric]
            signature = trial_inputs(rows)
            assert [int(r['env']) for r in rows] == list(range(288))
            if reference is None:
                reference = signature
            assert reference == signature
            tests[name, m] = rows
    return tests


def stack_replays(ff, files, clip, frame_count):
    inputs = [arg for path in files for arg in ('-threads', '2', '-i', str(path))]
    graph = ';'.join(f'[{i}:v]crop=800:576:0:0,scale=576:416[v{i}]' for i in range(3))
    pending = clip.with_suffix('.tmp.mp4')
    subprocess.run([ff, '-v', 'error', '-y', *inputs, '-filter_complex_threads', '2',
                    '-filter_complex', graph+';[v0][v1][v2]hstack=inputs=3', '-threads', '3',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(pending)], check=True)
    decoded = subprocess.run([ff, '-v', 'error', '-xerror', '-i', str(pending), '-f', 'framemd5', '-'],
                             check=True, stdout=subprocess.PIPE).stdout
    assert sum(line.startswith(b'0,') for line in decoded.splitlines()) == frame_count
    pending.replace(clip)


def videos():
    from concurrent.futures import ThreadPoolExecutor
    basepy = '/afs/L202500118/wangjt/software/miniconda3/bin/python'
    ff = '/afs/L202500118/wangjt/software/miniconda3/envs/otno/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2'
    clips = []
    for env, scene in RECORDED:
        def render(m):
            folder = ROOT/'test'/m/str(END)
            with (folder/'episodes.csv').open() as f:
                episode = list(csv.DictReader(f))[env]
            assert episode['case'] == scene
            path = folder/f'{scene}.mp4'
            subprocess.run([basepy, str(REPO/'results/10_natural_gait/replay/render.py'), str(folder),
                            str(env), str(path), m+' 课程训练'], cwd=REPO, check=True,
                           env=dict(os.environ, OPENBLAS_NUM_THREADS='1', VTK_SMP_MAX_THREADS='2'))
            return path, (round(float(episode['duration']) / .02) + 1) // 2
        with ThreadPoolExecutor(3) as pool:
            files, durations = zip(*pool.map(render, METHODS))
        clip = REPO/'demo'/f'g1-bdf-course-{scene}.mp4'
        stack_replays(ff, files, clip, max(durations))
        target = EXPORT/clip.name
        tmp = target.with_suffix('.tmp.mp4')
        shutil.copy2(clip, tmp)
        tmp.replace(target)
        clips.append((CASES[scene], clip))
    return clips


def replay_result(row):
    scene = row['case']
    passed = row['gait_pass'] if scene == 'straight' else row['success']
    verdict = '通过' if passed == 'True' else '未通过'
    if row['survived'] != 'True':
        return f"{verdict}，{float(row['duration']):.2f} 秒提前终止"
    if scene == 'straight':
        step = row.get('footprint')
        return verdict + (f'，足印间距 {100*float(step):.1f} cm' if step else '，足印间距不可测')
    if scene == 'reverse_turn':
        angles = [math.degrees(float(row[f'turn{i}_actual_rad'])) for i in (1, 2)]
        return f'{verdict}，实转 {angles[0]:+.1f}°、{angles[1]:+.1f}°'
    latency = row.get('stop_latency')
    stop = f'{float(latency):.2f} 秒稳住' if latency else '停车窗口内未稳住'
    return f"{verdict}，{stop}，最大位移 {100*float(row['stop_displacement']):.1f} cm"


def write_paired_test_scalars(tests):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.record_writer import RecordWriter

    for (name, m), rows in tests.items():
        values = {'all': sum(r['success'] == 'True' for r in rows) / len(rows)}
        for case in CASES:
            subset = [r for r in rows if r['case'] == case]
            values[case] = sum(r['success'] == 'True' for r in subset) / len(subset)
        straight = [r for r in rows if r['case'] == 'straight']
        values['strict_gait'] = sum(r['gait_pass'] == 'True' for r in straight) / len(straight)
        summary = Summary(value=[Summary.Value(tag='paired_test/pass_pct/'+k, simple_value=100*v)
                                 for k,v in values.items()])
        stamp = int((ROOT/m/'finished.json').stat().st_mtime)
        path = SOURCES[name]/'tensorboard'/m/f'events.out.tfevents.{stamp}.paired_test'
        pending = path.with_name('.paired_test.tmp')
        with pending.open('wb') as f:
            writer = RecordWriter(f)
            writer.write(Event(wall_time=time.time(), file_version='brain.Event:2').SerializeToString())
            writer.write(Event(wall_time=time.time(), step=END*NSTEP, summary=summary).SerializeToString())
        pending.replace(path)


def bundle_tensorboard(live=False):
    target = EXPORT/'g1-bdf-paired-tensorboard.zip'
    snapshots = {'mixed': EXPORT/'g1-bdf-tensorboard.zip', 'course': EXPORT/'g1-bdf-curriculum-tensorboard.zip'}
    if live and not all(p.is_file() for p in snapshots.values()):
        return
    pending = target.with_suffix('.live.tmp' if live else '.tmp')
    with zipfile.ZipFile(pending, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, src in SOURCES.items():
            archive.write(src/'protocol.md', f'{name}-protocol.md')
            if live:
                with zipfile.ZipFile(snapshots[name]) as run:
                    for entry in run.namelist():
                        if entry.startswith('tensorboard/'):
                            dest = 'tensorboard/'+name+'/'+entry[len('tensorboard/'):]
                            with run.open(entry) as inp, archive.open(dest,'w') as out:
                                shutil.copyfileobj(inp, out)
                continue
            for path in sorted((src/'tensorboard').glob('*/events.out.tfevents.*')):
                archive.write(path, 'tensorboard/'+name+'/'+str(path.relative_to(src/'tensorboard')))
    with zipfile.ZipFile(pending) as archive:
        assert archive.testzip() is None
    pending.replace(target)


def report(curves, stages, tests, clips):
    sys.path.insert(0, str(ROOT.parent/'13_bdf'))
    from summarize import aggregate
    counts = {k: aggregate(v) for k, v in tests.items()}
    def table(title, headers, rows):
        return ['', '## '+title, '', '| '+' | '.join(headers)+' |',
                '| '+' | '.join(['---']*len(headers))+' |',
                *['| '+' | '.join(map(str, row))+' |' for row in rows]]
    def label(k):
        return ('课程' if k[0]=='course' else '混合')+' '+k[1]
    deltas = [counts['course', m]['success']-counts['mixed', m]['success'] for m in METHODS]
    best = max(counts['course', m]['success'] for m in METHODS)
    leaders = '、'.join(m for m in METHODS if counts['course', m]['success']==best)
    sizes = '、'.join(f"{m} {sum(read(ROOT/m/'config.json')['params']):,}" for m in METHODS)
    text = ['# G1 端球指令课程与混合训练对照', '',
            f'课程组在独立测试中通过回合最多的是 {leaders}（{best}/288）。同架构改用课程后，B、D、F 的通过数分别变化了 '
            + '、'.join(f'{d:+d}' for d in deltas)+' 个回合。',
            '', f'G1 的两掌与托盘刚性连接，球在盘面上自由滚动。每组从随机权重训练 {END*NSTEP:,} 个环境控制步，训练种子 1621，固定学习率 0.00025。'
            'B 使用单策略 PPO，D 使用双策略 IPPO，F 使用双策略 MAPPO。'
            'D 和 F 的上下身动作网络及初始动作权重逐项相同。D 的两个价值网络分别只看相应身体部位的观测，F 的两个价值网络均使用全局状态。'
            '双策略在同一个控制步分别输出上下身动作，共用这一步的环境轨迹和奖励。三组使用同一奖励函数，每种设置只训练一次。'
            f'包含动作策略、探索标准差与价值网络在内，各组训练参数量分别为 {sizes}。',
            '', '旧混合训练曾在 56,770,560 步从检查点恢复。策略、Adam 与探索噪声随机状态得到保留，物理状态和指令流重新初始化。跨课程差异的解释受这次中断及单训练种子的限制。']
    rows = []
    for k, curve in curves.items():
        last = curve[-8:]
        regular = [r for r in curve if r['iteration'] >= INTERVAL]
        first = qualifying_step(curve, consecutive=1)
        start = qualifying_step(curve)
        rows.append([label(k), '未达到' if first is None else f'{first:,}', retention(curve, INTERVAL*NSTEP),
                     '未达到' if start is None else f'{start:,}', retention(curve, start),
                     f"{statistics.mean(r['total']/96 for r in regular):.1%}",
                     f"{statistics.mean(r['total']/96 for r in last):.1%}",
                     f"{sum(r['first_step_hand_tray'] == 96 for r in regular)}/{len(regular)}",
                     stages[k[1]] if k[0]=='course' else '—'])
    text += table('最终难度开发集的学习速度与保持情况',
                  ['训练', '首次两项同时达标的步数', '两项同时达标点 / 总点', '首次连续三次达标时的步数', '此后达标点 / 总点（含确认点）', '全程各定期验证点平均通过率', '末八点平均完整通过率', '96 个回合全部在首步触发手盘干涉的点 / 总点', '预算结束后的课程阶段'], rows)
    text += ['', '每 737,280 步评估一次。反向转向与急停各至少通过 13/16 才算该点评估达标。稳定达标步数取首次连续三次达标的第三个检查点。']
    entries = {m: {} for m in METHODS}
    retests = []
    old_stops = []
    skill_labels = dict(CASES, straight_gait='严格直行')
    for m in METHODS:
        for it in range(INTERVAL, END, INTERVAL):
            decision = read(ROOT/'decisions'/m/f'after_{it}.json')
            if decision['stage'] > decision['trained_stage']:
                entries[m][decision['stage']] = f'{it*NSTEP:,}'
                before = decision['counts']
                review = it + 3*INTERVAL
                later = recheck_previous_stage(m, it, review) if review <= END else None
                last = recheck_previous_stage(m, it, END) if review != END else later
                retests.append([m, f"{decision['trained_stage']} → {decision['stage']}",
                                ' / '.join(skill_labels[k] for k in before),
                                ' / '.join(str(v) for v in before.values()),
                                '—' if later is None else ' / '.join(str(later[k]) for k in before),
                                ' / '.join(str(last[k]) for k in before)])
                if 'stop_restart' in before:
                    previous = ROOT/'promotion'/m/str(it)
                    repeats = ROOT/'retention'/m/str(it)
                    old_stops.append([m, it, stop_breakdown(previous),
                                      stop_breakdown(repeats/str(review)) if later is not None else '—',
                                      stop_breakdown(repeats/str(END))])
    lessons = ['缓弯、低速走停走', '加大转向与制动速度', '反向转向、较快走停走',
               '转向与制动组合', '放球半径扩大至 4 厘米', '放球半径扩大至 7.5 厘米']
    text += table('各课程阶段开始时已用的训练步数', ['加入的训练内容', *METHODS],
                  [[lesson, *[entries[m].get(stage, '—') for m in METHODS]]
                   for stage, lesson in enumerate(lessons, start=1)])
    text += ['', '三组都从零步开始直行。每次升阶后从新回合开始抽取该阶段的指令，同时继续复练旧动作。横线表示本次预算内没有在该阶段采样训练。']
    rows = []
    for name, src in SOURCES.items():
        for m in METHODS:
            windows, last_stop = braking_exposure(src/m/'iterations.jsonl')
            rows.append([label((name,m)), *[f'{stop/total:.2%}' for stop, _, total in windows],
                         f'{sum(stop for stop, _, _ in windows):,}',
                         f'{sum(pivot for _, pivot, _ in windows):,}', f'{last_stop:,}'])
    text += table('训练中实际遇到多少制动指令',
                  ['训练', '前 1/3 零速占比', '中 1/3 零速占比', '后 1/3 零速占比',
                   '零速控制步合计', '其中同时要求转向的步数', '最后一次采到零速的轮次'], rows)
    text += ['', '按训练日志中的实际环境控制步计数。每一段的分母均为 56,033,280 步。所有回合从直行开始，提前终止的回合可能来不及执行原计划的制动指令。']
    text += table('学习新动作后复测旧动作',
                  ['方案', '升阶', '旧动作', '升阶时', '再训练 720 轮后', '训练结束时'], retests)
    text += ['', '每项均为原升阶场景 16 个回合的通过数。复测逐回合沿用原来的指令与放球位置，检查同一策略还能否完成曾经通过的动作。各架构的升阶时点和对应场景可能不同。复测结果只用于分析技能保持。']
    text += table('复测旧制动时，刹车与稳球各通过多少回合',
                  ['方案', '升阶轮次', '升阶时', '再训练 720 轮', '训练结束时'], old_stops)
    text += ['', '每格依次列出 16 个回合中完整任务通过数、五项制动条件全部通过数、球心距盘中心的均方根误差低于 9 厘米的回合数。'
             '五项制动条件覆盖刹车前速度、停稳时间、残余速率、最大位移和再起步速度。完整任务还要求带球走完全程并跟踪线速度和角速度。']
    diagnosis = ROOT/'diagnostics/D_20880_21120/comparison.csv'
    with diagnosis.open() as file:
        swaps = list(csv.DictReader(file))
    rows = [[r['model_iteration'], r['trial_iteration'], f"{r['passed']}/{r['episodes']}",
             f"{100*float(r['max_displacement_m_median']):.1f}"] for r in swaps]
    text += table('D 在低速制动验收回落时的交叉复测',
                  ['权重轮次', '使用哪一轮的测试指令与放球位置', '制动通过', '停车最大位移中位数 cm'], rows)
    text += ['', 'D 在第 20,640 和 20,880 轮都通过了全部初级课程验收回合，第 21,120 轮的制动通过数降为零。'
             '随后固定训练权重，交换第 20,880、21,120 轮的测试条件重测。后一个检查点在两批条件下都没能通过制动，'
             '旧检查点更换测试条件后也有部分回合未通过。此项补充诊断使用开发集，结果未参与升阶。']
    rows = []
    for m in METHODS:
        regular = (r for r in curves['course', m] if r['iteration'] >= INTERVAL)
        blocks = groupby(regular, key=lambda r: r['first_step_hand_tray'] == 96)
        longest = max(([r['iteration'] for r in block] for failed, block in blocks if failed),
                      key=len, default=[])
        confirmed = 0
        for it in longest:
            with (ROOT/'promotion'/m/str(it)/'episodes.csv').open() as f:
                batch = list(csv.DictReader(f))
            assert len(batch) == 96
            confirmed += all(float(r['duration']) == .02 and
                             'True' in (r['left_hand_tray'], r['right_hand_tray']) for r in batch)
        rows.append([m, f'{longest[0]:,} 至 {longest[-1]:,}' if longest else '—',
                     len(longest), f'{confirmed}/{len(longest)}' if longest else '—'])
    text += table('起步首步手盘干涉持续了多久',
                  ['课程方案', '最长连续区间（轮）', '连续检查点数', '更换指令与放球位置后同样失败的点'], rows)
    assert sum(g['drop'] for g in read(ROOT/'dev/B/30480/summary.json')['groups'].values()) == 92
    assert next(r for r in curves['course','B'] if r['iteration'] == 30960)['first_step_both_hands_tray'] == 96
    text += ['', '区间内每个固定开发集检查点的全部 96 个回合都在 0.02 秒触发手与盘干涉。最后一列在同轮的升阶评估中逐回合复核。',
             'B 在第 30,480 轮的固定开发集中有 92/96 个回合掉球，第 30,960 轮的 96 个回合全部在第一步触发双侧手盘干涉。']
    rows = []
    poses = set()
    for method, it in [('B',30240), ('B',30960), ('F',19440), ('B',32880), ('D',32880), ('F',32880)]:
        folder = str(it) if method == 'B' else f'{it}_{it}'
        d = read(ROOT/'diagnostics'/f'{method}_first_step'/folder/'first_step.json')
        poses.add(d['initial_pose_sha256'])
        assert d['method'] == method and d['envs'] == 96 and d['hand_tray_before'] == 0
        assert d['hand_tray'] == d['terminated']
        lo, hi = d['upper_clipped_across_three_sigma_range']
        limited = str(lo) if lo == hi else f'{lo}–{hi}'
        rows.append([method, f'{it:,}', f"{d['hand_tray']}/96",
                     f"{d['upper_targets_outside_limits_median']:.0f}/15", f"{d['max_abs_upper_action']:.1f}",
                     f'{limited}/15'])
    assert len(poses) == 1
    text += table('相同初始姿态执行一次策略动作', ['课程方案', '权重轮次', '手盘干涉回合',
                  '上身目标越限的关节数（中位数）', '上身原始动作绝对值最大值',
                  '常见探索幅度下输出仍被截到同一边界的上身关节数'], rows)
    text += ['', '这 96 个开发集回合的初始机器人姿态、球位置逐项相同，起步前都没有手盘接触干涉。'
             '每个策略使用自身完整的权重。原始动作是进入控制器前的策略输出。'
             '第 32,880 轮，B 的 96 个回合都由右腕滚转关节的外壳触盘，F 的左右腕均触盘。D 的 96 个回合均完成了首步。',
             '最后一列使用检查点实际学习到的高斯探索标准差，在每个关节的动作均值上下各取三个标准差。'
             '如果整个区间经过同一控制器的缩放和截断后只得到同一个值，就计入该关节。'
             '第 32,880 轮的这批起步状态中，通常大小的探索扰动已很难改变 B 的双臂指令和 F 的全部上身指令。'
             'B、F 刚开始出现全批首步干涉时，该项计数均为零。']
    probe = ROOT/'diagnostics/F_first_step'
    rows = []
    initial_states = set()
    for lower, upper in ((19200,19200), (19200,19440), (19440,19200), (19440,19440), (22560,22560)):
        d = read(probe/f'{lower}_{upper}'/'first_step.json')
        initial_states.add(d['state_and_observations_sha256'])
        assert d['hand_tray_before'] == 0 and d['terminated'] == d['hand_tray']
        rows.append([lower, upper, f"{d['hand_tray']}/{d['envs']}", f"{d['upper_targets_outside_limits_median']:.0f}/15"])
    assert len(initial_states) == 1
    text += table('F 在起步第一控制步的腕部干涉', ['下身权重轮次', '上身权重轮次', '首步腕盘干涉', '越过物理限位的上身关节目标数（中位数）'], rows)
    last = 19440 - INTERVAL
    for observation in curves['course', 'F']:
        if observation['iteration'] < 19440:
            continue
        if observation['first_step_both_hands_tray'] != 96:
            break
        last = observation['iteration']
    assert last >= 22560
    with (ROOT/'F/iterations.jsonl').open() as file:
        resumed_stop = next((r['iteration'] for r in map(json.loads, file) if r['iteration'] >= 19391 and r['stop_fraction'] > 0), END+1)
    text += ['', f'第 19,440 至 {last:,} 轮的 {1+(last-19440)//INTERVAL} 个连续最终难度开发集检查点，每次 96 个回合都在 0.02 秒触发双侧腕手与托盘干涉。'
             f'第 19,391 至 {resumed_stop-1:,} 轮的训练日志中，零速指令采样占比连续为零。', '',
             '在同样的 96 个初始状态、指令和放球位置上，交换上下身策略的来源，仿真都只推进一步。'
             '换入第 19,440 轮的上身策略后，两种下身搭配均在全部回合触发干涉。表中限位列统计控制器的关节目标。'
             '原始网格与仿真姿态显示腕部外壳进入盘体。[第一步左腕与托盘的剖面](../demo/g1-f-course-first-step-wrist.png)']
    limit_folder = ROOT/'diagnostics/F_joint_limits'
    with (limit_folder/'comparison.csv').open() as file:
        limits = list(csv.DictReader(file))
    text += table('F 的上身逐关节目标限位对照', ['权重轮次', '上身目标', '首步手盘干涉 / 96',
                  '走完 12 秒 / 96', '完整通过 / 96', '严格直行 / 16', '发送目标最大越限 rad'],
                  [[r['iteration'], '原控制器' if r['controller']=='original' else '逐关节硬限位',
                    r['first_step_hand_tray'], r['reached_12s'], r['task_pass'], r['strict_straight_pass'],
                    f"{float(r['max_sent_outside_joint_limit_rad']):.2f}"] for r in limits])
    text += ['', '两组原权重各在同样的 96 个开发集回合中运行两次。只在对照回放中将送给物理引擎的腰部与双臂 15 个位置目标截到各自的硬限位。'
             '第 19,200 轮限位前后，直行足印间距中位数为 11.91、11.90 厘米，步频均为每秒 3.1 步，球偏离盘中心的均方根距离中位数均为 5.66 厘米。'
             '第 19,440 轮两种设置均在第一步触盘。逐关节可执行角度还不足以保障双掌固定时的腕盘净空。'
             '[配对回放结果](../results/17_bdf_curriculum/diagnostics/F_joint_limits/comparison.csv) · '
             '[逐关节限位统计](../results/17_bdf_curriculum/diagnostics/F_joint_limits/joint_rates.csv)']
    rows = []
    for m in METHODS:
        pair = [curves[name, m] for name in ('course', 'mixed')]
        starts = [qualifying_step(curve) for curve in pair]
        common = None if None in starts else max(starts)
        rows.append([m, *[retention(curve, common) for curve in pair]])
    text += table('两种训练在相同步数区间的保持情况',
                  ['架构', '课程达标点 / 总点', '混合达标点 / 总点'],
                  rows)
    text += ['', '对每个架构，从两种训练都已首次连续三次达标的较晚一步开始对比，直到共同预算结束。横线表示在预算内没有可比较的共同达标区间。']
    text += table('同一批独立指令与放球位置上的通过数',
                  ['训练', '合计 / 288', '严格直行 / 48', *CASES.values()],
                  [[label(k), s['success'], s['gait'], *[s['by_case'][c] for c in CASES]] for k, s in counts.items()])
    rows = []
    for k, episodes in tests.items():
        stats = counts[k]
        hand_ball = sum(r['left_hand_ball'] == 'True' or r['right_hand_ball'] == 'True' for r in episodes)
        rows.append([label(k), stats['fall'], stats['drop'], stats['interference'], stats['penetration'], hand_ball])
    text += table('端盘安全情况', ['训练', '跌倒', '掉球', '触发干涉', '手与盘干涉', '手与球干涉'], rows)
    text += ['', '各列为 288 个独立测试回合中触发相应标志的回合数。同一回合可以触发多项。'
             '双掌固定于托盘，手与盘一列按仿真中的几何干涉判定统计，允许 1 毫米容差。']
    rows = []
    for a, b in [*((('course', m), ('mixed', m)) for m in METHODS),
                 (('course','D'), ('course','B')), (('course','F'), ('course','B')), (('course','F'), ('course','D'))]:
        wins = sum(x['success']=='True' and y['success']=='False' for x, y in zip(tests[a], tests[b]))
        losses = sum(y['success']=='True' and x['success']=='False' for x, y in zip(tests[a], tests[b]))
        rows.append([label(a)+' 对 '+label(b), wins, losses, 288-wins-losses, f'{(wins-losses)*100/288:+.1f}'])
    text += table('逐回合配对比较', ['比较', '仅前者通过', '仅后者通过', '相同', '差值（百分点）'], rows)
    rows = []
    for k, s in counts.items():
        heights = [float(r['tray_above_shoulders_fraction']) for r in tests[k]]
        fmt = lambda v, scale: '—' if v is None else f'{v*scale:.2f}'
        rows.append([label(k), s['gait_measured'], fmt(s['footprint'],100), fmt(s['cadence'],1),
                     fmt(s['alternation'],100), f'{statistics.mean(heights):.1%}'])
    text += table('独立测试的步态与端盘姿态', ['训练', '可测步频回合 / 48', '足印间距 cm', '步频 步/秒',
                 '交替率 %', '托盘高于肩部时间占比'], rows)
    text += ['', '步态连续值为可测直行回合的中位数。托盘高于肩部的时间占比按每个回合分别计算后取平均。'
             '三组训练都使用每秒 3.2 步的目标节奏，奖励中的落脚间距目标为前进指令速度除以步频。'
             '例如每秒 0.40 米对应每步 12.5 厘米，每秒 0.60 米对应每步 18.8 厘米。'
             '严格直行验收要求足印间距至少 10 厘米、步频每秒 2.5 至 4.0 步、交替率至少 90%，同时检查带球、速度与走直情况。'
             '这套指标允许低速时步幅较短，视觉自然度还需结合录像判断。']
    rows = []
    for (env, scene), (title, path) in zip(RECORDED, clips):
        trials = [tests['course', m][env] for m in METHODS]
        assert all(r['case'] == scene and int(r['env']) == env for r in trials)
        description = f'[{title}](../demo/{path.name})'
        if scene == 'reverse_turn':
            target = [math.degrees(float(trials[0][f'turn{i}_cmd_rad'])) for i in (1, 2)]
            description += f'（指令 {target[0]:+.1f}°、{target[1]:+.1f}°）'
        rows.append([description, *map(replay_result, trials)])
    text += table('终点评估的固定回合录像', ['场景', *METHODS], rows)
    text += ['', '录像采用预先指定的独立测试回合，画面从左到右为 B、D、F。提前结束的回合停留在终止画面。直行按严格步态验收。', '',
             '训练途中，每段录像中的三组策略也接收相同的开发集指令。可以查看'
             '[第 7,440 轮的两段转角](../demo/g1-bdf-course-007440-reverse-turn.mp4)、'
             '[第 15,120 轮的停车速率与位移](../demo/g1-bdf-course-015120-stop-restart.mp4)，以及'
             '[第 18,240 轮的足印间距和双脚承重时序](../demo/g1-bdf-course-018240-gait.mp4)。', '',
             'D 在第 26,880 轮首次同时通过反向转向和急停门槛。该检查点的开发集回放采用每个场景编号最小的回合。'
             '[同一策略的四个场景](../demo/g1-d-course-026880-maneuvers.mp4) · '
             '[转弯中急停再反向起步的单独画面](../demo/g1-d-course-026880-turn-stop-restart.mp4)', '',
             '第 36,480 轮达到共同预算的三分之二。D 在编号 2 的急停回合用时 1.08 秒停稳，停车段最大位移为 18.2 厘米。'
             '同一回合中 B 和 F 均在第一步触发手与盘干涉。'
             '[第 36,480 轮同一急停指令的三组回放](../demo/g1-bdf-course-036480-stop-restart.mp4)', '',
             '[固定开发集学习曲线](../results/17_bdf_curriculum/development.png) · [逐点数据](../results/17_bdf_curriculum/development.csv)', '',
             'TensorBoard 中的 `dev_joint/consecutive_checks` 显示转向与急停连续达标次数，'
             '`paired_test/pass_pct` 显示相同步数时各方案的独立测试通过率。混合训练日志还包括其原实验在共同预算之后的部分。'
             '本次终点比较统一取 168,099,840 步。[本机 TensorBoard](http://127.0.0.1:6007/#scalars)']
    doc = REPO/'docs/17_BDF指令课程学习对照.md'
    doc.write_text('\n'.join(text)+'\n')
    download = doc.read_text().replace('../demo/', 'sandbox:/mnt/data/')
    for fname in ('comparison', 'joint_rates'):
        download = download.replace(f'../results/17_bdf_curriculum/diagnostics/F_joint_limits/{fname}.csv',
                                    f'sandbox:/mnt/data/g1-f-joint-limits-{fname}.csv')
    for ext in ('csv','png'):
        download = download.replace(f'../results/17_bdf_curriculum/development.{ext}', f'sandbox:/mnt/data/g1-bdf-course-curves.{ext}')
    download += '\n[下载六条训练记录的 TensorBoard 压缩包](sandbox:/mnt/data/g1-bdf-paired-tensorboard.zip)。'
    download += '解压后在该目录运行 `tensorboard --logdir tensorboard`。\n'
    (EXPORT/'g1-bdf-curriculum-report.md').write_text(download)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    if args.wait:
        next_point = INTERVAL
        while not all((ROOT/m/'finished.json').is_file() for m in METHODS):
            if next_point <= END and all((ROOT/'decisions'/m/f'after_{next_point}.json').is_file() for m in METHODS):
                current = collect(False)
                export_curves(current)
                bundle_tensorboard(live=True)
                next_point = current['course', 'B'][-1]['iteration'] + INTERVAL
            time.sleep(45)
        # Run the final audit and exports with the current report implementation.
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve())])
    final = all((ROOT/m/'finished.json').is_file() for m in METHODS)
    curves = collect(final)
    export_curves(curves)
    if final:
        stages = {m: audit(m) for m in METHODS}
        tests = independent()
        report(curves, stages, tests, videos())
        write_paired_test_scalars(tests)
        bundle_tensorboard()
        (ROOT/'finished.json').write_text(json.dumps(dict(iteration=END, steps=END*NSTEP, stages=stages)))
