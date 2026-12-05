"""Render the first preassigned episode of each main scenario for all methods."""
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCENES = {0: 'straight', 240: 'gentle_turn', 1: 'reverse_turn',
          2: 'stop_restart', 3: 'turn_stop_restart', 4: 'pivot_stop_restart'}
FF = (os.environ.get('FFMPEG_BIN') or shutil.which('ffmpeg') or
      '/afs/L202500118/wangjt/software/miniconda3/envs/otno/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2')
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', FFMPEG_BIN=FF)

def make_scene(trial, case, scratch):
    sources, descriptions = [], {}
    for method in 'BDF':
        folder = ROOT / 'inference' / method
        with (folder / 'episodes.csv').open() as stream:
            row = list(csv.DictReader(stream))[trial]
        assert row['case'] == case and int(row['env']) == trial
        clip = scratch / f'{method}-{trial}.mp4'
        subprocess.run([sys.executable, str(ROOT/'scripts/render.py'), str(folder), str(trial),
                        str(clip), f'{method} 第 10,560 轮'], cwd=ROOT, check=True, env=ENV)
        sources.extend(['-threads', '2', '-i', str(clip)])
        descriptions[method] = dict(duration=float(row['duration']),
                                   passed=row['gait_pass' if case=='straight' else 'success']=='True')
    # Last-frame hold preserves the visible termination marker when another policy lasts longer.
    graph = []
    for i in range(3):
        graph.extend([f'[{i}:v]split=2[robot{i}][meter{i}]',
                      f'[robot{i}]crop=594:576:0:0[main{i}]',
                      f'[meter{i}]crop=304:576:800:0[side{i}]',
                      f'[main{i}][side{i}]hstack=inputs=2[panel{i}]'])
    graph.append('[panel0][panel1][panel2]hstack=inputs=3[out]')
    final = ROOT/'demo'/f"g1-bdf-010560-{case.replace('_','-')}.mp4"
    tmp = final.with_suffix('.tmp.mp4')
    subprocess.run([FF, '-v', 'error', '-y', *sources, '-filter_complex_threads', '2',
                    '-filter_complex', ';'.join(graph), '-map','[out]', '-threads','3',
                    '-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],check=True)
    decoded = subprocess.check_output([FF,'-v','error','-xerror','-i',str(tmp),'-f','framemd5','-'])
    frames = sum(line.startswith(b'0,') for line in decoded.splitlines())
    assert frames == max((round(info['duration']/.02)+1)//2 for info in descriptions.values())
    tmp.replace(final)
    return dict(file=final.name, case=case, trial=trial, fps=25, frames=frames, methods=descriptions)

if __name__ == '__main__':
    (ROOT/'demo').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(make_scene, trial, case, Path(folder)) for trial, case in SCENES.items()]
        index = [job.result() for job in jobs]
    (ROOT/'demo/index.json').write_text(json.dumps(index,indent=2)+'\n')
