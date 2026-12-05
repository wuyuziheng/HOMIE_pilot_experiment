$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$coopRoot = Split-Path -Parent $projectRoot
$analysisRoot = Join-Path $coopRoot '结果分析'
$runRoot = Join-Path $analysisRoot 'runs\three_stage\seed_1621\representative_success_videos_mesh'
$outputRoot = Join-Path $analysisRoot '本地生成_BDF代表视频_20261204'
$renderer = Join-Path $projectRoot 'experiments\render_mesh_video.py'
$urdf = Join-Path $projectRoot 'OpenHomie\HomieRL\legged_gym\resources\robots\g1_description\g1.urdf'

$jobs = @(
    @{ Method='B'; Split='train'; Iteration=54720; SuccessOnly=$false; Label='B  全身 PPO'; SplitLabel='训练分布代表性回放' },
    @{ Method='B'; Split='test';  Iteration=54720; SuccessOnly=$false; Label='B  全身 PPO'; SplitLabel='独立测试集代表性回放' },
    @{ Method='D'; Split='train'; Iteration=34080; SuccessOnly=$true;  Label='D  双策略 IPPO'; SplitLabel='训练分布代表性回放' },
    @{ Method='D'; Split='test';  Iteration=34080; SuccessOnly=$true;  Label='D  双策略 IPPO'; SplitLabel='独立测试集代表性回放' },
    @{ Method='F'; Split='train'; Iteration=30480; SuccessOnly=$true;  Label='F  双策略 MAPPO'; SplitLabel='训练分布代表性回放' },
    @{ Method='F'; Split='test';  Iteration=30480; SuccessOnly=$true;  Label='F  双策略 MAPPO'; SplitLabel='独立测试集代表性回放' }
)

Remove-Item Env:PYOPENGL_PLATFORM -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null

foreach ($job in $jobs) {
    $method = $job.Method
    $split = $job.Split
    $raw = Join-Path $runRoot "$method\$split\model_$($job.Iteration)\raw"
    $out = Join-Path $outputRoot "$method\$split"
    foreach ($name in @('bodies.npz', 'traces.npz', 'episodes.csv')) {
        if (-not (Test-Path -LiteralPath (Join-Path $raw $name) -PathType Leaf)) {
            throw "Missing recording: $raw\$name"
        }
    }
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $args = @(
        $renderer,
        '--bodies', (Join-Path $raw 'bodies.npz'),
        '--traces', (Join-Path $raw 'traces.npz'),
        '--episodes', (Join-Path $raw 'episodes.csv'),
        '--urdf', $urdf,
        '--out', $out,
        '--method-label', $job.Label,
        '--split-label', $job.SplitLabel,
        '--prefix', "${method}_${split}"
    )
    if ($job.SuccessOnly) { $args += '--success-only' }
    Write-Host "[$method/$split] Rendering from $raw"
    & python @args
    if ($LASTEXITCODE -ne 0) { throw "Renderer failed for $method/$split" }
}

$videos = Get-ChildItem -LiteralPath $outputRoot -Recurse -File -Filter '*.mp4'
Write-Host "LOCAL_VIDEO_COUNT=$($videos.Count)"
Write-Host "LOCAL_VIDEOS_READY=$outputRoot"
if ($videos.Count -lt 30) {
    throw "Expected at least 30 representative videos; got $($videos.Count)"
}
