$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$coopRoot = Split-Path -Parent $projectRoot
$analysisRoot = Join-Path $coopRoot '结果分析'
$recordingRoot = Join-Path $analysisRoot 'runs\three_stage\seed_1621\stage3_keypoint_recordings'
$outputRoot = Join-Path $analysisRoot 'wyzh\阶段3关键点视频'
$renderer = Join-Path $projectRoot 'experiments\render_mesh_video.py'
$urdf = Join-Path $projectRoot 'OpenHomie\HomieRL\legged_gym\resources\robots\g1_description\g1.urdf'

$jobs = @(
    @{ Method='D'; Iteration=32160; Folder='D_IPPO\阶段3开始_32160'; Label='D  双策略 IPPO'; Point='阶段3开始  |  32,160轮' },
    @{ Method='D'; Iteration=34560; Folder='D_IPPO\渐变完成_34560'; Label='D  双策略 IPPO'; Point='阶段3渐变完成  |  34,560轮' },
    @{ Method='F'; Iteration=62400; Folder='F_MAPPO\阶段3开始_62400'; Label='F  双策略 MAPPO'; Point='阶段3开始  |  62,400轮' },
    @{ Method='F'; Iteration=64800; Folder='F_MAPPO\渐变完成_64800'; Label='F  双策略 MAPPO'; Point='阶段3渐变完成  |  64,800轮' }
)

Remove-Item Env:PYOPENGL_PLATFORM -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null

foreach ($job in $jobs) {
    $raw = Join-Path $recordingRoot "$($job.Method)\$($job.Iteration)\raw"
    $out = Join-Path $outputRoot $job.Folder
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
        '--split-label', "$($job.Point)  |  独立测试",
        '--prefix', "$($job.Method)_$($job.Iteration)",
        '--success-only',
        '--case', 'straight',
        '--case', 'pivot_stop_restart'
    )
    Write-Host "[$($job.Method)/$($job.Iteration)] Rendering exact-size tray and ball"
    & python @args
    if ($LASTEXITCODE -ne 0) {
        throw "Renderer failed for $($job.Method)/$($job.Iteration)"
    }
}

$videos = Get-ChildItem -LiteralPath $outputRoot -Recurse -File -Filter '*.mp4'
Write-Host "STAGE3_VIDEO_COUNT=$($videos.Count)"
Write-Host "STAGE3_VIDEOS_READY=$outputRoot"
if ($videos.Count -ne 8) {
    throw "Expected 8 videos (straight + pivot for four checkpoints); got $($videos.Count)"
}
