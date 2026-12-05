$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$coopRoot = Split-Path -Parent $projectRoot
$analysisRoot = Join-Path $coopRoot '结果分析'
$runRoot = Join-Path $analysisRoot 'runs\three_stage\seed_1621'
$comparisonRaw = Join-Path $runRoot 'video_comparison_recordings'
$bestRaw = Join-Path $runRoot 'representative_success_videos_mesh'
$outputRoot = Join-Path $analysisRoot 'wyzh\D_F阶段比较视频_真实尺寸'
$renderer = Join-Path $projectRoot 'experiments\render_mesh_video.py'
$urdf = Join-Path $projectRoot 'OpenHomie\HomieRL\legged_gym\resources\robots\g1_description\g1.urdf'

$points = @(
    @{ Method='D'; StrategyFolder='D_IPPO'; Iteration=29040; Point='阶段2开始'; Folder='01_阶段2开始_29040'; Label='D  双策略 IPPO' },
    @{ Method='D'; StrategyFolder='D_IPPO'; Iteration=32160; Point='阶段3开始'; Folder='02_阶段3开始_32160'; Label='D  双策略 IPPO' },
    @{ Method='D'; StrategyFolder='D_IPPO'; Iteration=34560; Point='阶段3渐变完成'; Folder='03_渐变完成_34560'; Label='D  双策略 IPPO' },
    @{ Method='D'; StrategyFolder='D_IPPO'; Iteration=54720; Point='原始训练最终'; Folder='04_原始最终_54720'; Label='D  双策略 IPPO' },
    @{ Method='F'; StrategyFolder='F_MAPPO'; Iteration=51360; Point='阶段2开始'; Folder='01_阶段2开始_51360'; Label='F  双策略 MAPPO' },
    @{ Method='F'; StrategyFolder='F_MAPPO'; Iteration=62400; Point='阶段3开始'; Folder='02_阶段3开始_62400'; Label='F  双策略 MAPPO' },
    @{ Method='F'; StrategyFolder='F_MAPPO'; Iteration=64800; Point='阶段3渐变完成'; Folder='03_渐变完成_64800'; Label='F  双策略 MAPPO' },
    @{ Method='F'; StrategyFolder='F_MAPPO'; Iteration=54720; Point='原始训练最终'; Folder='04_原始最终_54720'; Label='F  双策略 MAPPO' }
)

$jobs = @()
foreach ($point in $points) {
    foreach ($split in @('train', 'test')) {
        $splitFolder = if ($split -eq 'train') { '训练分布' } else { '独立测试' }
        $splitLabel = if ($split -eq 'train') { '训练分布' } else { '独立测试' }
        $raw = Join-Path $comparisonRaw "$($point.Method)\$($point.Iteration)\$split\raw"
        # The original 54,720 held-out recordings already contain the complete
        # six-family test set.  The older representative-video copy only kept
        # successful families and is therefore unsuitable for fair comparison.
        if ($point.Iteration -eq 54720 -and $split -eq 'test') {
            $raw = Join-Path $runRoot "test\$($point.Method)\54720"
        }
        $jobs += [PSCustomObject]@{
            Method = $point.Method
            Iteration = $point.Iteration
            Label = $point.Label
            Point = $point.Point
            Split = $split
            Raw = $raw
            Out = Join-Path $outputRoot "$($point.StrategyFolder)\课程关键点\$($point.Folder)\$splitFolder"
            SplitLabel = $splitLabel
        }
    }
}

$best = @(
    @{ Method='D'; StrategyFolder='D_IPPO'; Iteration=34080; Label='D  双策略 IPPO'; ModelFolder='model_34080' },
    @{ Method='F'; StrategyFolder='F_MAPPO'; Iteration=30480; Label='F  双策略 MAPPO'; ModelFolder='model_30480' }
)
foreach ($point in $best) {
    foreach ($split in @('train', 'test')) {
        $splitFolder = if ($split -eq 'train') { '训练分布' } else { '独立测试' }
        $splitLabel = if ($split -eq 'train') { '训练分布' } else { '独立测试' }
        $jobs += [PSCustomObject]@{
            Method = $point.Method
            Iteration = $point.Iteration
            Label = $point.Label
            Point = '历史最佳'
            Split = $split
            Raw = Join-Path $bestRaw "$($point.Method)\$split\$($point.ModelFolder)\raw"
            Out = Join-Path $outputRoot "$($point.StrategyFolder)\历史最佳_$($point.Iteration)\$splitFolder"
            SplitLabel = $splitLabel
        }
    }
}

Remove-Item Env:PYOPENGL_PLATFORM -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null

foreach ($job in $jobs) {
    foreach ($name in @('bodies.npz', 'traces.npz', 'episodes.csv')) {
        if (-not (Test-Path -LiteralPath (Join-Path $job.Raw $name) -PathType Leaf)) {
            throw "Missing recording: $($job.Raw)\$name"
        }
    }
}

$jobs | ForEach-Object -Parallel {
    $job = $_
    New-Item -ItemType Directory -Force -Path $job.Out | Out-Null
    $existingVideos = @(Get-ChildItem -LiteralPath $job.Out -File -Filter '*.mp4' -ErrorAction SilentlyContinue)
    if ($existingVideos.Count -eq 6 -and (Test-Path -LiteralPath (Join-Path $job.Out 'manifest.json') -PathType Leaf)) {
        Write-Host "[$($job.Method)/$($job.Iteration)/$($job.Split)] already complete; skipping"
        return
    }
    $arguments = @(
        $using:renderer,
        '--bodies', (Join-Path $job.Raw 'bodies.npz'),
        '--traces', (Join-Path $job.Raw 'traces.npz'),
        '--episodes', (Join-Path $job.Raw 'episodes.csv'),
        '--urdf', $using:urdf,
        '--out', $job.Out,
        '--method-label', $job.Label,
        '--split-label', "$($job.Point)  |  $($job.Iteration)轮  |  $($job.SplitLabel)",
        '--prefix', "$($job.Method)_$($job.Iteration)_$($job.Split)",
        '--chinese-filenames'
    )
    Write-Host "[$($job.Method)/$($job.Iteration)/$($job.Split)] rendering six actions"
    & python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Renderer failed for $($job.Method)/$($job.Iteration)/$($job.Split)"
    }
} -ThrottleLimit 4

$videos = Get-ChildItem -LiteralPath $outputRoot -Recurse -File -Filter '*.mp4'
$manifests = Get-ChildItem -LiteralPath $outputRoot -Recurse -File -Filter 'manifest.json'
if ($videos.Count -ne 120) {
    throw "Expected 120 videos, got $($videos.Count)"
}
if ($manifests.Count -ne 20) {
    throw "Expected 20 manifests, got $($manifests.Count)"
}
Write-Host "DF_COMPARISON_VIDEO_COUNT=$($videos.Count)"
Write-Host "DF_COMPARISON_VIDEOS_READY=$outputRoot"
