param([switch]$Large)

$ErrorActionPreference = "Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = ".\.venv\Scripts\python.exe"
    $script = "openphoto-restore\paired_transfer.py"
    $checkpoints = @()
    $plotArgs = @()
    $shotCounts = @(10, 100)
    $results = "metrics\openphoto_paired.csv"
    if ($Large) {
        & $python openphoto-restore\prepare.py --full-train
        if ($LASTEXITCODE -ne 0) { throw "OpenPhoto data preparation failed" }
        $plotArgs += "--extended"
        $shotCounts += @(1000, 4500)
        $results = "metrics\openphoto_paired_extended.csv"
    }

    foreach ($shots in $shotCounts) {
        foreach ($model in "pixels", "mobile", "resnet", "clip") {
            $checkpoint = "checkpoints\paired-$model-$shots.pt"
            if (Test-Path -LiteralPath $checkpoint -PathType Leaf) {
                Write-Host "Skipping existing checkpoint $checkpoint"
            } else {
                & $python $script train --model $model --shots $shots --output $checkpoint
                if ($LASTEXITCODE -ne 0) { throw "Training failed for $model at $shots shots" }
            }
            $checkpoints += $checkpoint
        }
    }

    $stem = [IO.Path]::GetFileNameWithoutExtension($results)
    & $python $script evaluate --checkpoints $checkpoints --output $results --figure "figures\$stem.png"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
    & $python openphoto-restore\plot_paired_scores.py @plotArgs
    if ($LASTEXITCODE -ne 0) { throw "Plotting failed" }
} finally {
    Pop-Location
}
