$ErrorActionPreference = "Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = ".\.venv\Scripts\python.exe"
    $script = "openphoto-restore\scratch_transfer.py"
    $checkpoints = @()

    foreach ($shots in 10, 100) {
        foreach ($model in "pixels", "mobile", "resnet", "clip") {
            $checkpoint = "checkpoints\scratch-$model-$shots.pt"
            if (Test-Path -LiteralPath $checkpoint -PathType Leaf) {
                Write-Host "Skipping existing checkpoint $checkpoint"
            } else {
                & $python $script train --model $model --shots $shots --output $checkpoint
                if ($LASTEXITCODE -ne 0) { throw "Training failed for $model at $shots shots" }
            }
            $checkpoints += $checkpoint
        }
    }

    & $python $script evaluate --checkpoints $checkpoints --output metrics\openphoto_scratch.csv --figure figures\openphoto_scratch.png
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
} finally {
    Pop-Location
}
