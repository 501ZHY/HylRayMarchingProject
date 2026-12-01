param(
    [Parameter(Mandatory=$true)][string]$BatchDirectory,
    [string]$OutputDirectory,
    [int]$SmokeSteps=3000,
    [int]$TrainingSteps=6000
)
$ErrorActionPreference='Stop'
$env:OPENBLAS_NUM_THREADS='1'
$projectRoot=Split-Path -Parent $PSScriptRoot
$pythonExecutable=Join-Path $projectRoot '.venv-gi/Scripts/python.exe'
if (!(Test-Path -LiteralPath $pythonExecutable)) { throw 'GI Python environment missing: create .venv-gi and install GITraining/requirements.txt first.' }
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory=Join-Path $projectRoot ('Saved/GITrainingRuns/Batch_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))
}
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Output directory already exists. Choose a new run to preserve previous results.' }
New-Item -ItemType Directory -Path $OutputDirectory | Out-Null
$prepared=Join-Path $OutputDirectory 'Prepared'
$smoke=Join-Path $OutputDirectory 'Smoke'
$full=Join-Path $OutputDirectory 'Full'
$script=Join-Path $PSScriptRoot 'train.py'
function Invoke-GIStage([string]$Name,[string[]]$Arguments) {
    Write-Host "GI: $Name"
    & $pythonExecutable -u $script @Arguments 2>&1 | Tee-Object -FilePath (Join-Path $OutputDirectory ($Name+'.log'))
    if ($LASTEXITCODE -ne 0) { throw "GI stage failed: $Name. Inspect its log; no later stage was started." }
}
Invoke-GIStage '01_prepare' @('prepare','--batch',$BatchDirectory,'--output',$prepared)
Invoke-GIStage '02_smoke_train' @('train','--data',$prepared,'--output',$smoke,'--smoke','--steps',"$SmokeSteps",'--batch-size','4096','--evaluate-every','250')
Invoke-GIStage '03_smoke_evaluate' @('evaluate','--run',$smoke)
Invoke-GIStage '04_smoke_export' @('export','--run',$smoke)
Invoke-GIStage '05_full_train' @('train','--data',$prepared,'--output',$full,'--residual-base','--steps',"$TrainingSteps")
Invoke-GIStage '06_full_evaluate' @('evaluate','--run',$full)
Invoke-GIStage '07_full_export' @('export','--run',$full)
Write-Host "Complete. In GI Workbench > Prediction and Playback, load: $full"
