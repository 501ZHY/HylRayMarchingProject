param(
    [Parameter(Mandatory=$true)][string]$PreparedDirectory,
    [string]$OutputDirectory,
    [int]$TrainingSteps=6000,
    [int]$FineTuneSteps=1000,
    [ValidateSet(16,64)][int]$DecoderWidth=16
)
$ErrorActionPreference='Stop'
$env:OPENBLAS_NUM_THREADS='1'
$projectRoot=Split-Path -Parent $PSScriptRoot
$pythonExecutable=Join-Path $projectRoot '.venv-gi/Scripts/python.exe'
if (!(Test-Path -LiteralPath $pythonExecutable)) { throw 'GI Python environment missing.' }
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) { $OutputDirectory=Join-Path $projectRoot ('Saved/GITrainingRuns/NDGIComparison_'+(Get-Date -Format 'yyyyMMdd_HHmmss')) }
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Choose a new output directory to preserve earlier experiments.' }
if ($FineTuneSteps -le 0 -or $FineTuneSteps -ge $TrainingSteps) { throw 'FineTuneSteps must be positive and smaller than TrainingSteps.' }
New-Item -ItemType Directory -Path $OutputDirectory | Out-Null
function Invoke-GIStage([string]$Name,[string]$Script,[string[]]$Arguments) {
    Write-Host "GI: $Name"
    & $pythonExecutable -u (Join-Path $PSScriptRoot $Script) @Arguments 2>&1 | Tee-Object -FilePath (Join-Path $OutputDirectory ($Name+'.log'))
    if ($LASTEXITCODE -ne 0) { throw "GI stage failed: $Name. Inspect its log." }
}
$smoke=Join-Path $OutputDirectory 'Smoke'
$mlp=Join-Path $OutputDirectory 'MLP'
$ndgi=Join-Path $OutputDirectory 'NDGI'
Invoke-GIStage '01_smoke' 'train.py' @('train','--data',$PreparedDirectory,'--output',$smoke,'--architecture','ndgi','--protocol','reconstruction','--smoke','--steps','3000','--fine-tune-steps','500','--batch-size','4096','--evaluate-every','250','--ndgi-width',"$DecoderWidth")
Invoke-GIStage '02_smoke_evaluate' 'train.py' @('evaluate','--run',$smoke)
Invoke-GIStage '03_mlp' 'train.py' @('train','--data',$PreparedDirectory,'--output',$mlp,'--architecture','mlp','--protocol','reconstruction','--residual-base','--steps',"$TrainingSteps")
Invoke-GIStage '04_ndgi' 'train.py' @('train','--data',$PreparedDirectory,'--output',$ndgi,'--architecture','ndgi','--protocol','reconstruction','--steps',"$TrainingSteps",'--fine-tune-steps',"$FineTuneSteps",'--ndgi-width',"$DecoderWidth")
foreach ($name in @('MLP','NDGI')) {
    $run=Join-Path $OutputDirectory $name
    Invoke-GIStage ($name+'_evaluate') 'train.py' @('evaluate','--run',$run)
    Invoke-GIStage ($name+'_export') 'train.py' @('export','--run',$run)
}
Invoke-GIStage 'compare' 'compare.py' @('--mlp',$mlp,'--ndgi',$ndgi,'--output',(Join-Path $OutputDirectory 'Comparison'))
Write-Host "Complete. GI Workbench > Prediction and Playback: $OutputDirectory/Comparison"
