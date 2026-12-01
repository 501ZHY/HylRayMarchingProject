#include "GILightingStateManager.h"
#if WITH_EDITOR
#include "Editor.h"
#include "Lightmass/RawLightmapCapture.h"
#include "Misc/Paths.h"

bool AGILightingStateManager::IsGIWorkBusy() const
{
    return bTrainingBatchRunning || RawLightmapCapture::IsActive()
        || (GEditor && (GEditor->PlayWorld || GEditor->IsLightingBuildCurrentlyRunning()));
}
#endif

void AGILightingStateManager::RunHQValidation()
{
#if WITH_EDITOR
    if(IsGIWorkBusy()){Report(TEXT("Wait for the active capture, batch or play session to finish."),false);return;}
    // GPU comparison already runs CPU references; use one report and one baseline version.
    Modify();
    BaselineStatus=TEXT("No baseline saved for this run yet.");
    if(bHQValidationUseGPU)
    {
        GPUComparisonDirectory=HQValidationDirectory;CPUComparisonDirectory=HQValidationDirectory;
        CPUComparisonStatus=TEXT("CPU reference will be included in the combined GPU report.");CPUComparisonReportDirectory.Empty();
        RunGPUHQComparison();
        if(GPUComparisonStatus.StartsWith(TEXT("Completed")))CPUComparisonReportDirectory=GPUComparisonReportDirectory;
        else CPUComparisonStatus=TEXT("Combined comparison did not complete; see GPU status.");
    }
    else {CPUComparisonDirectory=HQValidationDirectory;RunCPUHQComparison();}
    MarkPackageDirty();
#endif
}

void AGILightingStateManager::ValidateHQInput()
{
#if WITH_EDITOR
    if(IsGIWorkBusy()){Report(TEXT("Wait for the active capture, batch or play session to finish."),false);return;}
    const FString Previous=LastRawExportDirectory;
    if(!HQValidationDirectory.IsEmpty())LastRawExportDirectory=FPaths::ConvertRelativePathToFull(HQValidationDirectory);
    ValidateLastRawExport();
    LastRawExportDirectory=Previous;
#endif
}
