#pragma once
#include "CoreMinimal.h"
#if WITH_EDITOR
class UWorld;
namespace GIBuildProvenance
{
    HYLP_RAYMARCHING_API FString Directory(const FString& Map);
    HYLP_RAYMARCHING_API void Invalidate(UWorld* World);
    HYLP_RAYMARCHING_API bool RecordCapture(UWorld* World,const FString& Capture,FString& Error);
    HYLP_RAYMARCHING_API FString Describe(UWorld* World,const FString& ReplayMap,const FString& ReplayCaptureId);
}
#endif
