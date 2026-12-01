#pragma once
#include "CoreMinimal.h"
#if WITH_EDITOR
struct FGILightingState;
class FJsonObject;
namespace GINativeLightFeatures
{
HYLP_RAYMARCHING_API bool FromState(const FGILightingState& State,TSharedPtr<FJsonObject>& Out,FString& Error);
HYLP_RAYMARCHING_API bool ExportBatch(const FString& Batch,const FString& Output,FString& Error);
}
#endif
