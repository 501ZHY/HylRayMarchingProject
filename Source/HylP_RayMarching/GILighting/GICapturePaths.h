#pragma once

#include "CoreMinimal.h"

#if WITH_EDITOR
namespace GICapturePaths
{
// Reserve 72 characters for /<solve GUID>/<mapping GUID>.giraw, including
// legacy Windows directory creation and tools that do not use long paths.
constexpr int32 MaxCaptureDirectoryLength = 187;
bool MakeDirectoryName(const FString& Root, const FString& StateId, FString& Directory, FString& Error);
bool PrepareDirectory(const FString& Root, const FString& StateId, FString& Directory, FString& Error);
}
#endif
