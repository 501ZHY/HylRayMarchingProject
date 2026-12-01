#pragma once
#include "CoreMinimal.h"

#if WITH_EDITOR
namespace GICPUHQ
{
// Caller verifies same-capture integrity before entering. Never changes archive files.
bool Run(const FString& Root, const FString& Output, FString& Summary, bool bGPU = false);
bool TestMath(FString& Error);
}
#endif
