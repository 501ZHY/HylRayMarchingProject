#pragma once
#include "HAL/PlatformMisc.h"
#include "Misc/Paths.h"

inline FString GIPythonExecutable(const FString& Project)
{
    const FString Override = FPlatformMisc::GetEnvironmentVariable(TEXT("GI_PYTHON"));
    if (!Override.IsEmpty()) return Override;
#if PLATFORM_WINDOWS
    return Project / TEXT(".venv-gi/Scripts/python.exe");
#else
    return Project / TEXT(".venv-gi/bin/python");
#endif
}
