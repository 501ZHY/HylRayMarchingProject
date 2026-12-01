#include "GICapturePaths.h"

#if WITH_EDITOR
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/ScopeExit.h"

namespace GICapturePaths
{
bool MakeDirectoryName(const FString& Root, const FString& StateId, FString& Directory, FString& Error)
{
    Directory.Empty();
    FString AbsoluteRoot = FPaths::ConvertRelativePathToFull(Root);
    FPaths::NormalizeDirectoryName(AbsoluteRoot);
    const FString Suffix = TEXT("_") + FDateTime::UtcNow().ToString(TEXT("%Y%m%d_%H%M%S"))
        + TEXT("_") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
    const int32 PrefixBudget = MaxCaptureDirectoryLength - AbsoluteRoot.Len() - 1 - Suffix.Len();
    if (PrefixBudget < 1)
    {
        Error = FString::Printf(TEXT("Capture output root is too long (%d characters). Shorten the batch name/output root by at least %d characters before baking: %s"),
            AbsoluteRoot.Len(), 1 - PrefixBudget, *AbsoluteRoot);
        return false;
    }
    // State identity is stored in state.json and the frozen plan; the directory
    // prefix is only a label. Keep the full GUID and timestamp for uniqueness
    // and compatibility with latest-capture discovery.
    FString Prefix = FPaths::MakeValidFileName(StateId);
    if (Prefix.IsEmpty()) Prefix = TEXT("Capture");
    Directory = AbsoluteRoot / (Prefix.Left(FMath::Min(32, PrefixBudget)) + Suffix);
    return true;
}

bool PrepareDirectory(const FString& Root, const FString& StateId, FString& Directory, FString& Error)
{
    if (!MakeDirectoryName(Root, StateId, Directory, Error)) return false;
    auto& Files = IFileManager::Get();
    // Never probe or remove an existing capture, even in the event of a GUID collision.
    if (Files.DirectoryExists(*Directory) || Files.FileExists(*Directory))
    {
        Error = TEXT("Capture destination already exists; retry with a new capture: ") + Directory;
        return false;
    }
    const FString ProbeDirectory = Directory / FGuid::NewGuid().ToString(EGuidFormats::Digits);
    const FString ProbeFile = ProbeDirectory / (FGuid::NewGuid().ToString(EGuidFormats::Digits) + TEXT(".giraw"));
    bool bReady = false;
    ON_SCOPE_EXIT
    {
        Files.Delete(*ProbeFile, false, false, true);
        // Only remove our own empty probe/candidate directories, never recurse.
        Files.DeleteDirectory(*ProbeDirectory, false, false);
        if (!bReady) Files.DeleteDirectory(*Directory, false, false);
    };
    if (!Files.MakeDirectory(*ProbeDirectory, true))
    {
        Error = FString::Printf(TEXT("Capture preflight failed before baking: cannot create the solve directory (%d characters): %s"), ProbeDirectory.Len(), *ProbeDirectory);
        return false;
    }
    const TArray<uint8> Expected = {0x47, 0x49, 0x50, 0x52, 0x4f, 0x42, 0x45};
    TArray<uint8> ReadBack;
    if (!FFileHelper::SaveArrayToFile(Expected, *ProbeFile)
        || !FFileHelper::LoadFileToArray(ReadBack, *ProbeFile) || ReadBack != Expected)
    {
        Error = TEXT("Capture preflight failed before baking: cannot write/read a raw mapping file. Check path, disk space and permissions: ") + ProbeFile;
        return false;
    }
    bReady = true;
    return true;
}
}
#endif
