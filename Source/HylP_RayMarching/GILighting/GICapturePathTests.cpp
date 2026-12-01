#if WITH_EDITOR && WITH_DEV_AUTOMATION_TESTS
#include "GICapturePaths.h"
#include "HAL/FileManager.h"
#include "Misc/AutomationTest.h"
#include "Misc/Paths.h"
#include "Misc/ScopeExit.h"
#include "Internationalization/Regex.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGICapturePathTest, "Hyl.GILighting.CapturePathPreflight",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FGICapturePathTest::RunTest(const FString&)
{
    const FString TestRoot = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Automation"));
    const FString ParentName = TEXT("CapturePaths_") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
    FString Root = TestRoot / ParentName;
    // Reproduce the original 128-character batch Captures parent, with a unique
    // fixture owned by this test. No existing capture or frozen plan is touched.
    Root += FString::ChrN(FMath::Max(0, 128 - Root.Len()), TCHAR('x'));
    FString Directory, Error;
    ON_SCOPE_EXIT
    {
        if (!Directory.IsEmpty()) IFileManager::Get().DeleteDirectory(*Directory, false, false);
        IFileManager::Get().DeleteDirectory(*Root, false, false);
    };
    const FString State = TEXT("Functional_Single_000_Light Source_LightComponent0");
    const FString OriginalState = State;
    if (!TestTrue(TEXT("Long single-light name can create/write/read the nested raw path"), GICapturePaths::PrepareDirectory(Root, State, Directory, Error)))
    { AddError(Error); return false; }
    TestTrue(TEXT("Raw filename fits the path budget"), (Directory / FString::ChrN(32, TCHAR('a')) / (FString::ChrN(32, TCHAR('b')) + TEXT(".giraw"))).Len() <= 259);
    TestTrue(TEXT("Solve directory fits legacy directory creation"), Directory.Len() + 33 < 248);
    TestEqual(TEXT("Full state identity is unchanged"), State, OriginalState);
    FRegexMatcher LatestPattern(FRegexPattern(TEXT("^.+_([0-9]{8}_[0-9]{6})_[0-9A-Fa-f]{32}$")), FPaths::GetCleanFilename(Directory));
    TestTrue(TEXT("Latest capture discovery still recognizes the name"), LatestPattern.FindNext());
    TArray<FString> Children;
    IFileManager::Get().FindFilesRecursive(Children, *Directory, TEXT("*"), true, true);
    TestEqual(TEXT("Preflight leaves no fake solve or mapping files"), Children.Num(), 0);
    FString Other;
    TestTrue(TEXT("Repeated capture has a unique destination"), GICapturePaths::MakeDirectoryName(Root, State, Other, Error) && Other != Directory);
    FString Rejected;
    const FString TooLong = Root + FString::ChrN(64, TCHAR('x'));
    TestFalse(TEXT("Excessive parent is rejected before any bake or directory creation"), GICapturePaths::PrepareDirectory(TooLong, State, Rejected, Error));
    TestTrue(TEXT("Rejected destination is empty"), Rejected.IsEmpty());
    TestFalse(TEXT("No directory created for rejected parent"), IFileManager::Get().DirectoryExists(*TooLong));
    TestTrue(TEXT("Actionable error identifies the path limit"), Error.Contains(TEXT("Shorten the batch name/output root")));
    return true;
}
#endif
