#if WITH_EDITOR && WITH_DEV_AUTOMATION_TESTS
#include "GILightingStateManager.h"
#include "Editor.h"
#include "Engine/World.h"
#include "Misc/AutomationTest.h"
#include "Tests/AutomationEditorCommon.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIPairingStatusTest,"Hyl.GILighting.PairingStatus",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIPairingStatusTest::RunTest(const FString&)
{
    FString Input;
    if(!FParse::Value(FCommandLine::Get(),TEXT("GIPairingArchive="),Input))
    {AddError(TEXT("Pass -GIPairingArchive=<latest complete raw capture>"));return false;}
    UWorld* World=FAutomationEditorCommonUtils::CreateNewMap();
    auto* Manager=World->SpawnActor<AGILightingStateManager>();
    Manager->ValidateLatestCapturePairing();
    TestTrue(TEXT("Latest discovery selected expected capture"),FPaths::IsSamePath(Manager->PairingCheckedDirectory,Input));
    TestEqual(TEXT("UI reports verified pairing"),Manager->PairingStatus,FString(TEXT("Verified")));
    TestTrue(TEXT("UI includes mapping count"),Manager->PairingMappingCount>0);
    TestTrue(TEXT("UI includes texture and mip counts"),Manager->PairingHQTextureCount>0 && Manager->PairingMipCount>0);
    TestFalse(TEXT("UI includes batch identity"),Manager->PairingCaptureId.IsEmpty());
    const FString Fixture=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("Automation")/(TEXT("PairingIncomplete_")+FGuid::NewGuid().ToString()));
    IFileManager::Get().MakeDirectory(*Fixture,true);
    FFileHelper::SaveStringToFile(TEXT("{\"status\":\"incomplete\",\"jobs\":[]}"),*(Fixture/TEXT("session.json")));
    Manager->LastRawExportDirectory=Fixture;
    AddExpectedError(TEXT("Capture session is missing, incomplete, or cancelled"),EAutomationExpectedErrorFlags::Contains,1);
    Manager->ValidateLastRawExport();
    TestEqual(TEXT("Failure replaces previous success"),Manager->PairingStatus,FString(TEXT("Failed")));
    TestTrue(TEXT("Failure resets prior counts"),Manager->PairingMappingCount==0 && Manager->PairingHQTextureCount==0 && Manager->PairingMipCount==0);
    TestTrue(TEXT("Failure identifies checked path"),FPaths::IsSamePath(Manager->PairingCheckedDirectory,Fixture));
    TestFalse(TEXT("Failure contains reason"),Manager->PairingDetails.IsEmpty());
    return true;
}
#endif
