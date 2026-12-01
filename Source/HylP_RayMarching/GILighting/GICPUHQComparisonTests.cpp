#if WITH_EDITOR && WITH_DEV_AUTOMATION_TESTS
#include "GICPUHQComparison.h"
#include "GILightingStateManager.h"
#include "Engine/World.h"
#include "Misc/AutomationTest.h"
#include "Tests/AutomationEditorCommon.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGICPUHQMathTest,"Hyl.GILighting.CPUHQMath",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGICPUHQMathTest::RunTest(const FString&)
{
    FString Error;const bool OK=GICPUHQ::TestMath(Error);TestTrue(*Error,OK);return OK;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGICPUHQArchiveTest,"Hyl.GILighting.CPUHQArchive",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGICPUHQArchiveTest::RunTest(const FString&)
{
    FString Input;if(!FParse::Value(FCommandLine::Get(),TEXT("GIHQArchive="),Input)){AddError(TEXT("Pass -GIHQArchive=<paired archive>"));return false;}
    UWorld* World=FAutomationEditorCommonUtils::CreateNewMap();
    auto* Manager=World->SpawnActor<AGILightingStateManager>();Manager->CPUComparisonDirectory=Input;
    Manager->RunCPUHQComparison();
    if(!TestTrue(*Manager->CPUComparisonStatus,Manager->CPUComparisonStatus.StartsWith(TEXT("Completed - review metrics:")))) return false;
    FString Text;TSharedPtr<FJsonObject> Report;
    if(!FFileHelper::LoadFileToString(Text,*(Manager->CPUComparisonReportDirectory/TEXT("report.json"))) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Report)) {AddError(TEXT("Missing report"));return false;}
    TestEqual(TEXT("Report completed"),Report->GetStringField(TEXT("status")),FString(TEXT("complete")));
    TestEqual(TEXT("Every paired mapping processed"),Report->GetIntegerField(TEXT("completed_mappings")),Report->GetIntegerField(TEXT("expected_mappings")));
    TestEqual(TEXT("No texel alignment failures"),Report->GetIntegerField(TEXT("uv_alignment_failures")),0);
    TestTrue(TEXT("Surface coverage nonzero"),Report->GetNumberField(TEXT("surface_texels"))>0);
    const auto Metrics=Report->GetObjectField(TEXT("metrics"));
    const auto Direction=Metrics->GetObjectField(TEXT("raw_vs_platform"))->GetObjectField(TEXT("fixed_directions"));
    TestEqual(TEXT("32 common normals evaluated for every valid texel"),Direction->GetNumberField(TEXT("sample_count")),Report->GetNumberField(TEXT("valid_texels"))*32.);
    AddInfo(TEXT("CPU comparison report: ")+Manager->CPUComparisonReportDirectory);
    return true;
}
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIGPUHQArchiveTest,"Hyl.GILighting.GPUHQArchive",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIGPUHQArchiveTest::RunTest(const FString&)
{
    FString Input;if(!FParse::Value(FCommandLine::Get(),TEXT("GIHQArchive="),Input)){AddError(TEXT("Pass -GIHQArchive=<paired archive>"));return false;}
    UWorld* World=FAutomationEditorCommonUtils::CreateNewMap();
    auto* Manager=World->SpawnActor<AGILightingStateManager>();Manager->GPUComparisonDirectory=Input;
    Manager->RunGPUHQComparison();
    if(!TestTrue(*Manager->GPUComparisonStatus,Manager->GPUComparisonStatus.StartsWith(TEXT("Completed - review metrics:")))) return false;
    FString Text;TSharedPtr<FJsonObject> Report;
    if(!FFileHelper::LoadFileToString(Text,*(Manager->GPUComparisonReportDirectory/TEXT("report.json"))) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Report)){AddError(TEXT("Missing GPU report"));return false;}
    TestEqual(TEXT("Every mapping processed"),Report->GetIntegerField(TEXT("completed_mappings")),Report->GetIntegerField(TEXT("expected_mappings")));
    TestEqual(TEXT("No texel alignment failures"),Report->GetIntegerField(TEXT("uv_alignment_failures")),0);
    const auto Metrics=Report->GetObjectField(TEXT("gpu_metrics"));
    for(const TCHAR* Pair:{TEXT("cpu_raw_vs_gpu_raw"),TEXT("cpu_platform_vs_gpu_hq"),TEXT("gpu_raw_vs_gpu_hq")})
    {
        const auto M=Metrics->GetObjectField(Pair);
        TestEqual(FString(Pair)+TEXT(" surface count"),M->GetObjectField(TEXT("surface"))->GetNumberField(TEXT("sample_count")),Report->GetNumberField(TEXT("surface_texels")));
        TestEqual(FString(Pair)+TEXT(" direction count"),M->GetObjectField(TEXT("fixed_directions"))->GetNumberField(TEXT("sample_count")),Report->GetNumberField(TEXT("valid_texels"))*32.);
    }
    // Regression limits for this small Dusk fixture in the SM5 path. These are
    // decoder tests, not a universal quality gate applied to user reports.
    for(const TCHAR* Pair:{TEXT("cpu_raw_vs_gpu_raw"),TEXT("cpu_platform_vs_gpu_hq")})
        TestTrue(FString(Pair)+TEXT(" Dusk maximum absolute channel error < 1e-4"),Metrics->GetObjectField(Pair)->GetObjectField(TEXT("fixed_directions"))->GetNumberField(TEXT("max_channel_error"))<1e-4);
    AddInfo(TEXT("GPU comparison report: ")+Manager->GPUComparisonReportDirectory);
    return true;
}
#endif
