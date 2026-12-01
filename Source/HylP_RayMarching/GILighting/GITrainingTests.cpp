#if WITH_EDITOR && WITH_DEV_AUTOMATION_TESTS
#include "GITrainingArchive.h"
#include "GILightingStateManager.h"
#include "Misc/AutomationTest.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/SecureHash.h"
#include "HAL/FileManager.h"
#include "Tests/AutomationEditorCommon.h"
#include "Engine/World.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/DirectionalLight.h"
#include "Engine/PointLight.h"
#include "Engine/SkyLight.h"
#include "Components/StaticMeshComponent.h"
#include "Components/LightComponent.h"
#include "Components/SkyLightComponent.h"
#include "GameFramework/WorldSettings.h"
#include "Serialization/JsonSerializer.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIMultiLightPlanTest,"Hyl.GILighting.MultiLightPlan",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIMultiLightPlanTest::RunTest(const FString&)
{
    UWorld* World=FAutomationEditorCommonUtils::CreateNewMap();
    auto* Light=World->SpawnActor<APointLight>();Light->GetLightComponent()->SetMobility(EComponentMobility::Stationary);Light->GetLightComponent()->SetIntensity(1000);
    auto* M=World->SpawnActor<AGILightingStateManager>();M->AddAllLoadedLights();
    M->TrainingStateCount=64;M->ValidationStateCount=8;M->RandomLights.bDirectional=false;M->RandomLights.bSky=false;M->RandomLights.bLocalLights=true;
    M->RandomLights.bRandomLocalOff=true;M->RandomLights.LocalOffProbability=.5f;M->RandomLights.bRandomLocalColor=true;
    M->FunctionalStates.bEnabled=false;M->GenerateRandomTrainingStates();
    if(!TestEqual(TEXT("64 multi-light states generated"),M->TrainingStates.Num(),64))return false;
    const auto Saved=M->TrainingStates;int32 Off=0,Validation=0,Colored=0;
    for(const auto& S:Saved)
    {
        Validation+=S.bValidation?1:0;
        const auto& L=S.State.Lights[0];Off+=L.Common.Intensity==0?1:0;Colored+=L.Common.LightColor!=FColor::White?1:0;
        TestEqual(TEXT("Mobility remains Stationary"),L.Mobility.GetValue(),EComponentMobility::Stationary);
        TestTrue(TEXT("Off sample retains binding and affects-world"),L.Common.bAffectsWorld);
        TestFalse(TEXT("Explicit RGB does not also randomize temperature"),L.Light.bUseTemperature);
    }
    TestEqual(TEXT("Exactly eight held-out states"),Validation,8);TestTrue(TEXT("Both on and off examples"),Off>0&&Off<64);TestTrue(TEXT("Colored examples present"),Colored>0);
    TestEqual(TEXT("Plan generation does not change live scene"),Light->GetLightComponent()->Intensity,1000.0f);
    M->FunctionalStates.bEnabled=false;M->GenerateRandomTrainingStates();
    for(int32 I=0;I<64;++I)
    {
        TestEqual(TEXT("Repeatable intensity"),M->TrainingStates[I].State.Lights[0].Common.Intensity,Saved[I].State.Lights[0].Common.Intensity);
        TestEqual(TEXT("Repeatable color"),M->TrainingStates[I].State.Lights[0].Common.LightColor,Saved[I].State.Lights[0].Common.LightColor);
        TestEqual(TEXT("Repeatable validation assignment"),M->TrainingStates[I].bValidation,Saved[I].bValidation);
    }
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIBaselineVersionTest,"Hyl.GILighting.BaselineVersions",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIBaselineVersionTest::RunTest(const FString&)
{
    using namespace GITrainingArchive;
    const FString Dir=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("Automation")/(TEXT("BaselineVersions_")+FGuid::NewGuid().ToString()));
    const FString Capture=Dir/TEXT("Capture"),ReportDir=Dir/TEXT("Report"),ID=FGuid::NewGuid().ToString();
    FJson Empty=MakeShared<FJsonObject>();Write(Capture/TEXT("state.json"),Empty);
    Write(Capture/TEXT("Job/Mapping.json"),Empty);FFileHelper::SaveStringToFile(TEXT("fixture labels"),*(Capture/TEXT("Job/Mapping.giraw")));
    FJson Native=MakeShared<FJsonObject>(),Mapping=MakeShared<FJsonObject>();Mapping->SetStringField(TEXT("raw_job"),TEXT("Job"));Mapping->SetStringField(TEXT("raw_mapping"),TEXT("Mapping"));Mapping->SetStringField(TEXT("raw_md5"),HashFile(Capture/TEXT("Job/Mapping.giraw")));Mapping->SetStringField(TEXT("raw_metadata_md5"),HashFile(Capture/TEXT("Job/Mapping.json")));
    Native->SetArrayField(TEXT("mappings"),{MakeShared<FJsonValueObject>(Mapping)});Native->SetArrayField(TEXT("textures"),{});Native->SetArrayField(TEXT("raw_jobs"),{});Write(Capture/TEXT("NativeHQ/manifest.json"),Native);
    FJson Session=MakeShared<FJsonObject>();Session->SetStringField(TEXT("status"),TEXT("complete"));Session->SetStringField(TEXT("capture_id"),ID);Session->SetBoolField(TEXT("native_hq_paired"),true);Session->SetStringField(TEXT("native_hq_manifest_md5"),HashFile(Capture/TEXT("NativeHQ/manifest.json")));Write(Capture/TEXT("session.json"),Session);
    FJson R=MakeShared<FJsonObject>();R->SetStringField(TEXT("status"),TEXT("complete"));R->SetStringField(TEXT("capture_directory"),Capture);R->SetStringField(TEXT("capture_id"),ID);R->SetStringField(TEXT("state_md5"),HashFile(Capture/TEXT("state.json")));R->SetStringField(TEXT("native_manifest_md5"),HashFile(Capture/TEXT("NativeHQ/manifest.json")));Write(ReportDir/TEXT("report.json"),R);FFileHelper::SaveStringToFile(TEXT("first metrics"),*(ReportDir/TEXT("mappings.csv")));
    FString V1,V2,Error;
    if(!TestTrue(TEXT("First version publishes"),PublishBaseline(ReportDir,Dir/TEXT("Versions"),V1,Error))){AddError(Error);return false;}
    const FString Before=HashFile(V1/TEXT("baseline.json"));
    FFileHelper::SaveStringToFile(TEXT("second metrics"),*(ReportDir/TEXT("mappings.csv")));
    TestTrue(TEXT("New report creates new baseline version"),PublishBaseline(ReportDir,Dir/TEXT("Versions"),V2,Error));
    TestNotEqual(TEXT("Version directories differ"),V1,V2);TestEqual(TEXT("Existing version never overwritten"),HashFile(V1/TEXT("baseline.json")),Before);
    TestTrue(TEXT("Both immutable snapshots verify"),VerifyBaseline(V1,Error)&&VerifyBaseline(V2,Error));
    TestTrue(TEXT("Capture protected from retention"),IFileManager::Get().FileExists(*(Capture/TEXT("retention.protected.json"))));
    FFileHelper::SaveStringToFile(TEXT("corrupt fixture"),*(V1/TEXT("report/mappings.csv")));
    TestFalse(TEXT("Changed baseline payload detected"),VerifyBaseline(V1,Error));
    FFileHelper::SaveStringToFile(TEXT("changed labels"),*(Capture/TEXT("Job/Mapping.giraw")));
    FString Rejected;TestFalse(TEXT("Publishing rejects changed reference labels"),PublishBaseline(ReportDir,Dir/TEXT("Versions"),Rejected,Error));
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGITrainingDuskTest,"Hyl.GILighting.TrainingDuskArchive",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGITrainingDuskTest::RunTest(const FString&)
{
    using namespace GITrainingArchive;
    FString Root,Source;if(!FParse::Value(FCommandLine::Get(),TEXT("GIHQArchive="),Root)||!FParse::Value(FCommandLine::Get(),TEXT("GIBaselineReport="),Source)){AddError(TEXT("Pass -GIHQArchive and -GIBaselineReport"));return false;}
    FString Error;FJson A;
    if(!TestTrue(TEXT("Build real cross-state identity index"),BuildCorrespondence(Root,A,Error))){AddError(Error);return false;}
    TestTrue(TEXT("Real mapping index nonempty"),A->GetIntegerField(TEXT("mapping_count"))>0);
    FString Text;FJsonSerializer::Serialize(A.ToSharedRef(),TJsonWriterFactory<>::Create(&Text));FJson B;FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),B);
    B->GetArrayField(TEXT("mappings"))[0]->AsObject()->SetStringField(TEXT("raw_mapping"),TEXT("different-bake-id"));
    FJson Diff;TestTrue(TEXT("Bake IDs do not define stable identity"),CompareCorrespondence(A,B,Diff));
    B->GetArrayField(TEXT("mappings"))[0]->AsObject()->SetStringField(TEXT("signature"),TEXT("changed-geometry-or-uv"));
    TestFalse(TEXT("Changed surface signature rejected"),CompareCorrespondence(A,B,Diff));TestEqual(TEXT("Changed mapping identified"),Diff->GetArrayField(TEXT("changed")).Num(),1);
    UWorld* World=FAutomationEditorCommonUtils::CreateNewMap();auto* Manager=World->SpawnActor<AGILightingStateManager>();Manager->BaselineSourceReportDirectory=Source;Manager->SaveComparisonAsBaseline();
    TestTrue(TEXT("Real Dusk baseline saved"),Manager->BaselineStatus.StartsWith(TEXT("Saved immutable")));Manager->VerifySavedBaseline();TestTrue(TEXT("Real Dusk baseline verifies"),Manager->BaselineStatus.StartsWith(TEXT("Baseline snapshot hashes verified")));
    AddInfo(TEXT("Dusk immutable baseline: ")+Manager->LastBaselineDirectory);return true;
}

class FGIWaitTraining : public IAutomationLatentCommand
{
    FAutomationTestBase* Test;TWeakObjectPtr<AGILightingStateManager> Manager;double Start=FPlatformTime::Seconds();bool AskedPause=false,Resumed=false;
public:
    FGIWaitTraining(FAutomationTestBase* T,AGILightingStateManager* M):Test(T),Manager(M){}
    virtual bool Update() override
    {
        auto* M=Manager.Get();if(!M){Test->AddError(TEXT("Training manager lost"));return true;}
        if(FPlatformTime::Seconds()-Start>240){M->PauseTrainingBatch();Test->AddError(TEXT("Training test timed out"));return true;}
        if(M->TrainingBatchStatus.StartsWith(TEXT("Failed:"))){Test->AddError(M->TrainingBatchStatus);return true;}
        if(!AskedPause&&M->TrainingBatchStatus.StartsWith(TEXT("Capturing state"))){M->PauseTrainingBatch();AskedPause=true;}
        if(!Resumed&&M->TrainingBatchStatus.StartsWith(TEXT("Paused:")))
        {
            // Verify a paused batch survives loss of the editable in-memory plan.
            M->TrainingStates.Empty();M->ResumeTrainingBatch();Resumed=true;return false;
        }
        if(!M->TrainingBatchStatus.StartsWith(TEXT("Complete:")))return false;
        Test->TestTrue(TEXT("Pause/resume exercised"),AskedPause&&Resumed);M->ValidateTrainingBatch();
        Test->TestTrue(TEXT("Complete batch verifies"),M->TrainingBatchStatus.StartsWith(TEXT("Verified complete dataset")));
        GITrainingArchive::FJson Manifest;GITrainingArchive::Read(M->TrainingBatchDirectory/TEXT("batch.json"),Manifest);
        Test->TestEqual(TEXT("Three states in one protected batch"),Manifest->GetArrayField(TEXT("states")).Num(),3);
        Test->TestEqual(TEXT("Validation split frozen"),Manifest->GetIntegerField(TEXT("validation_count")),1);
        Test->TestEqual(TEXT("Full functional state ID survives bounded directory naming and resume"),Manifest->GetArrayField(TEXT("states"))[0]->AsObject()->GetStringField(TEXT("state_id")),FString(TEXT("Functional_Single_000_Light Source_LightComponent0")));
        Test->TestFalse(TEXT("Batch is outside loose-build pruning root"),M->TrainingBatchDirectory.Contains(TEXT("GIRawLightmaps")));
        for(const auto& V:Manifest->GetArrayField(TEXT("states")))Test->TestTrue(TEXT("All states grouped under batch"),V->AsObject()->GetStringField(TEXT("capture_directory")).StartsWith(M->TrainingBatchDirectory/TEXT("Captures/")));
        Test->AddInfo(TEXT("Training integration batch: ")+M->TrainingBatchDirectory);return true;
    }
};

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIMaskCorrespondenceTest,"Hyl.GILighting.MaskCorrespondenceRegression",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIMaskCorrespondenceTest::RunTest(const FString&)
{
    using namespace GITrainingArchive;
    FString APath,BPath;
    if(!FParse::Value(FCommandLine::Get(),TEXT("GIMaskReference="),APath)||!FParse::Value(FCommandLine::Get(),TEXT("GIMaskCurrent="),BPath))
    {AddError(TEXT("Pass -GIMaskReference and -GIMaskCurrent captured directories."));return false;}
    FJson A,B,Diff;FString Error;
    if(!Read(APath/TEXT("correspondence.json"),A)||!Read(BPath/TEXT("correspondence.json"),B))return false;
    const FString OldA=HashFile(APath/TEXT("correspondence.json")),OldB=HashFile(BPath/TEXT("correspondence.json"));
    TestTrue(TEXT("Legacy captures with only mask differences remain aligned"),CompareCorrespondence(A,B,Diff));
    TestEqual(TEXT("No geometry/material changes"),Diff->GetArrayField(TEXT("changed")).Num(),0);
    if(!TestTrue(TEXT("Raw masks agree with archived fingerprints"),DescribeValidityChanges(APath,BPath,A,B,Diff,Error))){AddError(Error);return false;}
    TestEqual(TEXT("Exactly one texel changed in real failed capture"),Diff->GetIntegerField(TEXT("total_changed_validity_texels")),1);
    TestEqual(TEXT("One affected mapping"),Diff->GetArrayField(TEXT("validity_changes")).Num(),1);
    const auto Mask=Diff->GetArrayField(TEXT("validity_changes"))[0]->AsObject();
    TestEqual(TEXT("Shared valid texel count"),Mask->GetIntegerField(TEXT("intersection_valid_texels")),47574);
    TestEqual(TEXT("One newly valid texel"),Mask->GetIntegerField(TEXT("gained_texels")),1);
    const FString Output=FPaths::ProjectSavedDir()/TEXT("Automation/GIMaskRegression");
    Write(Output/TEXT("real_capture_difference.json"),Diff);
    FJson Modern;if(!TestTrue(TEXT("Create current-schema index from existing capture"),BuildCorrespondence(BPath,Modern,Error))){AddError(Error);return false;}
    TestEqual(TEXT("New index separates validity policy"),Modern->GetIntegerField(TEXT("schema_version")),2);
    TestTrue(TEXT("Legacy reference matches new index"),CompareCorrespondence(A,Modern,Diff));
    Write(Output/TEXT("schema2_correspondence.json"),Modern);
    FString Serialized;FJsonSerializer::Serialize(B.ToSharedRef(),TJsonWriterFactory<>::Create(&Serialized));FJson Changed;
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Serialized),Changed);
    const auto Row=Changed->GetArrayField(TEXT("mappings"))[0]->AsObject();const auto FP=Row->GetObjectField(TEXT("fingerprint"));
    FP->SetStringField(TEXT("world_geometry_tangents_uv_md5"),TEXT("different-geometry"));
    FString FPText;FJsonSerializer::Serialize(FP.ToSharedRef(),TJsonWriterFactory<>::Create(&FPText));FTCHARToUTF8 UTF8(*FPText);
    Row->SetStringField(TEXT("signature"),FMD5::HashBytes((const uint8*)UTF8.Get(),UTF8.Length()));
    TestFalse(TEXT("Real geometry change still rejected even with valid fingerprint hash"),CompareCorrespondence(A,Changed,Diff));
    TestEqual(TEXT("Geometry change identified"),Diff->GetArrayField(TEXT("changed")).Num(),1);
    Changed->SetStringField(TEXT("solver_settings_signature"),TEXT("different-solver"));
    TestFalse(TEXT("Solver changes rejected"),CompareCorrespondence(A,Changed,Diff));
    TestFalse(TEXT("Solver mismatch reported"),Diff->GetBoolField(TEXT("scene_and_solver_match")));
    TestEqual(TEXT("Frozen reference index unchanged"),HashFile(APath/TEXT("correspondence.json")),OldA);
    TestEqual(TEXT("Failed capture index unchanged"),HashFile(BPath/TEXT("correspondence.json")),OldB);
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGITrainingPreviewTest,"Hyl.GILighting.TrainingStatePreview",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGITrainingPreviewTest::RunTest(const FString&)
{
    UWorld* World=FAutomationEditorCommonUtils::CreateNewMap();
    auto* Sun=World->SpawnActor<ADirectionalLight>();Sun->SetActorRotation(FRotator(-45,-30,0));Sun->GetLightComponent()->SetMobility(EComponentMobility::Stationary);Sun->GetLightComponent()->SetIntensity(5);
    auto* Sky=World->SpawnActor<ASkyLight>();Sky->GetLightComponent()->SetMobility(EComponentMobility::Static);
    auto* M=World->SpawnActor<AGILightingStateManager>();M->AddAllLoadedLights();M->FunctionalStates.bEnabled=false;M->GenerateRandomTrainingStates();
    if(!TestEqual(TEXT("Plan generated"),M->TrainingStates.Num(),16))return false;
    const int32 Seed=M->RandomLights.Seed;
    M->SelectedTrainingStateIndex=2;M->ApplySelectedTrainingState();
    TestEqual(TEXT("Selected state copied into working state"),M->WorkingState.StateId,M->TrainingStates[2].State.StateId);
    FGILightingState Actual;FString Error;
    if(!TestTrue(TEXT("Capture applied scene"),M->TryCaptureScene(Actual,Error)))return false;
    for(const auto& Expected:M->TrainingStates[2].State.Lights)
    {
        const auto* Found=Actual.Lights.FindByPredicate([&](const auto& L){return L.LightId==Expected.LightId;});
        if(!TestNotNull(TEXT("Applied light exists"),Found))return false;
        TestEqual(TEXT("Actual intensity matches plan"),Found->Common.Intensity,Expected.Common.Intensity);
        TestTrue(TEXT("Actual transform matches plan"),Found->WorldTransform.Equals(Expected.WorldTransform));
        TestEqual(TEXT("Actual mobility matches plan"),Found->Mobility.GetValue(),Expected.Mobility.GetValue());
    }
    M->SelectedTrainingStateIndex=15;M->NextTrainingState();
    TestEqual(TEXT("Next wraps to first"),M->SelectedTrainingStateIndex,0);
    TestEqual(TEXT("Next applies first state"),M->WorkingState.StateId,M->TrainingStates[0].State.StateId);
    M->PreviousTrainingState();
    TestEqual(TEXT("Previous wraps to last"),M->SelectedTrainingStateIndex,15);
    TestEqual(TEXT("Previous applies last state"),M->WorkingState.StateId,M->TrainingStates[15].State.StateId);
    TestEqual(TEXT("Preview does not advance random seed"),M->RandomLights.Seed,Seed);
    TestTrue(TEXT("Preview does not start capture"),M->LastRawExportDirectory.IsEmpty());
    M->SelectedTrainingStateIndex=16;
    AddExpectedError(TEXT("Select a valid Training States index"),EAutomationExpectedErrorFlags::Contains,1);
    M->ApplySelectedTrainingState();
    TestEqual(TEXT("Invalid selection preserves working state"),M->WorkingState.StateId,M->TrainingStates[15].State.StateId);
    TestFalse(TEXT("Removed auto-prune option absent"),FindFProperty<FProperty>(M->GetClass(),TEXT("bAutoPruneRawBuilds"))!=nullptr);
    TestFalse(TEXT("Removed keep-count option absent"),FindFProperty<FProperty>(M->GetClass(),TEXT("RawBuildsToKeep"))!=nullptr);
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGITrainingBatchTest,"Hyl.GILighting.TrainingBatchIntegration",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGITrainingBatchTest::RunTest(const FString&)
{
    UWorld* World=FAutomationEditorCommonUtils::CreateNewMap();World->GetWorldSettings()->bForceNoPrecomputedLighting=false;
    World->GetWorldSettings()->LightmassSettings.bCompressLightmaps=false;
    World->GetWorldSettings()->LightmassSettings.NumIndirectLightingBounces=1;World->GetWorldSettings()->LightmassSettings.NumSkyLightingBounces=0;World->GetWorldSettings()->LightmassSettings.VolumeLightingMethod=VLM_SparseVolumeLightingSamples;
    UStaticMesh* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));if(!Cube)return false;
    for(int I=0;I<2;++I){auto* A=World->SpawnActor<AStaticMeshActor>();A->SetActorLocation(FVector(0,0,I?100:-50));A->SetActorScale3D(I?FVector(1,1,2):FVector(10,10,1));auto* C=A->GetStaticMeshComponent();C->SetStaticMesh(Cube);C->SetMobility(EComponentMobility::Static);C->bOverrideLightMapRes=true;C->OverriddenLightMapRes=16;}
    auto* Sun=World->SpawnActor<ADirectionalLight>();Sun->SetActorRotation(FRotator(-45,-30,0));Sun->GetLightComponent()->SetMobility(EComponentMobility::Stationary);Sun->GetLightComponent()->SetIntensity(5);
    auto* Sky=World->SpawnActor<ASkyLight>();Sky->GetLightComponent()->SetMobility(EComponentMobility::Static);
    auto* M=World->SpawnActor<AGILightingStateManager>();M->AddAllLoadedLights();M->TrainingBatchName=TEXT("Automation_Training");
    M->FunctionalStates.bEnabled=false;M->GenerateRandomTrainingStates();TestEqual(TEXT("Default 16-state plan"),M->TrainingStates.Num(),16);
    int Validation=0;for(const auto& S:M->TrainingStates)Validation+=S.bValidation;TestEqual(TEXT("Default four validation states"),Validation,4);
    const FTransform First=M->TrainingStates[0].State.Lights[0].WorldTransform;M->FunctionalStates.bEnabled=false;M->GenerateRandomTrainingStates();TestTrue(TEXT("Seed reproduces plan"),First.Equals(M->TrainingStates[0].State.Lights[0].WorldTransform));
    TestEqual(TEXT("Generating plan does not change sky mobility"),Sky->GetLightComponent()->Mobility.GetValue(),EComponentMobility::Static);
    M->TrainingStateCount=3;M->ValidationStateCount=1;M->FunctionalStates.bEnabled=false;M->GenerateRandomTrainingStates();
    // Exercise the long functional label that previously broke nested raw export.
    M->TrainingStates[0].State.StateId=TEXT("Functional_Single_000_Light Source_LightComponent0");
    M->StartTrainingBatch();
    if(!TestTrue(TEXT("Batch starts"),M->TrainingBatchStatus.StartsWith(TEXT("Starting batch")))){AddError(M->LastOperation);return false;}
    ADD_LATENT_AUTOMATION_COMMAND(FGIWaitTraining(this,M));return true;
}
#endif
