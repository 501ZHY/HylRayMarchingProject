#if WITH_EDITOR && WITH_DEV_AUTOMATION_TESTS

#include "GILightingStateManager.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/PointLightComponent.h"
#include "Components/RectLightComponent.h"
#include "Components/SpotLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Engine/DirectionalLight.h"
#include "Engine/PointLight.h"
#include "Engine/RectLight.h"
#include "Engine/SkyLight.h"
#include "Engine/SpotLight.h"
#include "Engine/World.h"
#include "Editor.h"
#include "Misc/AutomationTest.h"
#include "Serialization/ObjectReader.h"
#include "Serialization/ObjectWriter.h"
#include "Tests/AutomationEditorCommon.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/StaticMesh.h"
#include "Components/StaticMeshComponent.h"
#include "GameFramework/WorldSettings.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/MemoryReader.h"
#include "FileHelpers.h"
#include "Misc/PackageName.h"
#include "WorldPartition/WorldPartition.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGILightingStateRoundTripTest, "Hyl.GILighting.StateRoundTrip",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FGILightingStateRoundTripTest::RunTest(const FString& Parameters)
{
    UWorld* World = FAutomationEditorCommonUtils::CreateNewMap();
    AGILightingStateManager* Manager = World->SpawnActor<AGILightingStateManager>();
    TArray<AActor*> Actors;
    Actors.Add(World->SpawnActor<ADirectionalLight>());
    Actors.Add(World->SpawnActor<APointLight>());
    Actors.Add(World->SpawnActor<ASpotLight>());
    Actors.Add(World->SpawnActor<ARectLight>());
    Actors.Add(World->SpawnActor<ASkyLight>());

    // Capture native Static and Stationary components, not just runtime-settable Movable lights.
    for (int32 Index = 0; Index < Actors.Num(); ++Index)
    {
        AActor* Actor = Actors[Index];
        ULightComponentBase* Light = Actor->FindComponentByClass<ULightComponentBase>();
        Light->SetMobility(Index == 4 ? EComponentMobility::Stationary : EComponentMobility::Static);
        Actor->SetActorLocation(FVector(Index * 100.0, 20, 30));
        Actor->SetActorRotation(FRotator(-35, Index * 15.0, 0));
        Light->Intensity = 2.0f + Index;
        Light->LightColor = FColor(200, 150, 100);
        Light->IndirectLightingIntensity = 1.25f;
        Light->CastShadows = Index != 1;
        Light->bAffectsWorld = Index != 2;
        if (ULightComponent* Direct = Cast<ULightComponent>(Light))
        {
            Direct->bUseTemperature = true;
            Direct->Temperature = 4500.0f;
        }
        if (ULocalLightComponent* Local = Cast<ULocalLightComponent>(Light))
        {
            Local->IntensityUnits = ELightUnits::Candelas;
            Local->AttenuationRadius = 4321.0f;
        }
        if (USpotLightComponent* Spot = Cast<USpotLightComponent>(Light))
        {
            Spot->InnerConeAngle = 15;
            Spot->OuterConeAngle = 40;
        }
        if (URectLightComponent* Rect = Cast<URectLightComponent>(Light))
        {
            Rect->SourceWidth = 123;
            Rect->SourceHeight = 234;
        }
        if (USkyLightComponent* Sky = Cast<USkyLightComponent>(Light))
        {
            Sky->SourceCubemapAngle = 45;
            Sky->bLowerHemisphereIsBlack = false;
            Sky->LowerHemisphereColor = FLinearColor(0.1, 0.2, 0.3);
        }
        FGILightBinding& Binding = Manager->Bindings.AddDefaulted_GetRef();
        Binding.LightId = FName(*FString::Printf(TEXT("Light%d"), Index));
        Binding.Actor = Actor;
        Binding.ComponentName = Light->GetFName();
    }

    FGILightingState Original;
    FString Error;
    if (!TestTrue(TEXT("Capture all five kinds"), Manager->TryCaptureScene(Original, Error))) { AddError(Error); return false; }
    TestEqual(TEXT("All five lights captured"), Original.Lights.Num(), 5);

    // Exercise actual UObject property serialization used by Data Assets.
    UGILightingStateDataAsset* Source = NewObject<UGILightingStateDataAsset>();
    Source->State = Original;
    TArray<uint8> Bytes;
    FObjectWriter Writer(Source, Bytes);
    UGILightingStateDataAsset* Restored = NewObject<UGILightingStateDataAsset>();
    FObjectReader Reader(Restored, Bytes);
    TestEqual(TEXT("Serialized state count"), Restored->State.Lights.Num(), 5);
    Manager->StateAsset = Restored;
    Manager->LoadDataAsset();
    TestEqual(TEXT("Load copies working state"), Manager->WorkingState.Lights.Num(), 5);

    for (AActor* Actor : Actors)
    {
        ULightComponentBase* Light = Actor->FindComponentByClass<ULightComponentBase>();
        Light->Intensity = 999;
        Light->LightColor = FColor::Blue;
        Light->bAffectsWorld = !Light->bAffectsWorld;
        Actor->SetActorRotation(FRotator::ZeroRotator);
    }
    if (!TestTrue(TEXT("Apply all five kinds"), Manager->TryApplyState(Restored->State, Error))) { AddError(Error); return false; }
    FGILightingState Recaptured;
    if (!TestTrue(TEXT("Recapture"), Manager->TryCaptureScene(Recaptured, Error))) { AddError(Error); return false; }
    for (int32 Index = 0; Index < Original.Lights.Num(); ++Index)
    {
        const FGILightStateEntry& A = Original.Lights[Index];
        const FGILightStateEntry& B = Recaptured.Lights[Index];
        TestTrue(TEXT("Transform round trip"), A.WorldTransform.Equals(B.WorldTransform, 0.001));
        FGILightStateEntry Comparable = B;
        Comparable.WorldTransform = A.WorldTransform; // Quaternion roundoff is checked above.
        TestTrue(FString::Printf(TEXT("Every stored field round trips for kind %d"), Index),
            FGILightStateEntry::StaticStruct()->CompareScriptStruct(&A, &Comparable, 0));
    }
    GEditor->UndoTransaction();
    for (AActor* Actor : Actors)
    {
        TestEqual(TEXT("Undo restores previous light intensity"),
            Actor->FindComponentByClass<ULightComponentBase>()->Intensity, 999.0f);
    }
    GEditor->RedoTransaction();
    for (int32 Index = 0; Index < Actors.Num(); ++Index)
    {
        TestEqual(TEXT("Redo restores captured light intensity"),
            Actors[Index]->FindComponentByClass<ULightComponentBase>()->Intensity, Original.Lights[Index].Common.Intensity);
    }
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGILightingStateValidationTest, "Hyl.GILighting.ValidationAndBindings",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FGILightingStateValidationTest::RunTest(const FString& Parameters)
{
    UWorld* World = FAutomationEditorCommonUtils::CreateNewMap();
    AGILightingStateManager* Manager = World->SpawnActor<AGILightingStateManager>();
    APointLight* First = World->SpawnActor<APointLight>();
    World->SpawnActor<ASpotLight>();
    Manager->AddAllLoadedLights();
    const int32 Count = Manager->Bindings.Num();
    Manager->AddAllLoadedLights();
    TestEqual(TEXT("Discovery does not duplicate bindings"), Manager->Bindings.Num(), Count);
    FGILightingState State;
    FString Error;
    if (!TestTrue(TEXT("Initial capture"), Manager->TryCaptureScene(State, Error))) { AddError(Error); return false; }
    const float Before = First->GetLightComponent()->Intensity;
    State.Lights[0].Common.Intensity = 8888;
    State.Lights.Last().LightId = TEXT("MissingBinding");
    TestFalse(TEXT("Missing binding rejected"), Manager->TryApplyState(State, Error));
    TestEqual(TEXT("Failed validation changes no lights"), First->GetLightComponent()->Intensity, Before);

    Manager->TryCaptureScene(State, Error);
    State.Lights.Last().Kind = EGILightKind::Sky;
    TestFalse(TEXT("Wrong component kind rejected"), Manager->TryApplyState(State, Error));
    const FGILightBinding Duplicate = Manager->Bindings[0];
    Manager->Bindings.Add(Duplicate);
    TestFalse(TEXT("Duplicate binding rejected"), Manager->TryCaptureScene(State, Error));
    Manager->Bindings.Pop();
    Manager->Bindings[0].Actor.Reset();
    TestFalse(TEXT("Missing/unloaded actor rejected"), Manager->TryCaptureScene(State, Error));
    return true;
}

class FGIRawBakeCompletion : public IAutomationLatentCommand
{
public:
    FGIRawBakeCompletion(FAutomationTestBase* InTest, AGILightingStateManager* InManager)
        : Test(InTest), Manager(InManager), Started(FPlatformTime::Seconds()) {}
    virtual bool Update() override
    {
        if (GEditor->IsLightingBuildCurrentlyRunning())
        {
            if (FPlatformTime::Seconds() - Started < 300.0) return false;
            GEditor->SetMapBuildCancelled(true);
            Test->AddError(TEXT("CPU Lightmass integration test timed out."));
            return true;
        }
        if (!Manager.IsValid()) { Test->AddError(TEXT("Export manager disappeared.")); return true; }
        Manager->ValidateLastRawExport();
        Test->TestTrue(TEXT("Complete archive validates"), Manager->LastOperation.StartsWith(TEXT("OK: Verified")));
        FString PairedJson;
        TSharedPtr<FJsonObject> Paired;
        FFileHelper::LoadFileToString(PairedJson, *(Manager->LastRawExportDirectory / TEXT("NativeHQ/manifest.json")));
        FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(PairedJson), Paired);
        Test->TestTrue(TEXT("Native HQ captured in same batch"), Paired && Paired->GetStringField(TEXT("status")) == TEXT("complete") && Paired->GetArrayField(TEXT("mappings")).Num() == 2);
        if(Paired && FParse::Param(FCommandLine::Get(),TEXT("GITestStreamedHQ")))
        {
            int32 DDCMips=0;
            for(const auto& Value:Paired->GetArrayField(TEXT("textures")))
                DDCMips+=Value->AsObject()->GetIntegerField(TEXT("mips_without_inline_bulk"));
            Test->TestTrue(TEXT("Exercised native HQ DDC mip loading"),DDCMips>0);
        }
        TArray<FString> Files;
        IFileManager::Get().FindFilesRecursive(Files, *Manager->LastRawExportDirectory, TEXT("*.giraw"), true, false);
        Test->TestTrue(TEXT("Actual solver returned raw lightmaps"), Files.Num() >= 2);
        for (const FString& File : Files)
        {
            TArray<uint8> Bytes;
            if (!FFileHelper::LoadFileToArray(Bytes, *File) || Bytes.Num() < 52)
            {
                Test->AddError(TEXT("Missing raw binary."));
                continue;
            }
            FMemoryReader Reader(Bytes);
            uint32 Magic, Version, Width, Height, Count, Stride, Padding, Triangles, UV;
            FGuid Guid;
            Reader << Magic << Version << Guid << Width << Height << Count << Stride << Padding << Triangles << UV;
            Test->TestEqual(TEXT("Magic"), Magic, 0x57415247u);
            Test->TestEqual(TEXT("Float coefficient count"), Count, 4u);
            Test->TestEqual(TEXT("Unquantized sample stride"), Stride, 65u);
            Test->TestEqual(TEXT("Full binary length"), int64(Bytes.Num()), 52 + int64(Width) * Height * 65 + int64(Triangles) * 172);
            int32 Mapped = 0;
            for (uint32 Sample = 0; Sample < Width * Height; ++Sample)
            {
                for (int32 Channel = 0; Channel < 16; ++Channel)
                {
                    float Value;
                    Reader << Value;
                    if (!FMath::IsFinite(Value)) { Test->AddError(TEXT("Non-finite raw coefficient.")); return true; }
                }
                uint8 Mask;
                Reader << Mask;
                Mapped += Mask != 0;
            }
            Test->TestTrue(TEXT("At least one mapped surface texel"), Mapped > 0);
        }
        return true;
    }
private:
    FAutomationTestBase* Test;
    TWeakObjectPtr<AGILightingStateManager> Manager;
    double Started;
};

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIRawBakeIntegrationTest, "Hyl.GILighting.RawBakeIntegration",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FGIRawBakeIntegrationTest::RunTest(const FString& Parameters)
{
    UWorld* World = FAutomationEditorCommonUtils::CreateNewMap();
    World->GetWorldSettings()->bForceNoPrecomputedLighting = false;
    World->GetWorldSettings()->LightmassSettings.NumIndirectLightingBounces = 1;
    World->GetWorldSettings()->LightmassSettings.NumSkyLightingBounces = 0;
    World->GetWorldSettings()->LightmassSettings.VolumeLightingMethod = VLM_SparseVolumeLightingSamples;
    UStaticMesh* Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
    if (!TestNotNull(TEXT("Engine cube mesh"), Cube)) return false;
    for (int32 Index = 0; Index < 2; ++Index)
    {
        AStaticMeshActor* Mesh = World->SpawnActor<AStaticMeshActor>();
        Mesh->SetActorLocation(FVector(0, 0, Index == 0 ? -50 : 100));
        Mesh->SetActorScale3D(Index == 0 ? FVector(10, 10, 1) : FVector(1, 1, 2));
        UStaticMeshComponent* Component = Mesh->GetStaticMeshComponent();
        Component->SetStaticMesh(Cube);
        Component->SetMobility(EComponentMobility::Static);
        Component->bOverrideLightMapRes = true;
        Component->OverriddenLightMapRes = FParse::Param(FCommandLine::Get(),TEXT("GITestStreamedHQ")) ? 512 : 16;
    }
    ADirectionalLight* Sun = World->SpawnActor<ADirectionalLight>();
    Sun->GetLightComponent()->SetMobility(EComponentMobility::Stationary);
    Sun->SetActorRotation(FRotator(-45, -30, 0));
    Sun->GetLightComponent()->Intensity = 5.0f;
    Sun->GetLightComponent()->SetMobility(EComponentMobility::Static);
    ARectLight* Rect = World->SpawnActor<ARectLight>();
    Rect->GetLightComponent()->SetMobility(EComponentMobility::Movable);
    ASkyLight* Sky = World->SpawnActor<ASkyLight>();
    Sky->GetLightComponent()->SetMobility(EComponentMobility::Static);
    AGILightingStateManager* Manager = World->SpawnActor<AGILightingStateManager>();
    Manager->WorkingState.StateId = TEXT("Automation_RawBake");
    Manager->AddAllLoadedLights();
    Manager->RawExportQuality = Quality_Preview;
    Manager->BuildCPUAndExportRaw();
    if (!TestTrue(TEXT("CPU build started"), Manager->LastOperation.StartsWith(TEXT("OK:")))) return false;
    TestEqual(TEXT("Static direct light preprocessed"), Sun->GetLightComponent()->Mobility.GetValue(), EComponentMobility::Stationary);
    TestEqual(TEXT("Movable rect light preprocessed"), Rect->GetLightComponent()->Mobility.GetValue(), EComponentMobility::Stationary);
    TestEqual(TEXT("Static sky preserved"), Sky->GetLightComponent()->Mobility.GetValue(), EComponentMobility::Static);
    ADD_LATENT_AUTOMATION_COMMAND(FGIRawBakeCompletion(this, Manager));
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIRawWPIntegrationTest, "Hyl.GILighting.WorldPartitionRawIntegration",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FGIRawWPIntegrationTest::RunTest(const FString& Parameters)
{
    UWorld* World = GEditor->NewMap(true);
    if (!TestTrue(TEXT("Partitioned fixture"), World->IsPartitionedWorld())) return false;
    World->GetWorldSettings()->bForceNoPrecomputedLighting = false;
    World->GetWorldSettings()->LightmassSettings.NumIndirectLightingBounces = 1;
    World->GetWorldSettings()->LightmassSettings.NumSkyLightingBounces = 0;
    World->GetWorldSettings()->LightmassSettings.VolumetricLightmapDetailCellSize = 200;
    UStaticMesh* Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
    if (!TestNotNull(TEXT("Cube fixture"), Cube)) return false;
    for (int32 Index = 0; Index < 2; ++Index)
    {
        AStaticMeshActor* Mesh = World->SpawnActor<AStaticMeshActor>();
        Mesh->SetActorLocation(FVector(Index * 200, 0, 0));
        Mesh->SetIsSpatiallyLoaded(Index != 0);
        UStaticMeshComponent* Component = Mesh->GetStaticMeshComponent();
        Component->SetStaticMesh(Cube);
        Component->SetMobility(EComponentMobility::Static);
        Component->bOverrideLightMapRes = true;
        Component->OverriddenLightMapRes = 16;
    }
    ADirectionalLight* Sun = World->SpawnActor<ADirectionalLight>();
    Sun->GetLightComponent()->SetMobility(EComponentMobility::Stationary);
    Sun->SetActorRotation(FRotator(-45, -30, 0));
    AGILightingStateManager* Manager = World->SpawnActor<AGILightingStateManager>();
    Manager->WorkingState.StateId = TEXT("Automation_WP");
    const FString TestMaps = FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("Automation/GIRawTestMaps/")));
    FPackageName::RegisterMountPoint(TEXT("/GIRawTests/"), TestMaps);
    const FString Folder = FPaths::Combine(TestMaps, FGuid::NewGuid().ToString());
    IFileManager::Get().MakeDirectory(*Folder, true);
    if (!TestTrue(TEXT("Save WP fixture"), FEditorFileUtils::SaveLevel(World->PersistentLevel, FPaths::Combine(Folder, TEXT("WP.umap"))))) return false;
    Manager->BuildCPUAndExportRaw();
    if (!TestTrue(TEXT("WP build completed"), Manager->LastOperation.StartsWith(TEXT("OK: Capture complete"))))
    {
        AddError(Manager->LastOperation);
        return false;
    }
    Manager->ValidateLastRawExport();
    TestTrue(TEXT("Whole capture validates"), Manager->LastOperation.StartsWith(TEXT("OK: Verified")));
    TestEqual(TEXT("Sun remains Stationary"), Sun->GetLightComponent()->Mobility.GetValue(), EComponentMobility::Stationary);
    FString Json;
    TSharedPtr<FJsonObject> Session;
    FFileHelper::LoadFileToString(Json, *FPaths::Combine(Manager->LastRawExportDirectory, TEXT("session.json")));
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Session);
    const TArray<TSharedPtr<FJsonValue>>* Jobs = nullptr;
    TestTrue(TEXT("Solve and finalize both registered"), Session && Session->TryGetArrayField(TEXT("jobs"), Jobs) && Jobs->Num() >= 2);
    return true;
}
#endif
