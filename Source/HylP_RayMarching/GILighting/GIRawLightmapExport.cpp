#include "GINativeLightFeatures.h"
#include "GILightingStateManager.h"
#include "GIBuildProvenance.h"
#include "GICapturePaths.h"

#if WITH_EDITOR
#include "Components/LightComponent.h"
#include "Components/SkyLightComponent.h"
#include "RenderingThread.h"
#include "Editor.h"
#include "Engine/Level.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/WorldSettings.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "JsonObjectConverter.h"
#include "LightingBuildOptions.h"
#include "Lightmass/RawLightmapCapture.h"
#include "Misc/PackageName.h"
#include "UObject/StrongObjectPtr.h"
#include "Misc/EngineVersion.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "ScopedTransaction.h"
#include "Misc/ScopeExit.h"
#include "Internationalization/Regex.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/MemoryReader.h"

namespace GIRawExport
{
DEFINE_LOG_CATEGORY_STATIC(LogRawPreprocess, Log, All);
bool SaveJson(const TSharedRef<FJsonObject>& Object, const FString& Filename)
{
    FString Text;
    return FJsonSerializer::Serialize(Object, TJsonWriterFactory<>::Create(&Text))
        && FFileHelper::SaveStringToFile(Text, *Filename, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}

bool LoadJson(const FString& Filename, TSharedPtr<FJsonObject>& Object)
{
    FString Text;
    return FFileHelper::LoadFileToString(Text, *Filename)
        && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Object) && Object.IsValid();
}
}
#endif

void AGILightingStateManager::BeginDestroy()
{
#if WITH_EDITOR
    FTSTicker::GetCoreTicker().RemoveTicker(TrainingTicker);
    bTrainingBatchRunning=false;
    ClearPendingRawExport();
#endif
    Super::BeginDestroy();
}

#if WITH_EDITOR
void AGILightingStateManager::ClearPendingRawExport()
{
    FTSTicker::GetCoreTicker().RemoveTicker(RawCaptureTicker);
    RawCaptureTicker.Reset();
    if (RawLightmapCapture::IsActive() && RawLightmapCapture::GetRoot() == LastRawExportDirectory)
        RawLightmapCapture::End(false);
    FEditorDelegates::OnLightingBuildFailed.Remove(RawBuildFailedHandle);
    FEditorDelegates::OnLightingBuildSucceeded.Remove(RawBuildSucceededHandle);
    RawBuildFailedHandle.Reset();
    RawBuildSucceededHandle.Reset();
}

void AGILightingStateManager::OnRawBuildFailed()
{
    bRawCaptureFailed = true;
}

bool AGILightingStateManager::PollRawCapture(float DeltaTime)
{
    if (!RawLightmapCapture::IsActive() || RawLightmapCapture::GetRoot() != LastRawExportDirectory) return false;
    RawExportProgress = RawLightmapCapture::GetProgressText();
    if (bRawWorldPartitionRunning || GEditor->IsLightingBuildCurrentlyRunning()) return true;
    const bool bComplete = RawLightmapCapture::End(!bRawCaptureFailed && !GEditor->GetMapBuildCancelled());
    RawExportProgress = RawLightmapCapture::GetProgressText();
    FEditorDelegates::OnLightingBuildFailed.Remove(RawBuildFailedHandle);
    RawBuildFailedHandle.Reset();
    Report((bComplete ? TEXT("Capture complete: ") : TEXT("Capture incomplete; inspect capture.log: ")) + LastRawExportDirectory, bComplete);
    if(bComplete)
    {
        const FString Completion=LastOperation;
        ValidateLastRawExport();
        if(PairingStatus==TEXT("Verified"))
        {
            LastOperation=Completion+TEXT("\n")+PairingDetails;
            FString IdentityError;
            if(!GIBuildProvenance::RecordCapture(GetWorld(),LastRawExportDirectory,IdentityError))LastOperation+=TEXT("\nBuild identity record failed: ")+IdentityError;
        }
    }
    else
    {
        PairingStatus=TEXT("Failed");PairingDetails=LastOperation;
        PairingCheckedDirectory=LastRawExportDirectory;
    }
    return false;
}

bool AGILightingStateManager::WriteRawCaptureSnapshot(FString& OutError)
{
    if(bTrainingBatchRunning)
    {
        if(!FrozenTrainingStates.IsValidIndex(TrainingNextState)||!TryApplyState(FrozenTrainingStates[TrainingNextState].State,OutError)) return false;
        GetWorld()->SendAllEndOfFrameUpdates();
        USkyLightComponent::UpdateSkyCaptureContents(GetWorld());
        FlushRenderingCommands();
    }
    FGILightingState Captured;
    if (!TryCaptureScene(Captured, OutError)) return false;
    TMap<FName, ULightComponentBase*> Lights;
    if (!ResolveBindings(Lights, OutError)) return false;
    TSet<ULightComponentBase*> Bound;
    for (const auto& Pair : Lights) Bound.Add(Pair.Value);
    for (TActorIterator<AActor> It(GetWorld()); It; ++It)
    {
        TInlineComponentArray<ULightComponentBase*> Components(*It);
        for (ULightComponentBase* Light : Components)
        {
            if (!Light->bAffectsWorld) continue;
            if (!Bound.Contains(Light))
            {
                OutError = FString::Printf(TEXT("Untracked active light: %s. Add it to Bindings."), *Light->GetPathName());
                return false;
            }
        }
    }
    // Validate every binding before changing the scene. SkyLight derives directly
    // from ULightComponentBase and intentionally keeps its configured mobility.
    TArray<TSharedPtr<FJsonValue>> MobilityChanges;
    {
        FScopedTransaction Transaction(NSLOCTEXT("GIRawExport", "PrepareLights", "Prepare lights for CPU Lightmass capture"));
        for (const auto& Pair : Lights)
        {
            ULightComponent* Light = Cast<ULightComponent>(Pair.Value);
            if (!Light || !Light->bAffectsWorld || Light->Mobility == EComponentMobility::Stationary) continue;
            const FString Previous = Light->Mobility == EComponentMobility::Static ? TEXT("Static") : TEXT("Movable");
            Light->GetOwner()->Modify();
            Light->Modify();
            Light->SetMobility(EComponentMobility::Stationary);
            Light->MarkPackageDirty();
            UE_LOG(GIRawExport::LogRawPreprocess, Display, TEXT("Preprocess %s: %s -> Stationary"), *Light->GetPathName(), *Previous);
            TSharedRef<FJsonObject> Change = MakeShared<FJsonObject>();
            Change->SetStringField(TEXT("component"), Light->GetPathName());
            Change->SetStringField(TEXT("before"), Previous);
            Change->SetStringField(TEXT("after"), TEXT("Stationary"));
            MobilityChanges.Add(MakeShared<FJsonValueObject>(Change));
        }
        if (MobilityChanges.IsEmpty()) Transaction.Cancel();
    }
    // Snapshot the actual solver inputs AFTER preprocessing.
    if (!TryCaptureScene(Captured, OutError)) return false;
    TSharedRef<FJsonObject> Snapshot = MakeShared<FJsonObject>();
    Snapshot->SetArrayField(TEXT("mobility_preprocess"), MobilityChanges);
    TSharedRef<FJsonObject> State = MakeShared<FJsonObject>();
    FJsonObjectConverter::UStructToJsonObject(FGILightingState::StaticStruct(), &Captured, State, 0, 0);
    Snapshot->SetNumberField(TEXT("schema_version"), 2);
    Snapshot->SetObjectField(TEXT("lighting_state"), State);
    TSharedPtr<FJsonObject> NativeFeatures;
    if(!GINativeLightFeatures::FromState(Captured,NativeFeatures,OutError))return false;
    Snapshot->SetObjectField(TEXT("native_light_features"),NativeFeatures);
    Snapshot->SetStringField(TEXT("source_asset"), GetPathNameSafe(StateAsset));
    Snapshot->SetStringField(TEXT("engine_version"), FEngineVersion::Current().ToString());
    Snapshot->SetStringField(TEXT("captured_utc"), FDateTime::UtcNow().ToIso8601());
    Snapshot->SetNumberField(TEXT("quality"), RawExportQuality);
    Snapshot->SetBoolField(TEXT("stationary_direct_lights_validated"), true);
    Snapshot->SetBoolField(TEXT("world_partition"), GetWorld()->IsPartitionedWorld());
    Snapshot->SetStringField(TEXT("quantity"), TEXT("UE_lightmap_coefficients_pre_quantization"));
    Snapshot->SetStringField(TEXT("scope"), TEXT("All texture solve mappings in the build scope. WP uses builder data-layer policy, EntireWorld loading, surface solve and deferred finalize. No VLM sample conversion."));
    Snapshot->SetStringField(TEXT("asset_provenance"), TEXT("Asset references are not frozen copies. Per-mapping solver geometry is archived; version material and sky assets separately."));
    TArray<TSharedPtr<FJsonValue>> BindingSnapshots;
    for (const FGILightBinding& Binding : Bindings)
    {
        TSharedRef<FJsonObject> Item = MakeShared<FJsonObject>();
        Item->SetStringField(TEXT("light_id"), Binding.LightId.ToString());
        Item->SetStringField(TEXT("actor"), Binding.Actor.ToSoftObjectPath().ToString());
        Item->SetStringField(TEXT("component"), Binding.ComponentName.ToString());
        BindingSnapshots.Add(MakeShared<FJsonValueObject>(Item));
    }
    Snapshot->SetArrayField(TEXT("bindings"), BindingSnapshots);
    if (!GIRawExport::SaveJson(Snapshot, FPaths::Combine(LastRawExportDirectory, TEXT("state.json"))))
    {
        OutError = TEXT("Cannot save actual lighting-state snapshot.");
        return false;
    }
    Modify();
    WorkingState = MoveTemp(Captured);
    MarkPackageDirty();
    return true;
}
#endif

void AGILightingStateManager::BuildCPUAndExportRaw()
{
#if WITH_EDITOR
    FString Error;
    if (!CheckEditorWorld(Error)) { Report(Error, false); return; }
    if (RawLightmapCapture::IsActive()) { Report(TEXT("Another raw capture is active."), false); return; }
    IConsoleVariable* AllowStatic = IConsoleManager::Get().FindConsoleVariable(TEXT("r.AllowStaticLighting"));
    if ((AllowStatic && AllowStatic->GetInt() == 0) || GetWorld()->GetWorldSettings()->bForceNoPrecomputedLighting)
    {
        Report(TEXT("Enable static lighting and disable Force No Precomputed Lighting first."), false);
        return;
    }
    if (RawExportQuality >= Quality_MAX || WorkingState.StateId.IsNone())
    {
        Report(TEXT("Choose a valid quality and non-empty State ID."), false);
        return;
    }
    const bool bWP = GetWorld()->IsPartitionedWorld();
    if (bWP && !FPackageName::DoesPackageExist(GetWorld()->GetPackage()->GetName()))
    {
        Report(TEXT("Save the World Partition map before capture. Its builder saves lighting packages and the map."), false);
        return;
    }
    const FString CaptureRoot=bTrainingBatchRunning?TrainingBatchDirectory/TEXT("Captures"):FPaths::ProjectSavedDir()/TEXT("GIRawLightmaps");
    FString CaptureDirectory;
    if (!GICapturePaths::PrepareDirectory(CaptureRoot, WorkingState.StateId.ToString(), CaptureDirectory, Error))
    {
        RawExportProgress = TEXT("Preflight failed; lighting build was not started.");
        Report(Error, false);
        return;
    }
    ClearPendingRawExport();
    Modify();
    LastRawExportDirectory = CaptureDirectory;
    MarkPackageDirty();
    if (!RawLightmapCapture::Begin(LastRawExportDirectory, Error)) { Report(Error, false); return; }
    GIBuildProvenance::Invalidate(GetWorld());
    PairingStatus=TEXT("Capturing - not verified");PairingDetails.Empty();PairingCaptureId.Empty();PairingCheckedAtUtc.Empty();
    PairingCheckedDirectory=LastRawExportDirectory;
    PairingMappingCount=PairingHQTextureCount=PairingMipCount=0;
    bRawCaptureFailed = false;
    RawBuildFailedHandle = FEditorDelegates::OnLightingBuildFailed.AddUObject(this, &AGILightingStateManager::OnRawBuildFailed);
    if (bWP)
    {
        // Builder GC must not collect the manager executing this synchronous capture.
        TStrongObjectPtr<AGILightingStateManager> KeepAlive(this);
        bRawWorldPartitionRunning = true;
        const bool bBuilt = RawLightmapCapture::RunWorldPartition(GetWorld(), RawExportQuality, [this, &Error](UWorld*)
        {
            // Discovery and snapshot happen AFTER WP/DataLayer/LevelInstance loading.
            AddAllLoadedLights();
            const bool bReady = WriteRawCaptureSnapshot(Error);
            if (!bReady) Report(Error, false);
            return bReady;
        });
        bRawWorldPartitionRunning = false;
        bRawCaptureFailed |= !bBuilt;
        PollRawCapture(0);
        if (!Error.IsEmpty()) Report(Error + TEXT(" Log: ") + LastRawExportDirectory + TEXT("/capture.log"), false);
        return;
    }
    if (!WriteRawCaptureSnapshot(Error))
    {
        bRawCaptureFailed = true;
        Report(Error, false);
        PairingStatus=TEXT("Failed");PairingDetails=LastOperation;
        ClearPendingRawExport();
        return;
    }
    FLightingBuildOptions Options;
    Options.QualityLevel = RawExportQuality;
    Options.bUseErrorColoring = false;
    GEditor->BuildLighting(Options);
    RawCaptureTicker = FTSTicker::GetCoreTicker().AddTicker(
        FTickerDelegate::CreateUObject(this, &AGILightingStateManager::PollRawCapture), 0.25f);
    RawExportProgress = RawLightmapCapture::GetProgressText();
    Report(TEXT("CPU capture started. Progress: Raw Export Progress; log: ") + LastRawExportDirectory + TEXT("/capture.log"), true);
#endif
}

void AGILightingStateManager::ValidateLastRawExport()
{
#if WITH_EDITOR
    FString Error;
    if (!CheckEditorWorld(Error)) { Report(Error, false); return; }
    if (LastRawExportDirectory.IsEmpty()) { Report(TEXT("No raw export directory recorded."), false); return; }
    if (RawLightmapCapture::IsActive() && RawLightmapCapture::GetRoot() == LastRawExportDirectory)
        PollRawCapture(0);
    PairingStatus=TEXT("Checking");PairingCheckedDirectory=LastRawExportDirectory;
    PairingCaptureId.Empty();PairingMappingCount=PairingHQTextureCount=PairingMipCount=0;
    bool PairingVerified=false,RawOnlyVerified=false;
    ON_SCOPE_EXIT
    {
        PairingStatus=PairingVerified?TEXT("Verified"):RawOnlyVerified?TEXT("Raw only - no native pairing"):TEXT("Failed");
        PairingDetails=LastOperation;
        PairingCheckedAtUtc=FDateTime::UtcNow().ToIso8601();
    };
    TSharedPtr<FJsonObject> Session;
    FString SessionStatus;
    const TArray<TSharedPtr<FJsonValue>>* Jobs = nullptr;
    if (!GIRawExport::LoadJson(FPaths::Combine(LastRawExportDirectory, TEXT("session.json")), Session)
        || !Session->TryGetStringField(TEXT("status"), SessionStatus) || SessionStatus != TEXT("complete")
        || !Session->TryGetArrayField(TEXT("jobs"), Jobs))
    {
        Report(TEXT("Capture session is missing, incomplete, or cancelled. Inspect session.json and capture.log."), false);
        return;
    }
    TArray<FString> Results;
    for (const TSharedPtr<FJsonValue>& JobValue : *Jobs)
    {
        const TSharedPtr<FJsonObject> Job = JobValue->AsObject();
        FString Id, JobStatus;
        FGuid Guid;
        if (!Job || !Job->TryGetStringField(TEXT("job"), Id) || !FGuid::ParseExact(Id, EGuidFormats::Digits, Guid)
            || !Job->TryGetStringField(TEXT("status"), JobStatus) || JobStatus != TEXT("complete"))
        {
            Report(TEXT("Invalid or incomplete registered solve stage."), false);
            return;
        }
        Results.Add(FPaths::Combine(LastRawExportDirectory, Id, TEXT("result.json")));
    }
    if (Results.IsEmpty())
    {
        Report(TEXT("No completion marker found. The build has not completed or did not start successfully."), false);
        return;
    }
    int32 Verified = 0;
    TSet<FString> ExpectedPairKeys;
    for (const FString& ResultFile : Results)
    {
        TSharedPtr<FJsonObject> Result;
        FString Status;
        double Expected = 0;
        const TArray<TSharedPtr<FJsonValue>>* Mappings = nullptr;
        if (!GIRawExport::LoadJson(ResultFile, Result) || !Result->TryGetStringField(TEXT("status"), Status)
            || Status != TEXT("complete") || !Result->TryGetNumberField(TEXT("expected_mappings"), Expected)
            || !Result->TryGetArrayField(TEXT("mappings"), Mappings) || Expected < 0 || Expected != Mappings->Num())
        {
            Report(TEXT("Incomplete or invalid archive: ") + ResultFile, false);
            return;
        }
        for (const TSharedPtr<FJsonValue>& Value : *Mappings)
        {
            FString Id;
            FGuid Guid;
            if (!Value->TryGetString(Id) || !FGuid::ParseExact(Id, EGuidFormats::Digits, Guid))
            {
                Report(TEXT("Invalid mapping ID in completion marker."), false);
                return;
            }
            const FString Stem = FPaths::Combine(FPaths::GetPath(ResultFile), Id);
            const FString PairKey=FPaths::GetCleanFilename(FPaths::GetPath(ResultFile))/Id;
            if(ExpectedPairKeys.Contains(PairKey)) {Report(TEXT("Duplicate raw mapping."),false);return;}
            ExpectedPairKeys.Add(PairKey);
            TSharedPtr<FJsonObject> Meta;
            TArray<uint8> Bytes;
            FString Hash;
            double Size = 0;
            if (!GIRawExport::LoadJson(Stem + TEXT(".json"), Meta)
                || !Meta->TryGetStringField(TEXT("md5"), Hash) || !Meta->TryGetNumberField(TEXT("bytes"), Size)
                || !FFileHelper::LoadFileToArray(Bytes, *(Stem + TEXT(".giraw")))
                || Size != Bytes.Num() || FMD5::HashBytes(Bytes.GetData(), Bytes.Num()) != Hash)
            {
                Report(TEXT("Missing or damaged mapping: ") + Stem, false);
                return;
            }
            ++Verified;
        }
    }
    FString CaptureId;
    PairingMappingCount=Verified;
    if (Session->TryGetStringField(TEXT("capture_id"), CaptureId))
    {
        const FString NativeDir = LastRawExportDirectory / TEXT("NativeHQ");
        TSharedPtr<FJsonObject> Native;
        FString Hash;
        bool Paired = false;
        if (!Session->TryGetBoolField(TEXT("native_hq_paired"), Paired) || !Paired
            || !Session->TryGetStringField(TEXT("native_hq_manifest_md5"), Hash)
            || LexToString(FMD5Hash::HashFile(*(NativeDir / TEXT("manifest.json")))) != Hash
            || !GIRawExport::LoadJson(NativeDir / TEXT("manifest.json"), Native)
            || Native->GetStringField(TEXT("status")) != TEXT("complete")
            || Native->GetStringField(TEXT("capture_id")) != CaptureId
            || Native->GetArrayField(TEXT("mappings")).Num() != Verified)
        { Report(TEXT("Native HQ pairing manifest is missing, mismatched or corrupt."), false); return; }
        for (const auto& Value : Native->GetArrayField(TEXT("textures")))
        {
            const auto Texture = Value->AsObject();
            ++PairingHQTextureCount;
            if (LexToString(FMD5Hash::HashFile(*(NativeDir / Texture->GetStringField(TEXT("source_mip0_file"))))) != Texture->GetStringField(TEXT("source_mip0_md5")))
            { Report(TEXT("Native HQ source texture is missing or corrupt."), false); return; }
            for (const auto& MipValue : Texture->GetArrayField(TEXT("platform_mips")))
            {
                const auto Mip = MipValue->AsObject();
                ++PairingMipCount;
                if (IFileManager::Get().FileSize(*(NativeDir / Mip->GetStringField(TEXT("file")))) != int64(Mip->GetNumberField(TEXT("bytes")))
                    || LexToString(FMD5Hash::HashFile(*(NativeDir / Mip->GetStringField(TEXT("file"))))) != Mip->GetStringField(TEXT("md5")))
                { Report(TEXT("Native HQ platform mip is missing or corrupt."), false); return; }
            }
        }
        for (const auto& Value : Native->GetArrayField(TEXT("raw_jobs")))
        {
            const auto Job = Value->AsObject();
            if (LexToString(FMD5Hash::HashFile(*(LastRawExportDirectory / Job->GetStringField(TEXT("job")) / TEXT("result.json")))) != Job->GetStringField(TEXT("result_md5")))
            { Report(TEXT("Paired raw job changed after native capture."), false); return; }
        }
        TSet<FString> PairedMappings;
        for (const auto& Value : Native->GetArrayField(TEXT("mappings")))
        {
            const auto Mapping = Value->AsObject();
            const FString Key = Mapping->GetStringField(TEXT("raw_job")) / Mapping->GetStringField(TEXT("raw_mapping"));
            const FString Stem = LastRawExportDirectory / Key;
            if (!ExpectedPairKeys.Contains(Key) || PairedMappings.Contains(Key)
                || LexToString(FMD5Hash::HashFile(*(Stem + TEXT(".json")))) != Mapping->GetStringField(TEXT("raw_metadata_md5"))
                || LexToString(FMD5Hash::HashFile(*(Stem + TEXT(".giraw")))) != Mapping->GetStringField(TEXT("raw_md5")))
            { Report(TEXT("Native HQ references duplicated, changed or missing raw mapping."), false); return; }
            PairedMappings.Add(Key);
        }
        PairingVerified=true;PairingCaptureId=CaptureId;
    }
    else RawOnlyVerified=true;
    Report(FString::Printf(TEXT("Verified %d raw mappings. Files are pre-quantization coefficients, not E/pi training labels. %s"),
        Verified, *LastRawExportDirectory), true);
    if(PairingVerified) LastOperation+=FString::Printf(TEXT("\nNative HQ pairing verified: %d textures, %d mips; capture %s. Integrity only, NOT lighting accuracy validation."),PairingHQTextureCount,PairingMipCount,*PairingCaptureId);
    else LastOperation+=TEXT("\nNo native HQ pairing record; not eligible for paired comparison.");
#endif
}

void AGILightingStateManager::ValidateLatestCapturePairing()
{
#if WITH_EDITOR
    FString Error;
    if(!CheckEditorWorld(Error) || RawLightmapCapture::IsActive())
    {Report(Error.IsEmpty()?TEXT("Wait for the active capture to finish."):Error,false);return;}
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GIRawLightmaps"));
    TArray<FString> Names;IFileManager::Get().FindFiles(Names,*(Root/TEXT("*")),false,true);
    const FRegexPattern Pattern(TEXT("^.+_([0-9]{8}_[0-9]{6})_[0-9A-Fa-f]{32}$"));
    FString Latest,Stamp;
    for(const FString& Name:Names)
    {
        if(Name.StartsWith(TEXT("Automation_"))) continue;
        FRegexMatcher Match(Pattern,Name);
        if(!Match.FindNext()) continue;
        const FString Candidate=Root/Name;
        if(!IFileManager::Get().FileExists(*(Candidate/TEXT("capture.log")))) continue;
        const FString Time=Match.GetCaptureGroup(1);
        if(Latest.IsEmpty() || Time>Stamp || (Time==Stamp && Candidate>Latest)) {Latest=Candidate;Stamp=Time;}
    }
    if(Latest.IsEmpty())
    {
        PairingStatus=TEXT("Not found");PairingCheckedDirectory.Empty();PairingCaptureId.Empty();PairingCheckedAtUtc.Empty();
        PairingMappingCount=PairingHQTextureCount=PairingMipCount=0;
        Report(TEXT("No raw capture found in Saved/GIRawLightmaps."),false);PairingDetails=LastOperation;return;
    }
    Modify();LastRawExportDirectory=Latest;MarkPackageDirty();ValidateLastRawExport();
#endif
}
