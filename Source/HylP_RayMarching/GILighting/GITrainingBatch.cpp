#include "GILightingStateManager.h"
#include "GITrainingArchive.h"
#if WITH_EDITOR
#include "GICPUHQComparison.h"
#include "GIGPUHQComparison.h"
#include "JsonObjectConverter.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Lightmass/RawLightmapCapture.h"
#include "Engine/World.h"
#include "GameFramework/WorldSettings.h"
#include "Editor.h"
#include "ScopedTransaction.h"

namespace GITraining
{
using namespace GITrainingArchive;
static FJson StateJson(const FGILightingState& State)
{FJson O=MakeShared<FJsonObject>();FJsonObjectConverter::UStructToJsonObject(FGILightingState::StaticStruct(),&State,O.ToSharedRef(),0,0);return O;}
static bool RandomState(const FGILightingState& Base,const FGIRandomLightSettings& Settings,int32 Seed,FGILightingState& Out,FString& Error)
{
    if(!FMath::IsFinite(Settings.IntensityMultiplierMin)||!FMath::IsFinite(Settings.IntensityMultiplierMax)||Settings.IntensityMultiplierMin<0||Settings.IntensityMultiplierMax<Settings.IntensityMultiplierMin||
        !FMath::IsFinite(Settings.SunPitchMin)||!FMath::IsFinite(Settings.SunPitchMax)||Settings.SunPitchMin<-89||Settings.SunPitchMax>89||Settings.SunPitchMin>Settings.SunPitchMax||
        !FMath::IsFinite(Settings.SunYawJitter)||Settings.SunYawJitter<0||Settings.SunYawJitter>180||!FMath::IsFinite(Settings.TemperatureMin)||!FMath::IsFinite(Settings.TemperatureMax)||Settings.TemperatureMin<1700||Settings.TemperatureMax>12000||Settings.TemperatureMax<Settings.TemperatureMin)
    {Error=TEXT("Invalid random light parameter ranges.");return false;}
    if((Settings.bRandomLocalOff&&(!FMath::IsFinite(Settings.LocalOffProbability)||Settings.LocalOffProbability<0||Settings.LocalOffProbability>1))||
        (Settings.bRandomLocalColor&&(!FMath::IsFinite(Settings.LocalColorSaturationMax)||Settings.LocalColorSaturationMax<0||Settings.LocalColorSaturationMax>1)))
    {Error=TEXT("Local-light off probability and color saturation must be in [0, 1].");return false;}
    for(FName Id:Settings.LightIds) if(!Base.Lights.ContainsByPredicate([&](const auto& L){return L.LightId==Id;})){Error=TEXT("Random light ID is not bound: ")+Id.ToString();return false;}
    Out=Base;FRandomStream R(Seed);int Changed=0;
    for(auto& L:Out.Lights)
    {
        if(!Settings.LightIds.IsEmpty()&&!Settings.LightIds.Contains(L.LightId)) continue;
        const bool Selected=L.Kind==EGILightKind::Directional?Settings.bDirectional:L.Kind==EGILightKind::Sky?Settings.bSky:Settings.bLocalLights;
        if(!Selected||!L.Common.bAffectsWorld) continue;
        ++Changed;L.Common.Intensity*=R.FRandRange(Settings.IntensityMultiplierMin,Settings.IntensityMultiplierMax);
        if(L.Kind==EGILightKind::Directional)
        {FRotator Rot=L.WorldTransform.Rotator();Rot.Pitch=R.FRandRange(Settings.SunPitchMin,Settings.SunPitchMax);Rot.Yaw+=R.FRandRange(-Settings.SunYawJitter,Settings.SunYawJitter);L.WorldTransform.SetRotation(Rot.Quaternion());}
        if(L.Kind!=EGILightKind::Sky)
        {L.Mobility=EComponentMobility::Stationary;if(Settings.bTemperature){L.Light.bUseTemperature=true;L.Light.Temperature=R.FRandRange(Settings.TemperatureMin,Settings.TemperatureMax);}}
        if(L.Kind!=EGILightKind::Directional&&L.Kind!=EGILightKind::Sky)
        {
            if(Settings.bRandomLocalOff&&R.FRand()<Settings.LocalOffProbability)L.Common.Intensity=0;
            if(Settings.bRandomLocalColor)
            {
                const float Hue=R.FRandRange(0.0f,359.0f),Saturation=R.FRandRange(0.0f,Settings.LocalColorSaturationMax);
                L.Common.LightColor=FLinearColor(Hue,Saturation,1.0f).HSVToLinearRGB().ToFColorSRGB();
                L.Light.bUseTemperature=false;
            }
        }
    }
    if(!Changed){Error=TEXT("No active lights selected for randomization. Enable their kinds or check Light IDs.");return false;}
    // Hours remain metadata: random light parameters do not drive sky blueprints.
    Out.Description=FString::Printf(TEXT("Random light sample, seed %d. TimeOfDayHours is metadata, not a solar trajectory."),Seed);
    return true;
}
static void Darken(FGILightStateEntry& Light)
{
    // Black emission also handles EV=0 and IES-driven brightness, for which
    // setting the numeric intensity to zero alone is not necessarily dark.
    Light.Common.Intensity=0;Light.Common.LightColor=FColor::Black;
}
static bool AddFunctional(const FGILightingState& Base,const FGIFunctionalLightSettings& Settings,TArray<FGITrainingState>& States,FString& Error)
{
    FGILightingState Dark=Base;for(auto& L:Dark.Lights)Darken(L);
    TArray<FGITrainingState> Added;
    auto Add=[&](FGILightingState State,const FString& Id,const FString& Purpose,FName LightId=NAME_None)
    {
        if(States.ContainsByPredicate([&](const auto& S){return S.State.StateId==FName(*Id);}))return;
        FString Input;FJsonSerializer::Serialize(StateJson(State)->GetArrayField(TEXT("lights")),TJsonWriterFactory<>::Create(&Input));
        auto Duplicate=[&](const FGITrainingState& S){FString Other;FJsonSerializer::Serialize(StateJson(S.State)->GetArrayField(TEXT("lights")),TJsonWriterFactory<>::Create(&Other));return Other==Input;};
        if(States.ContainsByPredicate(Duplicate)||Added.ContainsByPredicate(Duplicate))return;
        FGITrainingState S;S.State=MoveTemp(State);S.State.StateId=FName(*Id);S.State.Description=Purpose;
        S.Purpose=Purpose;S.SourceLightId=LightId;S.bValidation=false;Added.Add(MoveTemp(S));
    };
    Add(Dark,TEXT("Functional_Dark"),TEXT("All bound lights dark. Emissive materials, unbound lights and environment contribution may remain."));
    if(Settings.bReference)Add(Base,TEXT("Functional_Reference"),TEXT("Unmodified captured reference state."));
    auto Environment=Base;
    for(auto& L:Environment.Lights)if(L.Kind!=EGILightKind::Directional&&L.Kind!=EGILightKind::Sky)Darken(L);
    if(Settings.bLocalWithEnvironment)Add(Environment,TEXT("Functional_Environment"),TEXT("Reference sun/sky retained, local lights dark. CapturedScene sky is not a frozen independent emitter."));
    for(int32 I=0;I<Base.Lights.Num();++I)
    {
        const auto& L=Base.Lights[I];
        const bool EV=L.Kind!=EGILightKind::Directional&&L.Kind!=EGILightKind::Sky&&L.Local.IntensityUnits==ELightUnits::EV;
        if(!L.Common.bAffectsWorld||L.Common.LightColor==FColor::Black||(!EV&&L.Common.Intensity<=0&&!L.Light.bUseIESBrightness))continue;
        const FString Id=L.LightId.ToString(),SafeId=FString::Printf(TEXT("%03d_%s"),I,*FPaths::MakeValidFileName(Id).Left(80));FGILightingState Single=Dark;Single.Lights[I]=L;
        Add(Single,TEXT("Functional_Single_")+SafeId,TEXT("Only bound light ")+Id+TEXT(" emits; other parameters match the captured reference."),L.LightId);
        if(Settings.bHalfIntensity)
        {
            auto Half=Single;auto& H=Half.Lights[I];
            if(H.Light.bUseIESBrightness&&H.Light.IESTexture)H.Light.IESBrightnessScale*=0.5f;
            else if(EV)H.Common.Intensity-=1;else H.Common.Intensity*=0.5f;
            Add(Half,TEXT("Functional_Half_")+SafeId,TEXT("Single light at half reference emission (EV/IES-aware)."),L.LightId);
        }
        if(Settings.bRGBPrimaries)for(int32 C=0;C<3;++C)
        {
            auto RGB=Single;RGB.Lights[I].Common.LightColor=C==0?FColor::Red:C==1?FColor::Green:FColor::Blue;RGB.Lights[I].Light.bUseTemperature=false;
            Add(RGB,FString::Printf(TEXT("Functional_RGB%d_%s"),C,*SafeId),TEXT("Single primary channel; color temperature disabled."),L.LightId);
        }
        if(Settings.bLocalWithEnvironment&&L.Kind!=EGILightKind::Directional&&L.Kind!=EGILightKind::Sky)
        {auto Context=Environment;Context.Lights[I]=L;Add(Context,TEXT("Functional_EnvironmentSingle_")+SafeId,TEXT("Reference sun/sky background plus one local emitter."),L.LightId);}
        if(Settings.bLeaveOneOut)
        {auto Minus=Base;Darken(Minus.Lights[I]);Add(Minus,TEXT("Functional_Without_")+SafeId,TEXT("Reference state with one bound light dark."),L.LightId);}
    }
    if(States.Num()+Added.Num()>4096){Error=TEXT("Functional plan exceeds 4096 states. Reduce selected options or bound lights.");return false;}
    States.Append(MoveTemp(Added));return true;
}
static void AppendLog(const FString& Dir,const FString& Text)
{FFileHelper::SaveStringToFile(FDateTime::UtcNow().ToIso8601()+TEXT(" ")+Text+TEXT("\n"),*(Dir/TEXT("batch.log")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,&IFileManager::Get(),FILEWRITE_Append);}
static bool VerifyRecords(const FString& Dir,const FJson& M,FString& Error)
{
    FJson Plan;
    if(!Read(Dir/TEXT("plan.json"),Plan)||HashFile(Dir/TEXT("plan.json"))!=M->GetStringField(TEXT("plan_md5"))){Error=TEXT("Frozen training plan changed.");return false;}
    const auto& Planned=Plan->GetArrayField(TEXT("states"));
    if(Planned.Num()!=M->GetIntegerField(TEXT("expected_states"))){Error=TEXT("Batch/plan state count mismatch.");return false;}
    int Next=0;FJson Reference;FString ReferenceRoot;
    for(const auto& V:M->GetArrayField(TEXT("states")))
    {
        const FJson S=V->AsObject();if(!S||!Planned.IsValidIndex(Next)||S->GetIntegerField(TEXT("state_index"))!=Next){Error=TEXT("Invalid batch state order.");return false;}
        const FJson PlannedState=Planned[Next++]->AsObject();
        if(S->GetStringField(TEXT("split"))!=(PlannedState->GetBoolField(TEXT("validation"))?TEXT("validation"):TEXT("train"))||S->GetStringField(TEXT("state_id"))!=PlannedState->GetObjectField(TEXT("lighting_state"))->GetStringField(TEXT("stateId")))
        {Error=TEXT("Frozen train/validation split or state identity changed.");return false;}
        const FString Capture=S->GetStringField(TEXT("capture_directory")),Baseline=S->GetStringField(TEXT("baseline_directory")),IndexPath=Capture/TEXT("correspondence.json");
        if(HashFile(Baseline/TEXT("baseline.json"))!=S->GetStringField(TEXT("baseline_manifest_md5"))||!VerifyBaseline(Baseline,Error)||HashFile(IndexPath)!=S->GetStringField(TEXT("correspondence_md5")))
        {if(Error.IsEmpty())Error=TEXT("Frozen baseline/index reference changed.");return false;}
        FString DifferenceHash;
        if(S->TryGetStringField(TEXT("correspondence_changes_md5"),DifferenceHash)&&HashFile(Capture/TEXT("correspondence_changes.json"))!=DifferenceHash)
        {Error=TEXT("Frozen correspondence diagnostics changed.");return false;}
        FJson Index,Native,Report;
        if(!Read(IndexPath,Index)||!Read(Capture/TEXT("NativeHQ/manifest.json"),Native)||!Read(Baseline/TEXT("report/report.json"),Report)||
            Report->GetStringField(TEXT("capture_id"))!=S->GetStringField(TEXT("capture_id"))||!FPaths::IsSamePath(Report->GetStringField(TEXT("capture_directory")),Capture)||
            HashFile(Capture/TEXT("NativeHQ/manifest.json"))!=Report->GetStringField(TEXT("native_manifest_md5"))||HashFile(Capture/TEXT("state.json"))!=Report->GetStringField(TEXT("state_md5")))
        {Error=TEXT("Training capture provenance changed.");return false;}
        for(const auto& Row:Index->GetArrayField(TEXT("mappings")))
        {
            const FJson R=Row->AsObject();
            if(HashFile(Capture/R->GetStringField(TEXT("raw_job"))/(R->GetStringField(TEXT("raw_mapping"))+TEXT(".giraw")))!=R->GetStringField(TEXT("raw_md5")))
            {Error=TEXT("Training label file changed: ")+R->GetStringField(TEXT("stable_key"));return false;}
        }
        if(!Reference){Reference=Index;ReferenceRoot=Capture;}
        else
        {
            FJson Differences;if(!CompareCorrespondence(Reference,Index,Differences)){Error=TEXT("Cross-state geometry/UV/material/solver correspondence changed.");return false;}
            if(!DescribeValidityChanges(ReferenceRoot,Capture,Reference,Index,Differences,Error))return false;
        }
    }
    return true;
}
}
#endif

#if WITH_EDITOR
bool AGILightingStateManager::PublishComparisonBaseline(const FString& Source,FString& Error)
{
    FString Version;
    const bool OK=GITrainingArchive::PublishBaseline(Source,FPaths::ProjectSavedDir()/TEXT("GILightingBaselines"),Version,Error);
    BaselineStatus=OK?TEXT("Saved immutable version; source capture protected."):TEXT("Failed: ")+Error;
    if(OK){Modify();LastBaselineDirectory=Version;MarkPackageDirty();}
    return OK;
}
#endif

void AGILightingStateManager::SaveComparisonAsBaseline()
{
#if WITH_EDITOR
    FString Error;if(!CheckEditorWorld(Error)||RawLightmapCapture::IsActive()||bTrainingBatchRunning){Report(TEXT("Wait for active capture/batch to finish. ")+Error,false);return;}
    const FString Source=!BaselineSourceReportDirectory.IsEmpty()?BaselineSourceReportDirectory:!GPUComparisonReportDirectory.IsEmpty()?GPUComparisonReportDirectory:CPUComparisonReportDirectory;
    const bool OK=PublishComparisonBaseline(Source,Error);Report(BaselineStatus,OK);
#endif
}
void AGILightingStateManager::VerifySavedBaseline()
{
#if WITH_EDITOR
    FString Error;const bool OK=GITrainingArchive::VerifyBaseline(LastBaselineDirectory,Error);BaselineStatus=OK?TEXT("Baseline snapshot hashes verified."):TEXT("Failed: ")+Error;Report(BaselineStatus,OK);
#endif
}
void AGILightingStateManager::RandomizeSceneLights()
{
#if WITH_EDITOR
    if(bTrainingBatchRunning||RawLightmapCapture::IsActive()){Report(TEXT("Cannot randomize during capture."),false);return;}
    FString Error;FGILightingState Base,Random;
    if(!TryCaptureScene(Base,Error)||!GITraining::RandomState(Base,RandomLights,RandomLights.Seed,Random,Error)||!TryApplyState(Random,Error)){Report(Error,false);return;}
    Modify();WorkingState=Random;RandomLights.Seed=int32(uint32(RandomLights.Seed)+1);MarkPackageDirty();
    Report(TEXT("Applied random lights. ")+Random.Description+TEXT(" Rebuild baked lighting to evaluate this state."),true);
#endif
}
void AGILightingStateManager::GenerateRandomTrainingStates()
{
#if WITH_EDITOR
    if(bTrainingBatchRunning||RawLightmapCapture::IsActive()){Report(TEXT("Cannot regenerate a running batch."),false);return;}
    if(TrainingStateCount<2||TrainingStateCount>256||ValidationStateCount<1||ValidationStateCount>=TrainingStateCount){Report(TEXT("Choose 2..256 states and at least one train and validation state."),false);return;}
    FString Error;FGILightingState Base;if(!TryCaptureScene(Base,Error)){Report(Error,false);return;}
    TArray<FGITrainingState> NewStates;
    for(int I=0;I<TrainingStateCount;++I)
    {
        FGITrainingState S;if(!GITraining::RandomState(Base,RandomLights,int32(uint32(RandomLights.Seed)+uint32(I)*7919u),S.State,Error)){Report(Error,false);return;}
        S.State.StateId=FName(*FString::Printf(TEXT("Random_%03d"),I));NewStates.Add(S);
    }
    TArray<int> Order;for(int I=0;I<TrainingStateCount;++I)Order.Add(I);FRandomStream Split(TrainingSplitSeed);
    for(int I=Order.Num()-1;I>0;--I)Order.Swap(I,Split.RandRange(0,I));
    for(int I=0;I<ValidationStateCount;++I)NewStates[Order[I]].bValidation=true;
    if(FunctionalStates.bEnabled&&!GITraining::AddFunctional(Base,FunctionalStates,NewStates,Error)){Report(Error,false);return;}
    Modify();FunctionalReferenceState=Base;bHasFunctionalReference=true;TrainingStates=MoveTemp(NewStates);SelectedTrainingStateIndex=0;TrainingStatePreviewStatus=TEXT("Plan generated; no training state applied.");MarkPackageDirty();
    TrainingBatchStatus=FString::Printf(TEXT("Plan ready: %d train + %d validation. No bake started."),TrainingStates.Num()-ValidationStateCount,ValidationStateCount);Report(TrainingBatchStatus,true);
#endif
}
void AGILightingStateManager::AppendFunctionalTrainingStates()
{
#if WITH_EDITOR
    if(bTrainingBatchRunning||RawLightmapCapture::IsActive()){Report(TEXT("Cannot edit a running capture plan."),false);return;}
    FString Error;FGILightingState Base;if(!TryCaptureScene(Base,Error)){Report(Error,false);return;}
    if(bHasFunctionalReference)Base=FunctionalReferenceState;
    auto States=TrainingStates;const int32 Previous=States.Num();
    if(!GITraining::AddFunctional(Base,FunctionalStates,States,Error)){Report(Error,false);return;}
    Modify();FunctionalReferenceState=Base;bHasFunctionalReference=true;TrainingStates=MoveTemp(States);MarkPackageDirty();
    int32 Validation=0;for(const auto& S:TrainingStates)Validation+=S.bValidation?1:0;
    TrainingBatchStatus=FString::Printf(TEXT("Added %d functional train states; %d train + %d validation. Existing archives unchanged; start a new batch to capture the edited plan."),TrainingStates.Num()-Previous,TrainingStates.Num()-Validation,Validation);
    TrainingStatePreviewStatus=TrainingBatchStatus;Report(TrainingBatchStatus,true);
#endif
}
void AGILightingStateManager::ApplySelectedTrainingState()
{
#if WITH_EDITOR
    ApplyTrainingStateIndex(SelectedTrainingStateIndex);
#endif
}
void AGILightingStateManager::PreviousTrainingState()
{
#if WITH_EDITOR
    const int32 Count=TrainingStates.Num();
    ApplyTrainingStateIndex(Count>0?(FMath::Clamp(SelectedTrainingStateIndex,0,Count-1)+Count-1)%Count:0);
#endif
}
void AGILightingStateManager::NextTrainingState()
{
#if WITH_EDITOR
    const int32 Count=TrainingStates.Num();
    ApplyTrainingStateIndex(Count>0?(FMath::Clamp(SelectedTrainingStateIndex,0,Count-1)+1)%Count:0);
#endif
}
#if WITH_EDITOR
void AGILightingStateManager::ApplyTrainingStateIndex(int32 Index)
{
    FString Error;
    if(!CheckEditorWorld(Error)){Report(Error,false);return;}
    if(bTrainingBatchRunning||RawLightmapCapture::IsActive()||(GEditor&&GEditor->IsLightingBuildCurrentlyRunning()))
    {Report(TEXT("Cannot switch training states during capture or a lighting build. Pause the batch and wait for the current capture to finish."),false);return;}
    if(!TrainingStates.IsValidIndex(Index))
    {Report(TEXT("Select a valid Training States index; generate a plan first if the list is empty."),false);return;}
    const FGITrainingState& Selected=TrainingStates[Index];
    if(Selected.State.SourceMap!=GetWorld()->GetOutermost()->GetName())
    {Report(TEXT("Training state belongs to a different map. Nothing was applied."),false);return;}
    const FScopedTransaction Transaction(NSLOCTEXT("GILighting", "PreviewTrainingState", "Apply GI training state"));
    if(!TryApplyState(Selected.State,Error)){Report(Error,false);return;}
    Modify();SelectedTrainingStateIndex=Index;WorkingState=Selected.State;MarkPackageDirty();
    TrainingStatePreviewStatus=FString::Printf(TEXT("Applied [%d] %s (%s). Light parameters only; existing baked GI is unchanged. Rebuild or use the matching dataset in GI Raw Playback."),Index,*Selected.State.StateId.ToString(),Selected.bValidation?TEXT("validation"):TEXT("train"));
    Report(TrainingStatePreviewStatus,true);
}
#endif
void AGILightingStateManager::StartTrainingBatch()
{
#if WITH_EDITOR
    using namespace GITrainingArchive;
    FString Error;if(!CheckEditorWorld(Error)||bTrainingBatchRunning||RawLightmapCapture::IsActive()){Report(TEXT("Cannot start batch: ")+Error,false);return;}
    if(TrainingStates.Num()<2||TrainingStates.Num()>4096||RawExportQuality>=Quality_MAX){Report(TEXT("Generate a valid training plan first."),false);return;}
    if(GetWorld()->GetWorldSettings()->LightmassSettings.bCompressLightmaps){Report(TEXT("Training baselines currently require uncompressed HQ. Disable Compress Lightmaps in this test map before starting."),false);return;}
    if(bTrainingGPUComparison&&!GIGPUHQ::Available(Error)){Report(Error,false);return;}
    TSet<FName> Ids;TSet<FString> Inputs;int Validation=0;TArray<TSharedPtr<FJsonValue>> PlanStates;
    for(int I=0;I<TrainingStates.Num();++I)
    {
        const auto& S=TrainingStates[I];FJson State=GITraining::StateJson(S.State);
        if(S.bValidation&&S.State.StateId.ToString().StartsWith(TEXT("Functional_"))){Report(TEXT("Functional states must remain in the training split."),false);return;}
        if(S.State.StateId.IsNone()||Ids.Contains(S.State.StateId)||S.State.Lights.IsEmpty()||S.State.SourceMap!=GetWorld()->GetOutermost()->GetName())
        {Report(TEXT("Plan requires unique State IDs, lights and the current source map."),false);return;}
        Ids.Add(S.State.StateId);Validation+=S.bValidation;
        FString Input;FJsonSerializer::Serialize(State->GetArrayField(TEXT("lights")),TJsonWriterFactory<>::Create(&Input));
        if(Inputs.Contains(Input)){Report(TEXT("Duplicate light inputs in training plan; increase random ranges or change selected lights."),false);return;}Inputs.Add(Input);
        FJson Row=MakeShared<FJsonObject>();Row->SetNumberField(TEXT("state_index"),I);Row->SetBoolField(TEXT("validation"),S.bValidation);Row->SetStringField(TEXT("purpose"),S.Purpose);Row->SetStringField(TEXT("source_light_id"),S.SourceLightId.ToString());Row->SetObjectField(TEXT("lighting_state"),State);PlanStates.Add(MakeShared<FJsonValueObject>(Row));
    }
    if(!Validation||Validation==TrainingStates.Num()){Report(TEXT("Plan needs both training and validation states."),false);return;}
    const FString Name=FPaths::MakeValidFileName(TrainingBatchName);if(Name.IsEmpty()){Report(TEXT("Invalid batch name."),false);return;}
    const FString Dir=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GITrainingBatches")/(Name+TEXT("_")+FDateTime::UtcNow().ToString(TEXT("%Y%m%d_%H%M%S"))+TEXT("_")+FGuid::NewGuid().ToString()));
    FJson Plan=MakeShared<FJsonObject>();Plan->SetNumberField(TEXT("schema_version"),1);Plan->SetStringField(TEXT("source_map"),GetWorld()->GetOutermost()->GetName());Plan->SetArrayField(TEXT("states"),PlanStates);
    Plan->SetNumberField(TEXT("quality"),RawExportQuality);Plan->SetBoolField(TEXT("gpu_comparison"),bTrainingGPUComparison);Plan->SetNumberField(TEXT("split_seed"),TrainingSplitSeed);
    FJson Random=MakeShared<FJsonObject>();FJsonObjectConverter::UStructToJsonObject(FGIRandomLightSettings::StaticStruct(),&RandomLights,Random.ToSharedRef(),0,0);Plan->SetObjectField(TEXT("random_settings"),Random);
    Plan->SetStringField(TEXT("training_contract"),TEXT("Fixed geometry, state-level train/validation split. Inputs: actual state.json light parameters + stable surface key + mapping UV. Targets: raw pre-quantization HQ coefficient triplets 0/1; retain all archived coefficients. Normalize from train states only. Each state's loss MUST use its own interior bIsMapped mask; unmapped is not a zero-valued target. Paired state comparisons use mask intersection. No physical E/pi claim, no inference/model training yet."));
    FJson M=MakeShared<FJsonObject>();M->SetNumberField(TEXT("schema_version"),1);M->SetStringField(TEXT("batch_id"),FPaths::GetCleanFilename(Dir));M->SetStringField(TEXT("status"),TEXT("running"));M->SetStringField(TEXT("created_utc"),FDateTime::UtcNow().ToIso8601());
    M->SetNumberField(TEXT("expected_states"),TrainingStates.Num());M->SetNumberField(TEXT("train_count"),TrainingStates.Num()-Validation);M->SetNumberField(TEXT("validation_count"),Validation);M->SetArrayField(TEXT("states"),{});
    M->SetStringField(TEXT("retention"),TEXT("All captures are retained. No automatic deletion. Baseline references are frozen; keep training states together as one batch."));
    M->SetNumberField(TEXT("correspondence_policy_version"),2);M->SetBoolField(TEXT("requires_per_state_valid_mask"),true);
    if(!Write(Dir/TEXT("plan.json"),Plan)){Report(TEXT("Cannot freeze batch plan."),false);return;}M->SetStringField(TEXT("plan_md5"),HashFile(Dir/TEXT("plan.json")));
    if(!Write(Dir/TEXT("batch.json"),M)||!Write(Dir/TEXT("retention.protected.json"),M)){Report(TEXT("Cannot protect training batch."),false);return;}
    Modify();TrainingBatchDirectory=Dir;TrainingManifest=M;FrozenTrainingStates=TrainingStates;TrainingNextState=0;
    bTrainingBatchRunning=true;bTrainingPauseRequested=false;bTrainingWaitingForCapture=false;MarkPackageDirty();
    GITraining::AppendLog(Dir,TEXT("Started protected batch"));TrainingBatchStatus=TEXT("Starting batch; planned states frozen.");
    TrainingTicker=FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateUObject(this,&AGILightingStateManager::TickTrainingBatch),.5f);
#endif
}

#if WITH_EDITOR
void AGILightingStateManager::FailTrainingBatch(const FString& Error)
{
    bTrainingBatchRunning=false;bTrainingWaitingForCapture=false;TrainingBatchStatus=TEXT("Failed: ")+Error;
    if(TrainingManifest){TrainingManifest->SetStringField(TEXT("status"),TEXT("failed"));TrainingManifest->SetStringField(TEXT("error"),Error);TrainingManifest->SetStringField(TEXT("pending_capture"),TrainingExpectedCapture);GITrainingArchive::Write(TrainingBatchDirectory/TEXT("batch.json"),TrainingManifest);}
    GITraining::AppendLog(TrainingBatchDirectory,TrainingBatchStatus);Report(TrainingBatchStatus,false);
}
bool AGILightingStateManager::TickTrainingBatch(float)
{
    using namespace GITrainingArchive;
    if(!bTrainingBatchRunning) return false;
    if(RawLightmapCapture::IsActive()) return true;
    FString Error;
    if(bTrainingWaitingForCapture)
    {
        if(TrainingExpectedCapture!=LastRawExportDirectory||PairingStatus!=TEXT("Verified")){FailTrainingBatch(TEXT("Capture did not finish with complete paired data. ")+LastOperation);return false;}
        FJson Index;
        if(!BuildCorrespondence(TrainingExpectedCapture,Index,Error)){FailTrainingBatch(Error);return false;}
        if(!Write(TrainingExpectedCapture/TEXT("correspondence.json"),Index)){FailTrainingBatch(TEXT("Cannot save correspondence index."));return false;}
        if(TrainingNextState>0)
        {
            FJson Reference,Differences;const auto& Previous=TrainingManifest->GetArrayField(TEXT("states"));
            if(Previous.IsEmpty()){FailTrainingBatch(TEXT("Missing reference state."));return false;}
            const FString ReferenceRoot=Previous[0]->AsObject()->GetStringField(TEXT("capture_directory"));
            if(!Read(ReferenceRoot/TEXT("correspondence.json"),Reference)){FailTrainingBatch(TEXT("Missing reference correspondence index."));return false;}
            if(!CompareCorrespondence(Reference,Index,Differences))
            {
                Write(TrainingExpectedCapture/TEXT("correspondence_changes.json"),Differences);
                FailTrainingBatch(FString::Printf(TEXT("Surface correspondence changed: %d modified, %d added, %d missing; scene/solver match=%s. Inspect %s/correspondence_changes.json."),Differences->GetArrayField(TEXT("changed")).Num(),Differences->GetArrayField(TEXT("added")).Num(),Differences->GetArrayField(TEXT("missing")).Num(),Differences->GetBoolField(TEXT("scene_and_solver_match"))?TEXT("true"):TEXT("false"),*TrainingExpectedCapture));return false;
            }
            if(!DescribeValidityChanges(ReferenceRoot,TrainingExpectedCapture,Reference,Index,Differences,Error)||!Write(TrainingExpectedCapture/TEXT("correspondence_changes.json"),Differences))
            {FailTrainingBatch(Error.IsEmpty()?TEXT("Cannot save correspondence diagnostics."):Error);return false;}
            if(!Differences->GetArrayField(TEXT("validity_changes")).IsEmpty())
                GITraining::AppendLog(TrainingBatchDirectory,FString::Printf(TEXT("Surface identity unchanged; %d validity texels changed across %d mappings. Per-state loss masks and pairwise mask intersection are required; see correspondence_changes.json."),Differences->GetIntegerField(TEXT("total_changed_validity_texels")),Differences->GetArrayField(TEXT("validity_changes")).Num()));
        }
        FJson Plan;if(!Read(TrainingBatchDirectory/TEXT("plan.json"),Plan)||HashFile(TrainingBatchDirectory/TEXT("plan.json"))!=TrainingManifest->GetStringField(TEXT("plan_md5"))){FailTrainingBatch(TEXT("Frozen plan changed."));return false;}
        const bool GPU=Plan->GetBoolField(TEXT("gpu_comparison"));
        const FString Comparison=TrainingBatchDirectory/TEXT("Comparisons")/(FString::Printf(TEXT("state_%03d_"),TrainingNextState)+FGuid::NewGuid().ToString());
        TrainingBatchStatus=FString::Printf(TEXT("State %d/%d: correspondence passed; calculating baseline."),TrainingNextState+1,FrozenTrainingStates.Num());
        if(!GICPUHQ::Run(TrainingExpectedCapture,Comparison,Error,GPU)||!PublishComparisonBaseline(Comparison,Error)){FailTrainingBatch(Error);return false;}
        FJson Row=MakeShared<FJsonObject>();Row->SetNumberField(TEXT("state_index"),TrainingNextState);Row->SetStringField(TEXT("state_id"),FrozenTrainingStates[TrainingNextState].State.StateId.ToString());
        Row->SetStringField(TEXT("split"),FrozenTrainingStates[TrainingNextState].bValidation?TEXT("validation"):TEXT("train"));Row->SetStringField(TEXT("capture_directory"),TrainingExpectedCapture);
        Row->SetStringField(TEXT("capture_id"),PairingCaptureId);Row->SetStringField(TEXT("baseline_directory"),LastBaselineDirectory);Row->SetStringField(TEXT("baseline_manifest_md5"),HashFile(LastBaselineDirectory/TEXT("baseline.json")));
        Row->SetStringField(TEXT("correspondence_md5"),HashFile(TrainingExpectedCapture/TEXT("correspondence.json")));Row->SetStringField(TEXT("surface_set_signature"),Index->GetStringField(TEXT("surface_set_signature")));
        if(TrainingNextState>0)Row->SetStringField(TEXT("correspondence_changes_md5"),HashFile(TrainingExpectedCapture/TEXT("correspondence_changes.json")));
        TArray<TSharedPtr<FJsonValue>> Rows=TrainingManifest->GetArrayField(TEXT("states"));Rows.Add(MakeShared<FJsonValueObject>(Row));TrainingManifest->SetArrayField(TEXT("states"),Rows);
        ++TrainingNextState;bTrainingWaitingForCapture=false;TrainingExpectedCapture.Empty();TrainingManifest->SetNumberField(TEXT("completed_states"),TrainingNextState);TrainingManifest->SetStringField(TEXT("pending_capture"),TEXT(""));
        if(!Write(TrainingBatchDirectory/TEXT("batch.json"),TrainingManifest)){FailTrainingBatch(TEXT("Cannot checkpoint batch."));return false;}
        GITraining::AppendLog(TrainingBatchDirectory,FString::Printf(TEXT("Completed state %d/%d; frozen baseline %s"),TrainingNextState,FrozenTrainingStates.Num(),*LastBaselineDirectory));
    }
    if(TrainingNextState==FrozenTrainingStates.Num()||bTrainingPauseRequested)
    {
        const bool Complete=TrainingNextState==FrozenTrainingStates.Num();TrainingManifest->SetStringField(TEXT("status"),Complete?TEXT("complete"):TEXT("paused"));
        if(!Write(TrainingBatchDirectory/TEXT("batch.json"),TrainingManifest)){FailTrainingBatch(TEXT("Cannot save batch completion."));return false;}
        bTrainingBatchRunning=false;TrainingBatchStatus=FString::Printf(TEXT("%s: %d/%d states. Scene remains at the last captured lighting state."),Complete?TEXT("Complete"):TEXT("Paused"),TrainingNextState,FrozenTrainingStates.Num());
        GITraining::AppendLog(TrainingBatchDirectory,TrainingBatchStatus);Report(TrainingBatchStatus,true);return false;
    }
    if(HashFile(TrainingBatchDirectory/TEXT("plan.json"))!=TrainingManifest->GetStringField(TEXT("plan_md5"))){FailTrainingBatch(TEXT("Frozen plan changed."));return false;}
    FJson Plan;Read(TrainingBatchDirectory/TEXT("plan.json"),Plan);RawExportQuality=ELightingBuildQuality(Plan->GetIntegerField(TEXT("quality")));
    WorkingState=FrozenTrainingStates[TrainingNextState].State;
    TrainingBatchStatus=FString::Printf(TEXT("Capturing state %d/%d: %s"),TrainingNextState+1,FrozenTrainingStates.Num(),*WorkingState.StateId.ToString());
    const FString PreviousCapture=LastRawExportDirectory;
    bTrainingWaitingForCapture=true;BuildCPUAndExportRaw();TrainingExpectedCapture=LastRawExportDirectory;
    // A failed preflight keeps the last valid capture visible, but must never
    // let the batch accept that previous capture as a new state.
    if(TrainingExpectedCapture==PreviousCapture)
    {TrainingExpectedCapture.Empty();FailTrainingBatch(TEXT("Capture did not start. ")+LastOperation);return false;}
    if(!TrainingExpectedCapture.StartsWith(TrainingBatchDirectory/TEXT("Captures/"))){FailTrainingBatch(TEXT("Build did not create a batch capture. ")+LastOperation);return false;}
    TrainingManifest->SetStringField(TEXT("pending_capture"),TrainingExpectedCapture);Write(TrainingBatchDirectory/TEXT("batch.json"),TrainingManifest);
    GITraining::AppendLog(TrainingBatchDirectory,TrainingBatchStatus+TEXT(" ")+TrainingExpectedCapture);return true;
}
#endif

void AGILightingStateManager::PauseTrainingBatch()
{
#if WITH_EDITOR
    if(bTrainingBatchRunning){bTrainingPauseRequested=true;TrainingBatchStatus=TEXT("Pause requested: current capture and baseline will finish first.");Report(TrainingBatchStatus,true);}
#endif
}
void AGILightingStateManager::ResumeTrainingBatch()
{
#if WITH_EDITOR
    using namespace GITrainingArchive;
    FString Error;if(!CheckEditorWorld(Error)||bTrainingBatchRunning||RawLightmapCapture::IsActive()){Report(TEXT("Cannot resume during capture. ")+Error,false);return;}
    if(GetWorld()->GetWorldSettings()->LightmassSettings.bCompressLightmaps){Report(TEXT("Training baselines require uncompressed HQ; restore the batch's map settings."),false);return;}
    FJson M,Plan;
    if(!Read(TrainingBatchDirectory/TEXT("batch.json"),M)||!Read(TrainingBatchDirectory/TEXT("plan.json"),Plan)||!GITraining::VerifyRecords(TrainingBatchDirectory,M,Error)) {Report(TEXT("Cannot resume: ")+Error,false);return;}
    if(Plan->GetStringField(TEXT("source_map"))!=GetWorld()->GetOutermost()->GetName()){Report(TEXT("Open the original training map before resuming."),false);return;}
    if(Plan->GetBoolField(TEXT("gpu_comparison"))&&!GIGPUHQ::Available(Error)){Report(Error,false);return;}
    TArray<FGITrainingState> States;
    for(const auto& V:Plan->GetArrayField(TEXT("states")))
    {const FJson Row=V->AsObject();FGITrainingState S;S.bValidation=Row->GetBoolField(TEXT("validation"));Row->TryGetStringField(TEXT("purpose"),S.Purpose);FString SourceId;Row->TryGetStringField(TEXT("source_light_id"),SourceId);S.SourceLightId=FName(*SourceId);if(!FJsonObjectConverter::JsonObjectToUStruct(Row->GetObjectField(TEXT("lighting_state")).ToSharedRef(),FGILightingState::StaticStruct(),&S.State,0,0)){Report(TEXT("Cannot read frozen state plan."),false);return;}States.Add(S);}
    const int Done=M->GetArrayField(TEXT("states")).Num();if(Done>=States.Num()){Report(TEXT("Batch already complete; create a new batch for new captures."),false);return;}
    FrozenTrainingStates=MoveTemp(States);TrainingManifest=M;TrainingNextState=Done;bTrainingBatchRunning=true;bTrainingPauseRequested=false;bTrainingWaitingForCapture=false;
    TrainingManifest->SetStringField(TEXT("status"),TEXT("running"));TrainingManifest->RemoveField(TEXT("error"));
    TrainingManifest->SetNumberField(TEXT("correspondence_policy_version"),2);TrainingManifest->SetBoolField(TEXT("requires_per_state_valid_mask"),true);
    Write(TrainingBatchDirectory/TEXT("batch.json"),TrainingManifest);
    TrainingBatchStatus=TEXT("Resuming frozen batch; any unfinished state will be captured again.");GITraining::AppendLog(TrainingBatchDirectory,TrainingBatchStatus);
    TrainingTicker=FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateUObject(this,&AGILightingStateManager::TickTrainingBatch),.5f);
#endif
}
void AGILightingStateManager::ValidateTrainingBatch()
{
#if WITH_EDITOR
    using namespace GITrainingArchive;
    if(bTrainingBatchRunning){Report(TEXT("Wait for batch completion or pause first."),false);return;}
    FJson M;FString Error;bool OK=Read(TrainingBatchDirectory/TEXT("batch.json"),M);
    OK=OK&&M->GetStringField(TEXT("status"))==TEXT("complete")&&M->GetArrayField(TEXT("states")).Num()==M->GetIntegerField(TEXT("expected_states"));
    if(OK)OK=GITraining::VerifyRecords(TrainingBatchDirectory,M,Error);else Error=TEXT("Batch is missing or incomplete.");
    TrainingBatchStatus=OK?TEXT("Verified complete dataset: frozen plan, baselines, raw labels and cross-state correspondence."):TEXT("Failed: ")+Error;Report(TrainingBatchStatus,OK);
#endif
}
