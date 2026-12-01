#include "GILightingStateManager.h"

#include "Components/DirectionalLightComponent.h"
#include "Components/PointLightComponent.h"
#include "Components/RectLightComponent.h"
#include "Components/SpotLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Engine/World.h"

#if WITH_EDITOR
#include "AssetToolsModule.h"
#include "Editor.h"
#include "Engine/Selection.h"
#include "EngineUtils.h"
#include "Factories/DataAssetFactory.h"
#include "Misc/PackageName.h"
#include "ScopedTransaction.h"
#include "UObject/Package.h"
#endif

DEFINE_LOG_CATEGORY_STATIC(LogGILightingState, Log, All);

AGILightingStateManager::AGILightingStateManager()
{
    PrimaryActorTick.bCanEverTick = false;
    RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
    bIsEditorOnlyActor = true;
#if WITH_EDITORONLY_DATA
    bIsSpatiallyLoaded = false;
#endif
}

#if WITH_EDITOR
namespace GILightingState
{
bool GetKind(const ULightComponentBase* Component, EGILightKind& OutKind)
{
    if (Component->IsA<UDirectionalLightComponent>()) OutKind = EGILightKind::Directional;
    else if (Component->IsA<USpotLightComponent>()) OutKind = EGILightKind::Spot;
    else if (Component->IsA<URectLightComponent>()) OutKind = EGILightKind::Rect;
    else if (Component->IsA<UPointLightComponent>()) OutKind = EGILightKind::Point;
    else if (Component->IsA<USkyLightComponent>()) OutKind = EGILightKind::Sky;
    else return false;
    return true;
}

void Capture(ULightComponentBase* Component, FGILightStateEntry& Entry)
{
    GetKind(Component, Entry.Kind);
    Entry.WorldTransform = Component->GetComponentTransform();
    Entry.Mobility = Component->Mobility;
    Entry.bVisible = Component->GetVisibleFlag();
    Entry.bHiddenInGame = Component->bHiddenInGame;
    if (const ULightComponentBase* Light = Cast<ULightComponentBase>(Component))
    {
        Entry.Common.Intensity = Light->Intensity;
        Entry.Common.LightColor = Light->LightColor;
        Entry.Common.bAffectsWorld = Light->bAffectsWorld;
        Entry.Common.CastShadows = Light->CastShadows;
        Entry.Common.CastStaticShadows = Light->CastStaticShadows;
        Entry.Common.CastDynamicShadows = Light->CastDynamicShadows;
        Entry.Common.IndirectLightingIntensity = Light->IndirectLightingIntensity;
        Entry.Common.VolumetricScatteringIntensity = Light->VolumetricScatteringIntensity;
    }
    if (const ULightComponent* Light = Cast<ULightComponent>(Component))
    {
        Entry.Light.Temperature = Light->Temperature;
        Entry.Light.bUseTemperature = Light->bUseTemperature;
        Entry.Light.SpecularScale = Light->SpecularScale;
        Entry.Light.DiffuseScale = Light->DiffuseScale;
        Entry.Light.IESTexture = Light->IESTexture;
        Entry.Light.bUseIESBrightness = Light->bUseIESBrightness;
        Entry.Light.IESBrightnessScale = Light->IESBrightnessScale;
        Entry.Light.LightFunctionMaterial = Light->LightFunctionMaterial;
        Entry.Light.LightFunctionScale = Light->LightFunctionScale;
        Entry.Light.LightFunctionFadeDistance = Light->LightFunctionFadeDistance;
        Entry.Light.DisabledBrightness = Light->DisabledBrightness;
    }
    if (const ULocalLightComponent* Light = Cast<ULocalLightComponent>(Component))
    {
        Entry.Local.IntensityUnits = Light->IntensityUnits;
        Entry.Local.AttenuationRadius = Light->AttenuationRadius;
        Entry.Local.InverseExposureBlend = Light->InverseExposureBlend;
        Entry.Local.LightmassSettings = Light->LightmassSettings;
    }
    if (const UPointLightComponent* Light = Cast<UPointLightComponent>(Component))
    {
        Entry.Point.bUseInverseSquaredFalloff = Light->bUseInverseSquaredFalloff;
        Entry.Point.LightFalloffExponent = Light->LightFalloffExponent;
        Entry.Point.SourceRadius = Light->SourceRadius;
        Entry.Point.SoftSourceRadius = Light->SoftSourceRadius;
        Entry.Point.SourceLength = Light->SourceLength;
    }
    if (const USpotLightComponent* Light = Cast<USpotLightComponent>(Component))
    {
        Entry.Spot.InnerConeAngle = Light->InnerConeAngle;
        Entry.Spot.OuterConeAngle = Light->OuterConeAngle;
    }
    if (const URectLightComponent* Light = Cast<URectLightComponent>(Component))
    {
        Entry.Rect.SourceWidth = Light->SourceWidth;
        Entry.Rect.SourceHeight = Light->SourceHeight;
        Entry.Rect.BarnDoorAngle = Light->BarnDoorAngle;
        Entry.Rect.BarnDoorLength = Light->BarnDoorLength;
        Entry.Rect.SourceTexture = Light->SourceTexture;
    }
    if (const UDirectionalLightComponent* Light = Cast<UDirectionalLightComponent>(Component))
    {
        Entry.Directional.LightSourceAngle = Light->LightSourceAngle;
        Entry.Directional.LightSourceSoftAngle = Light->LightSourceSoftAngle;
        Entry.Directional.bAtmosphereSunLight = Light->bAtmosphereSunLight;
        Entry.Directional.AtmosphereSunLightIndex = Light->AtmosphereSunLightIndex;
        Entry.Directional.LightmassSettings = Light->LightmassSettings;
    }
    if (const USkyLightComponent* Light = Cast<USkyLightComponent>(Component))
    {
        Entry.Sky.SourceType = Light->SourceType;
        Entry.Sky.Cubemap = Light->Cubemap;
        Entry.Sky.SourceCubemapAngle = Light->SourceCubemapAngle;
        Entry.Sky.CubemapResolution = Light->CubemapResolution;
        Entry.Sky.SkyDistanceThreshold = Light->SkyDistanceThreshold;
        Entry.Sky.bRealTimeCapture = Light->bRealTimeCapture;
        Entry.Sky.bCaptureEmissiveOnly = Light->bCaptureEmissiveOnly;
        Entry.Sky.bLowerHemisphereIsBlack = Light->bLowerHemisphereIsBlack;
        Entry.Sky.LowerHemisphereColor = Light->LowerHemisphereColor;
        Entry.Sky.OcclusionMaxDistance = Light->OcclusionMaxDistance;
        Entry.Sky.Contrast = Light->Contrast;
        Entry.Sky.OcclusionExponent = Light->OcclusionExponent;
        Entry.Sky.MinOcclusion = Light->MinOcclusion;
        Entry.Sky.OcclusionTint = Light->OcclusionTint;
    }
}

void Apply(ULightComponentBase* Component, const FGILightStateEntry& Entry)
{
    // Use the editor property-change lifecycle: runtime setters can reject static lights.
    AActor* Owner = Component->GetOwner();
    Owner->Modify();
    Component->Modify();
    Component->PreEditChange(nullptr);
    Component->SetMobility(Entry.Mobility);
    Component->SetWorldTransform(Entry.WorldTransform, false, nullptr, ETeleportType::TeleportPhysics);
    Component->SetVisibility(Entry.bVisible);
    Component->SetHiddenInGame(Entry.bHiddenInGame);
    if (ULightComponentBase* Light = Cast<ULightComponentBase>(Component))
    {
        Light->Intensity = Entry.Common.Intensity;
        Light->LightColor = Entry.Common.LightColor;
        Light->bAffectsWorld = Entry.Common.bAffectsWorld;
        Light->CastShadows = Entry.Common.CastShadows;
        Light->CastStaticShadows = Entry.Common.CastStaticShadows;
        Light->CastDynamicShadows = Entry.Common.CastDynamicShadows;
        Light->IndirectLightingIntensity = Entry.Common.IndirectLightingIntensity;
        Light->VolumetricScatteringIntensity = Entry.Common.VolumetricScatteringIntensity;
    }
    if (ULightComponent* Light = Cast<ULightComponent>(Component))
    {
        Light->Temperature = Entry.Light.Temperature;
        Light->bUseTemperature = Entry.Light.bUseTemperature;
        Light->SpecularScale = Entry.Light.SpecularScale;
        Light->DiffuseScale = Entry.Light.DiffuseScale;
        Light->IESTexture = Entry.Light.IESTexture;
        Light->bUseIESBrightness = Entry.Light.bUseIESBrightness;
        Light->IESBrightnessScale = Entry.Light.IESBrightnessScale;
        Light->LightFunctionMaterial = Entry.Light.LightFunctionMaterial;
        Light->LightFunctionScale = Entry.Light.LightFunctionScale;
        Light->LightFunctionFadeDistance = Entry.Light.LightFunctionFadeDistance;
        Light->DisabledBrightness = Entry.Light.DisabledBrightness;
    }
    if (ULocalLightComponent* Light = Cast<ULocalLightComponent>(Component))
    {
        Light->IntensityUnits = Entry.Local.IntensityUnits;
        Light->AttenuationRadius = Entry.Local.AttenuationRadius;
        Light->InverseExposureBlend = Entry.Local.InverseExposureBlend;
        Light->LightmassSettings = Entry.Local.LightmassSettings;
    }
    if (UPointLightComponent* Light = Cast<UPointLightComponent>(Component))
    {
        Light->bUseInverseSquaredFalloff = Entry.Point.bUseInverseSquaredFalloff;
        Light->LightFalloffExponent = Entry.Point.LightFalloffExponent;
        Light->SourceRadius = Entry.Point.SourceRadius;
        Light->SoftSourceRadius = Entry.Point.SoftSourceRadius;
        Light->SourceLength = Entry.Point.SourceLength;
    }
    if (USpotLightComponent* Light = Cast<USpotLightComponent>(Component))
    {
        Light->InnerConeAngle = Entry.Spot.InnerConeAngle;
        Light->OuterConeAngle = Entry.Spot.OuterConeAngle;
    }
    if (URectLightComponent* Light = Cast<URectLightComponent>(Component))
    {
        Light->SourceWidth = Entry.Rect.SourceWidth;
        Light->SourceHeight = Entry.Rect.SourceHeight;
        Light->BarnDoorAngle = Entry.Rect.BarnDoorAngle;
        Light->BarnDoorLength = Entry.Rect.BarnDoorLength;
        Light->SourceTexture = Entry.Rect.SourceTexture;
    }
    if (UDirectionalLightComponent* Light = Cast<UDirectionalLightComponent>(Component))
    {
        Light->LightSourceAngle = Entry.Directional.LightSourceAngle;
        Light->LightSourceSoftAngle = Entry.Directional.LightSourceSoftAngle;
        Light->bAtmosphereSunLight = Entry.Directional.bAtmosphereSunLight;
        Light->AtmosphereSunLightIndex = Entry.Directional.AtmosphereSunLightIndex;
        Light->LightmassSettings = Entry.Directional.LightmassSettings;
    }
    if (USkyLightComponent* Light = Cast<USkyLightComponent>(Component))
    {
        Light->SourceType = Entry.Sky.SourceType;
        Light->Cubemap = Entry.Sky.Cubemap;
        Light->SourceCubemapAngle = Entry.Sky.SourceCubemapAngle;
        Light->CubemapResolution = Entry.Sky.CubemapResolution;
        Light->SkyDistanceThreshold = Entry.Sky.SkyDistanceThreshold;
        Light->bRealTimeCapture = Entry.Sky.bRealTimeCapture;
        Light->bCaptureEmissiveOnly = Entry.Sky.bCaptureEmissiveOnly;
        Light->bLowerHemisphereIsBlack = Entry.Sky.bLowerHemisphereIsBlack;
        Light->LowerHemisphereColor = Entry.Sky.LowerHemisphereColor;
        Light->OcclusionMaxDistance = Entry.Sky.OcclusionMaxDistance;
        Light->Contrast = Entry.Sky.Contrast;
        Light->OcclusionExponent = Entry.Sky.OcclusionExponent;
        Light->MinOcclusion = Entry.Sky.MinOcclusion;
        Light->OcclusionTint = Entry.Sky.OcclusionTint;
    }
    // Explicitly invalidate old precomputed lighting; applying a state is not a rebake.
    Component->InvalidateLightingCacheDetailed(true, false);
    Component->MarkRenderStateDirty();
    Owner->MarkPackageDirty();
    // This can reconstruct blueprint components. Do not retain/use Component afterwards.
    Component->PostEditChange();
}

bool ValidateState(const FGILightingState& State, FString& OutError)
{
    if (State.SchemaVersion != 1 || State.StateId.IsNone() || State.Lights.IsEmpty())
    {
        OutError = TEXT("State must have schema version 1, a State ID, and at least one light.");
        return false;
    }
    TSet<FName> Ids;
    for (const FGILightStateEntry& Entry : State.Lights)
    {
        if (Entry.LightId.IsNone() || Ids.Contains(Entry.LightId))
        {
            OutError = FString::Printf(TEXT("Empty or duplicate Light ID: %s"), *Entry.LightId.ToString());
            return false;
        }
        Ids.Add(Entry.LightId);
        const bool bLocalLight = Entry.Kind == EGILightKind::Point || Entry.Kind == EGILightKind::Spot || Entry.Kind == EGILightKind::Rect;
        const bool bEVUnits = bLocalLight && Entry.Local.IntensityUnits == ELightUnits::EV;
        if (!Entry.WorldTransform.IsValid() || !FMath::IsFinite(Entry.Common.Intensity)
            || (!bEVUnits && Entry.Common.Intensity < 0) || !FMath::IsFinite(Entry.Common.IndirectLightingIntensity)
            || Entry.Common.IndirectLightingIntensity < 0)
        {
            OutError = FString::Printf(TEXT("Invalid transform/intensity for %s."), *Entry.LightId.ToString());
            return false;
        }
        if (Entry.Kind == EGILightKind::Spot
            && (Entry.Spot.InnerConeAngle < 0 || Entry.Spot.OuterConeAngle <= 0
                || Entry.Spot.InnerConeAngle > Entry.Spot.OuterConeAngle || Entry.Spot.OuterConeAngle >= 90))
        {
            OutError = FString::Printf(TEXT("Invalid spot cone angles for %s."), *Entry.LightId.ToString());
            return false;
        }
        if (Entry.Kind == EGILightKind::Sky
            && (Entry.Sky.CubemapResolution < 1 || Entry.Sky.CubemapResolution > 2048
                || !FMath::IsPowerOfTwo(Entry.Sky.CubemapResolution)
                || (Entry.Sky.SourceType == SLS_SpecifiedCubemap && !Entry.Sky.Cubemap)))
        {
            OutError = FString::Printf(TEXT("Sky %s needs a valid cubemap (when specified) and power-of-two resolution 1..2048."),
                *Entry.LightId.ToString());
            return false;
        }
    }
    return true;
}
}

bool AGILightingStateManager::CheckEditorWorld(FString& OutError) const
{
    if (!GetWorld() || GetWorld()->WorldType != EWorldType::Editor
        || (GEditor && GEditor->PlayWorld))
    {
        OutError = TEXT("Use this tool in the level editor with PIE/Simulate stopped.");
        return false;
    }
    if (GEditor && GEditor->IsLightingBuildCurrentlyRunning())
    {
        OutError = TEXT("Wait for the current lighting build before changing/capturing the lighting state.");
        return false;
    }
    return true;
}

bool AGILightingStateManager::ResolveBindings(TMap<FName, ULightComponentBase*>& OutLights, FString& OutError) const
{
    if (!CheckEditorWorld(OutError)) return false;
    if (Bindings.IsEmpty())
    {
        OutError = TEXT("No light bindings. Add selected/loaded lights first.");
        return false;
    }
    TSet<ULightComponentBase*> Components;
    for (const FGILightBinding& Binding : Bindings)
    {
        if (Binding.LightId.IsNone() || OutLights.Contains(Binding.LightId))
        {
            OutError = TEXT("Every binding must have a unique, non-empty Light ID.");
            return false;
        }
        AActor* Actor = Binding.Actor.Get();
        if (!IsValid(Actor) || Actor->GetWorld() != GetWorld())
        {
            OutError = FString::Printf(TEXT("Light %s is missing, unloaded, or belongs to another world. Load its World Partition region first."),
                *Binding.LightId.ToString());
            return false;
        }
        TInlineComponentArray<ULightComponentBase*> Candidates(Actor);
        ULightComponentBase* Found = nullptr;
        for (ULightComponentBase* Candidate : Candidates)
        {
            EGILightKind Kind;
            if (!IsValid(Candidate) || !GILightingState::GetKind(Candidate, Kind)
                || (!Binding.ComponentName.IsNone() && Candidate->GetFName() != Binding.ComponentName)) continue;
            if (Found)
            {
                OutError = FString::Printf(TEXT("%s has multiple lights. Specify Component Name."), *Actor->GetActorLabel());
                return false;
            }
            Found = Candidate;
        }
        if (!Found || Components.Contains(Found))
        {
            OutError = FString::Printf(TEXT("Component for %s is missing/unsupported, or bound more than once."),
                *Binding.LightId.ToString());
            return false;
        }
        Components.Add(Found);
        OutLights.Add(Binding.LightId, Found);
    }
    return true;
}

void AGILightingStateManager::Report(const FString& Message, bool bSuccess)
{
    LastOperation = (bSuccess ? TEXT("OK: ") : TEXT("ERROR: ")) + Message;
    if (bSuccess)
    {
        UE_LOG(LogGILightingState, Display, TEXT("%s"), *LastOperation);
    }
    else
    {
        UE_LOG(LogGILightingState, Error, TEXT("%s"), *LastOperation);
    }
}

void AGILightingStateManager::AddLightsFromActors(const TArray<AActor*>& Actors)
{
    FString Error;
    if (!CheckEditorWorld(Error)) { Report(Error, false); return; }
    const FScopedTransaction Transaction(NSLOCTEXT("GILighting", "AddBindings", "Add GI light bindings"));
    Modify();
    int32 Added = 0;
    for (AActor* Actor : Actors)
    {
        if (!IsValid(Actor) || Actor == this || Actor->GetWorld() != GetWorld()) continue;
        TInlineComponentArray<ULightComponentBase*> Components(Actor);
        for (ULightComponentBase* Component : Components)
        {
            EGILightKind Kind;
            if (!GILightingState::GetKind(Component, Kind)) continue;
            const bool bExists = Bindings.ContainsByPredicate([&](const FGILightBinding& Binding)
            {
                return Binding.Actor.Get() == Actor
                    && (Binding.ComponentName == Component->GetFName()
                        || (Binding.ComponentName.IsNone() && Components.Num() == 1));
            });
            if (bExists) continue;
            FGILightBinding Binding;
            Binding.Actor = Actor;
            Binding.ComponentName = Component->GetFName();
            // Generate once and preserve on subsequent discovery. IDs may be renamed before collecting states.
            const FString BaseId = Actor->GetActorLabel() + TEXT("_") + Component->GetName();
            Binding.LightId = FName(*BaseId);
            int32 Suffix = 1;
            while (Bindings.ContainsByPredicate([&](const FGILightBinding& Existing) { return Existing.LightId == Binding.LightId; }))
                Binding.LightId = FName(*FString::Printf(TEXT("%s_%d"), *BaseId, Suffix++));
            Bindings.Add(MoveTemp(Binding));
            ++Added;
        }
    }
    MarkPackageDirty();
    Report(FString::Printf(TEXT("Added %d lights; %d total bindings. Only loaded actors were scanned."), Added, Bindings.Num()), true);
}

bool AGILightingStateManager::TryCaptureScene(FGILightingState& OutState, FString& OutError) const
{
    TMap<FName, ULightComponentBase*> Lights;
    if (!ResolveBindings(Lights, OutError)) return false;
    FGILightingState Captured = WorkingState;
    Captured.SchemaVersion = 1;
    Captured.SourceMap = GetWorld()->GetOutermost()->GetName();
    Captured.CapturedAtUtc = FDateTime::UtcNow();
    Captured.Lights.Reset();
    for (const FGILightBinding& Binding : Bindings)
    {
        FGILightStateEntry& Entry = Captured.Lights.AddDefaulted_GetRef();
        Entry.LightId = Binding.LightId;
        GILightingState::Capture(Lights.FindChecked(Binding.LightId), Entry);
    }
    if (!GILightingState::ValidateState(Captured, OutError)) return false;
    OutState = MoveTemp(Captured);
    return true;
}

bool AGILightingStateManager::TryApplyState(const FGILightingState& State, FString& OutError)
{
    if (!GILightingState::ValidateState(State, OutError)) return false;
    TMap<FName, ULightComponentBase*> Lights;
    if (!ResolveBindings(Lights, OutError)) return false;
    // Exact-set matching prevents a new/unrecorded bound light from silently contaminating a state.
    if (Lights.Num() != State.Lights.Num())
    {
        OutError = TEXT("State and bindings contain different numbers of lights. Rebind or recapture explicitly.");
        return false;
    }
    for (const FGILightStateEntry& Entry : State.Lights)
    {
        ULightComponentBase* const* Found = Lights.Find(Entry.LightId);
        EGILightKind Kind;
        if (!Found || !GILightingState::GetKind(*Found, Kind) || Kind != Entry.Kind)
        {
            OutError = FString::Printf(TEXT("Missing binding or light-type mismatch for %s. Nothing was applied."), *Entry.LightId.ToString());
            return false;
        }
    }
    const FScopedTransaction Transaction(NSLOCTEXT("GILighting", "ApplyState", "Apply GI lighting state"));
    // A PostEditChange may reconstruct all components on a blueprint actor: resolve again each time.
    for (const FGILightStateEntry& Entry : State.Lights)
    {
        Lights.Reset();
        if (!ResolveBindings(Lights, OutError)) return false;
        GILightingState::Apply(Lights.FindChecked(Entry.LightId), Entry);
    }
    if (GEditor) GEditor->RedrawLevelEditingViewports();
    return true;
}
#endif

void AGILightingStateManager::AddAllLoadedLights()
{
#if WITH_EDITOR
    FString Error;
    if (!CheckEditorWorld(Error)) { Report(Error, false); return; }
    TArray<AActor*> Actors;
    for (TActorIterator<AActor> It(GetWorld()); It; ++It) Actors.Add(*It);
    Actors.Sort([](const AActor& A, const AActor& B) { return A.GetPathName() < B.GetPathName(); });
    AddLightsFromActors(Actors);
#endif
}

void AGILightingStateManager::AddSelectedLights()
{
#if WITH_EDITOR
    TArray<AActor*> Actors;
    if (GEditor)
        for (FSelectionIterator It(*GEditor->GetSelectedActors()); It; ++It)
            if (AActor* Actor = Cast<AActor>(*It)) Actors.Add(Actor);
    AddLightsFromActors(Actors);
#endif
}

void AGILightingStateManager::CaptureSceneToWorkingState()
{
#if WITH_EDITOR
    FString Error;
    FGILightingState Captured;
    if (!TryCaptureScene(Captured, Error)) { Report(Error, false); return; }
    const FScopedTransaction Transaction(NSLOCTEXT("GILighting", "Capture", "Capture GI lighting state"));
    Modify();
    WorkingState = MoveTemp(Captured);
    MarkPackageDirty();
    Report(FString::Printf(TEXT("Captured %d lights into Working State. Data Asset unchanged."), WorkingState.Lights.Num()), true);
#endif
}

void AGILightingStateManager::ApplyWorkingState()
{
#if WITH_EDITOR
    FString Error;
    if (!TryApplyState(WorkingState, Error)) { Report(Error, false); return; }
    Report(TEXT("Applied Working State. Static/precomputed lighting must be rebuilt separately; sky capture updates asynchronously."), true);
#endif
}

void AGILightingStateManager::LoadDataAsset()
{
#if WITH_EDITOR
    FString Error;
    if (!CheckEditorWorld(Error)) { Report(Error, false); return; }
    if (!StateAsset) { Report(TEXT("Choose a State Asset first."), false); return; }
    if (!GILightingState::ValidateState(StateAsset->State, Error)) { Report(Error, false); return; }
    const FScopedTransaction Transaction(NSLOCTEXT("GILighting", "Load", "Load GI lighting state"));
    Modify();
    WorkingState = StateAsset->State;
    MarkPackageDirty();
    Report(TEXT("Loaded Data Asset into Working State. Scene unchanged."), true);
#endif
}

void AGILightingStateManager::LoadAndApplyDataAsset()
{
#if WITH_EDITOR
    if (!StateAsset) { Report(TEXT("Choose a State Asset first."), false); return; }
    FString Error;
    const FScopedTransaction Transaction(NSLOCTEXT("GILighting", "LoadApply", "Load and apply GI lighting state"));
    if (!TryApplyState(StateAsset->State, Error)) { Report(Error, false); return; }
    Modify();
    WorkingState = StateAsset->State;
    MarkPackageDirty();
    Report(TEXT("Loaded and applied Data Asset. Rebuild baked lighting separately; wait for sky capture before comparing."), true);
#endif
}

void AGILightingStateManager::WriteWorkingStateToDataAsset()
{
#if WITH_EDITOR
    FString Error;
    if (!CheckEditorWorld(Error)) { Report(Error, false); return; }
    if (!StateAsset) { Report(TEXT("Choose a State Asset, or use Create New Data Asset."), false); return; }
    if (!GILightingState::ValidateState(WorkingState, Error)) { Report(Error, false); return; }
    const FScopedTransaction Transaction(NSLOCTEXT("GILighting", "Write", "Write GI lighting Data Asset"));
    StateAsset->Modify();
    StateAsset->State = WorkingState;
    StateAsset->PostEditChange();
    StateAsset->MarkPackageDirty();
    Report(TEXT("Wrote Working State to Data Asset. Save the asset to persist it to disk."), true);
#endif
}

void AGILightingStateManager::CaptureSceneToDataAsset()
{
#if WITH_EDITOR
    if (!StateAsset) { Report(TEXT("Choose a State Asset first. To create one, capture Working State then Create New Data Asset."), false); return; }
    FString Error;
    FGILightingState Captured;
    if (!TryCaptureScene(Captured, Error)) { Report(Error, false); return; }
    const FScopedTransaction Transaction(NSLOCTEXT("GILighting", "CaptureAsset", "Capture scene to GI Data Asset"));
    Modify();
    WorkingState = MoveTemp(Captured);
    MarkPackageDirty();
    WriteWorkingStateToDataAsset();
#endif
}

void AGILightingStateManager::CreateNewDataAsset()
{
#if WITH_EDITOR
    FString Error;
    if (!CheckEditorWorld(Error) || !GILightingState::ValidateState(WorkingState, Error)) { Report(Error, false); return; }
    UDataAssetFactory* Factory = NewObject<UDataAssetFactory>();
    Factory->DataAssetClass = UGILightingStateDataAsset::StaticClass();
    IAssetTools& AssetTools = FModuleManager::LoadModuleChecked<FAssetToolsModule>("AssetTools").Get();
    UObject* Created = AssetTools.CreateAssetWithDialog(TEXT("DA_GILightingState"), TEXT("/Game/Lighting/GIStates"),
        UGILightingStateDataAsset::StaticClass(), Factory, FName(TEXT("GILightingState")), false);
    if (!Created) { Report(TEXT("Asset creation cancelled."), true); return; }
    const FScopedTransaction Transaction(NSLOCTEXT("GILighting", "AssignAsset", "Assign new GI lighting Data Asset"));
    Modify();
    StateAsset = CastChecked<UGILightingStateDataAsset>(Created);
    MarkPackageDirty();
    WriteWorkingStateToDataAsset();
#endif
}
