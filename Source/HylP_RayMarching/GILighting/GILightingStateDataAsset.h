#pragma once

#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "Components/SkyLightComponent.h"
#include "Engine/EngineTypes.h"
#include "GILightingStateDataAsset.generated.h"

class UMaterialInterface;
class UTexture;
class UTextureCube;
class UTextureLightProfile;

UENUM(BlueprintType)
enum class EGILightKind : uint8
{
    Directional, Point, Spot, Rect, Sky
};

USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGICommonLightParameters
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float Intensity = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    FColor LightColor = FColor::White;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool bAffectsWorld = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool CastShadows = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool CastStaticShadows = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool CastDynamicShadows = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float IndirectLightingIntensity = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float VolumetricScatteringIntensity = 1.0f;

};

USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGILightLightParameters
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float Temperature = 6500.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool bUseTemperature = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float SpecularScale = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float DiffuseScale = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    TObjectPtr<UTextureLightProfile> IESTexture = nullptr;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool bUseIESBrightness = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float IESBrightnessScale = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    TObjectPtr<UMaterialInterface> LightFunctionMaterial = nullptr;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    FVector LightFunctionScale = FVector(1024.0);

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float LightFunctionFadeDistance = 100000.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float DisabledBrightness = 0.5f;

};

USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGILocalLightParameters
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    ELightUnits IntensityUnits = ELightUnits::Lumens;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float AttenuationRadius = 1000.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float InverseExposureBlend = 0.0f;

    UPROPERTY(EditAnywhere, Category = "Light")
    FLightmassPointLightSettings LightmassSettings = {};

};

USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGIPointLightParameters
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool bUseInverseSquaredFalloff = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float LightFalloffExponent = 8.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float SourceRadius = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float SoftSourceRadius = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float SourceLength = 0.0f;

};

USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGISpotLightParameters
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float InnerConeAngle = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float OuterConeAngle = 44.0f;

};

USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGIRectLightParameters
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float SourceWidth = 64.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float SourceHeight = 64.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float BarnDoorAngle = 88.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float BarnDoorLength = 20.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    TObjectPtr<UTexture> SourceTexture = nullptr;

};

USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGIDirectionalLightParameters
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float LightSourceAngle = 0.5357f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float LightSourceSoftAngle = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool bAtmosphereSunLight = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    int32 AtmosphereSunLightIndex = 0;

    UPROPERTY(EditAnywhere, Category = "Light")
    FLightmassDirectionalLightSettings LightmassSettings = {};

};

USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGISkyLightParameters
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    TEnumAsByte<ESkyLightSourceType> SourceType = SLS_CapturedScene;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    TObjectPtr<UTextureCube> Cubemap = nullptr;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float SourceCubemapAngle = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    int32 CubemapResolution = 128;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float SkyDistanceThreshold = 150000.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool bRealTimeCapture = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool bCaptureEmissiveOnly = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    bool bLowerHemisphereIsBlack = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    FLinearColor LowerHemisphereColor = FLinearColor::Black;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float OcclusionMaxDistance = 1000.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float Contrast = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float OcclusionExponent = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    float MinOcclusion = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Light")
    FColor OcclusionTint = FColor::Black;

};

/** One component's authored settings, independent of a particular map or atlas. */
USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGILightStateEntry
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Identity")
    FName LightId;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Identity")
    EGILightKind Kind = EGILightKind::Directional;

    /** Component world transform; also supports lights inside actors with multiple components. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Transform")
    FTransform WorldTransform = FTransform::Identity;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Transform")
    TEnumAsByte<EComponentMobility::Type> Mobility = EComponentMobility::Static;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Visibility")
    bool bVisible = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Visibility")
    bool bHiddenInGame = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Parameters")
    FGICommonLightParameters Common;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Parameters", meta = (EditCondition = "Kind != EGILightKind::Sky", EditConditionHides))
    FGILightLightParameters Light;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Parameters", meta = (EditCondition = "Kind == EGILightKind::Point || Kind == EGILightKind::Spot || Kind == EGILightKind::Rect", EditConditionHides))
    FGILocalLightParameters Local;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Parameters", meta = (EditCondition = "Kind == EGILightKind::Point || Kind == EGILightKind::Spot", EditConditionHides))
    FGIPointLightParameters Point;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Parameters", meta = (EditCondition = "Kind == EGILightKind::Spot", EditConditionHides))
    FGISpotLightParameters Spot;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Parameters", meta = (EditCondition = "Kind == EGILightKind::Rect", EditConditionHides))
    FGIRectLightParameters Rect;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Parameters", meta = (EditCondition = "Kind == EGILightKind::Directional", EditConditionHides))
    FGIDirectionalLightParameters Directional;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Parameters", meta = (EditCondition = "Kind == EGILightKind::Sky", EditConditionHides))
    FGISkyLightParameters Sky;

};

USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGILightingState
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "State")
    FName StateId = TEXT("NewState");

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "State", meta = (MultiLine = true))
    FString Description;

    /** Metadata only; does not drive a sky blueprint or change exposure. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "State", meta = (ClampMin = "0", ClampMax = "24"))
    float TimeOfDayHours = 12.0f;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Provenance")
    int32 SchemaVersion = 1;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Provenance")
    FString SourceMap;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Provenance")
    FDateTime CapturedAtUtc;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "State", meta = (TitleProperty = "LightId"))
    TArray<FGILightStateEntry> Lights;
};

/** Create via Miscellaneous > Data Asset, or the manager's Create New Data Asset button. */
UCLASS(BlueprintType)
class HYLP_RAYMARCHING_API UGILightingStateDataAsset : public UDataAsset
{
    GENERATED_BODY()

public:
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "GI Lighting")
    FGILightingState State;
};
