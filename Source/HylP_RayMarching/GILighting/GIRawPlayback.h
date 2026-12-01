#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "GIRawPlayback.generated.h"

UENUM()
enum class EGIOfflinePlaybackMode : uint8 { Original, Prediction, NativeHQ, Error, RawHQError };

/** Diagnostic light-only playback of archived solver geometry; no source-map mutation. */
UCLASS(HideCategories=(Replication, Physics, Collision))
class HYLP_RAYMARCHING_API AGIRawPlayback : public AActor
{
    GENERATED_BODY()
public:
    AGIRawPlayback();
    UPROPERTY(EditAnywhere, Category="GI Raw Playback") FString ArchiveDirectory;
    UPROPERTY(EditAnywhere, Category="GI Raw Playback") FString DatasetDirectory;
    UPROPERTY(VisibleAnywhere, Transient, Category="GI Raw Playback") FString Status;
    /** 0 = HQ, 1 = LQ coefficients. Both pairs remain in the dataset. */
    UPROPERTY(EditAnywhere, Category="GI Raw Playback", meta=(ClampMin="0", ClampMax="1")) int32 CoefficientPair = 0;
    UPROPERTY(EditAnywhere, Category="GI Raw Playback") EGIOfflinePlaybackMode PreviewMode=EGIOfflinePlaybackMode::Original;
    UPROPERTY(EditAnywhere, Category="GI Raw Playback") float DisplayGain=1.f;
    UPROPERTY(EditAnywhere, Category="GI Raw Playback") float ErrorScale=.02f;
    UFUNCTION() void ApplyDisplaySettings();
    UFUNCTION(CallInEditor, Category="GI Raw Playback") void ConvertArchive();
    UFUNCTION(CallInEditor, Category="GI Raw Playback") void BuildPlayback();
    UFUNCTION(CallInEditor, Category="GI Raw Playback") void ClearPlayback();
private:
    UPROPERTY(Transient) TArray<TObjectPtr<UObject>> Resources;
    UPROPERTY(Transient) TArray<TObjectPtr<UObject>> TextureResources;
    UPROPERTY(Transient) TArray<TObjectPtr<class UMaterialInstanceDynamic>> PlaybackMaterials;
    UPROPERTY(Transient) TArray<TObjectPtr<UStaticMeshComponent>> PlaybackComponents;
    FString CachedGeometryKey;
};
