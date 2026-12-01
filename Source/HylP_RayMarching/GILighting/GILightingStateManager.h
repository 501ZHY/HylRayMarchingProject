#pragma once

#include "CoreMinimal.h"
#include "Containers/Ticker.h"
#include "GameFramework/Actor.h"
#include "GILightingStateDataAsset.h"
#include "GILightingStateManager.generated.h"

class ULightComponentBase;
class FJsonObject;

USTRUCT(BlueprintType)
struct FGIRandomLightSettings
{
    GENERATED_BODY()
    UPROPERTY(EditAnywhere, Category="Random") int32 Seed=1337;
    /** Empty selects all lights of the enabled kinds; otherwise only these IDs. */
    UPROPERTY(EditAnywhere, Category="Random") TArray<FName> LightIds;
    UPROPERTY(EditAnywhere, Category="Random") bool bDirectional=true;
    UPROPERTY(EditAnywhere, Category="Random") bool bSky=true;
    UPROPERTY(EditAnywhere, Category="Random") bool bLocalLights=false;
    UPROPERTY(EditAnywhere, Category="Random", meta=(ClampMin="0")) float IntensityMultiplierMin=0.5f;
    UPROPERTY(EditAnywhere, Category="Random", meta=(ClampMin="0")) float IntensityMultiplierMax=1.5f;
    UPROPERTY(EditAnywhere, Category="Random", meta=(ClampMin="-89",ClampMax="89")) float SunPitchMin=-75.0f;
    UPROPERTY(EditAnywhere, Category="Random", meta=(ClampMin="-89",ClampMax="89")) float SunPitchMax=-5.0f;
    UPROPERTY(EditAnywhere, Category="Random", meta=(ClampMin="0",ClampMax="180")) float SunYawJitter=30.0f;
    UPROPERTY(EditAnywhere, Category="Random") bool bTemperature=true;
    UPROPERTY(EditAnywhere, Category="Random", meta=(ClampMin="1700",ClampMax="12000")) float TemperatureMin=4500.0f;
    UPROPERTY(EditAnywhere, Category="Random", meta=(ClampMin="1700",ClampMax="12000")) float TemperatureMax=7500.0f;
    /** Off samples use zero intensity so light bindings and Stationary mobility stay unchanged. */
    UPROPERTY(EditAnywhere, Category="Random", meta=(DisplayName="随机关闭局部灯")) bool bRandomLocalOff=false;
    UPROPERTY(EditAnywhere, Category="Random", meta=(EditCondition="bRandomLocalOff",ClampMin="0",ClampMax="1",DisplayName="局部灯关闭概率")) float LocalOffProbability=0.2f;
    /** Explicit RGB variation overrides temperature for selected local lights only. */
    UPROPERTY(EditAnywhere, Category="Random", meta=(DisplayName="随机局部灯 RGB 颜色（替代色温）")) bool bRandomLocalColor=false;
    UPROPERTY(EditAnywhere, Category="Random", meta=(EditCondition="bRandomLocalColor",ClampMin="0",ClampMax="1",DisplayName="颜色饱和度上限")) float LocalColorSaturationMax=0.7f;
};

USTRUCT(BlueprintType)
struct FGIFunctionalLightSettings
{
    GENERATED_BODY()
    /** Added after the random split. Functional states are always training-only. */
    UPROPERTY(EditAnywhere, Category="Functional", meta=(DisplayName="生成时追加全暗 + 逐灯点亮")) bool bEnabled=true;
    UPROPERTY(EditAnywhere, Category="Functional", meta=(DisplayName="追加当前参考状态")) bool bReference=false;
    UPROPERTY(EditAnywhere, Category="Functional", meta=(DisplayName="追加逐灯半强度")) bool bHalfIntensity=false;
    UPROPERTY(EditAnywhere, Category="Functional", meta=(DisplayName="追加逐灯 RGB 三原色")) bool bRGBPrimaries=false;
    UPROPERTY(EditAnywhere, Category="Functional", meta=(DisplayName="追加参考状态逐灯关闭")) bool bLeaveOneOut=false;
    UPROPERTY(EditAnywhere, Category="Functional", meta=(DisplayName="保留太阳天光背景 + 逐个点亮局部灯")) bool bLocalWithEnvironment=false;
};

USTRUCT(BlueprintType)
struct FGITrainingState
{
    GENERATED_BODY()
    UPROPERTY(EditAnywhere, Category="Training") bool bValidation=false;
    UPROPERTY(VisibleAnywhere, Category="Training") FString Purpose;
    UPROPERTY(VisibleAnywhere, Category="Training") FName SourceLightId;
    UPROPERTY(EditAnywhere, Category="Training") FGILightingState State;
};

/** Bindings live in the map; reusable Data Assets only store LightId and parameters. */
USTRUCT(BlueprintType)
struct HYLP_RAYMARCHING_API FGILightBinding
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Binding")
    FName LightId;

    /** Soft reference avoids forcing World Partition actors to stay loaded. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Binding")
    TSoftObjectPtr<AActor> Actor;

    /** Leave empty only if this actor has exactly one supported light component. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Binding")
    FName ComponentName;
};

/** Explicit editor actions only: no Tick, construction-script application, or automatic baking. */
UCLASS(BlueprintType, HideCategories = (Rendering, Replication, Collision, Input, HLOD, Physics))
class HYLP_RAYMARCHING_API AGILightingStateManager : public AActor
{
    GENERATED_BODY()

public:
    AGILightingStateManager();
    virtual void BeginDestroy() override;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "GI Lighting|1 Bindings", meta = (TitleProperty = "LightId"))
    TArray<FGILightBinding> Bindings;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "GI Lighting|2 Data Asset")
    TObjectPtr<UGILightingStateDataAsset> StateAsset;

    /** Editable staging area. Edit parameters here, then explicitly apply. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "GI Lighting|3 Working State")
    FGILightingState WorkingState;

    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|4 Status")
    FString LastOperation;

    /** CPU Lightmass quality for the next raw archive build. */
    UPROPERTY(EditAnywhere, Category = "GI Lighting|5 Raw Export")
    TEnumAsByte<ELightingBuildQuality> RawExportQuality = Quality_Preview;

    /** Last archive root; includes the state snapshot and one solver job directory. */
    UPROPERTY(VisibleAnywhere, Category = "GI Lighting|5 Raw Export")
    FString LastRawExportDirectory;

    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|5 Raw Export")
    FString RawExportProgress;

    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|6 Pairing Validation")
    FString PairingStatus = TEXT("Not checked");
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|6 Pairing Validation")
    FString PairingCheckedDirectory;
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|6 Pairing Validation")
    FString PairingCaptureId;
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|6 Pairing Validation")
    int32 PairingMappingCount = 0;
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|6 Pairing Validation")
    int32 PairingHQTextureCount = 0;
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|6 Pairing Validation")
    int32 PairingMipCount = 0;
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|6 Pairing Validation")
    FString PairingCheckedAtUtc;
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|6 Pairing Validation", meta=(MultiLine=true))
    FString PairingDetails;

    /** Shared input for the GI Lighting window. Empty uses the last capture. */
    UPROPERTY(EditAnywhere, Category="GI Lighting|Validation") FString HQValidationDirectory;
    /** GPU comparison includes the CPU reference in the same report. */
    UPROPERTY(EditAnywhere, Category="GI Lighting|Validation") bool bHQValidationUseGPU=true;
    UFUNCTION() void RunHQValidation();
    UFUNCTION() void ValidateHQInput();

    /** Find newest raw capture in this project's Saved/GIRawLightmaps (excluding automation fixtures and datasets), then verify all paired files. */
    UFUNCTION(Category = "GI Lighting|6 Pairing Validation")
    void ValidateLatestCapturePairing();

    /** Empty uses Last Raw Export Directory. Reads archives only; does not load the source map. */
    UPROPERTY(EditAnywhere, Category = "GI Lighting|7 CPU HQ Comparison", meta=(ContentDir))
    FString CPUComparisonDirectory;
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|7 CPU HQ Comparison")
    FString CPUComparisonStatus = TEXT("Not run");
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|7 CPU HQ Comparison")
    FString CPUComparisonReportDirectory;

    UFUNCTION(Category = "GI Lighting|7 CPU HQ Comparison")
    void RunCPUHQComparison();
    UFUNCTION(Category = "GI Lighting|7 CPU HQ Comparison")
    void OpenCPUHQReportFolder();

    /** Empty uses CPU Comparison Directory, then Last Raw Export Directory. */
    UPROPERTY(EditAnywhere, Category = "GI Lighting|8 GPU HQ Comparison")
    FString GPUComparisonDirectory;
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|8 GPU HQ Comparison")
    FString GPUComparisonStatus = TEXT("Not run");
    UPROPERTY(VisibleAnywhere, Transient, Category = "GI Lighting|8 GPU HQ Comparison")
    FString GPUComparisonReportDirectory;
    UFUNCTION(Category = "GI Lighting|8 GPU HQ Comparison")
    void RunGPUHQComparison();
    UFUNCTION(Category = "GI Lighting|8 GPU HQ Comparison")
    void OpenGPUHQReportFolder();

    /** Each successful comparison publishes a new immutable version and protects its capture. */
    UPROPERTY(EditAnywhere, Category="GI Lighting|9 Baselines") bool bArchiveComparisonBaselines=true;
    /** Empty uses the last GPU report, then CPU report. Can archive an existing completed report. */
    UPROPERTY(EditAnywhere, Category="GI Lighting|9 Baselines") FString BaselineSourceReportDirectory;
    /** Last saved version; may also select an existing immutable version for verification. */
    UPROPERTY(EditAnywhere, Category="GI Lighting|9 Baselines") FString LastBaselineDirectory;
    UPROPERTY(VisibleAnywhere, Transient, Category="GI Lighting|9 Baselines") FString BaselineStatus;
    UFUNCTION(Category="GI Lighting|9 Baselines") void SaveComparisonAsBaseline();
    UFUNCTION(Category="GI Lighting|9 Baselines") void VerifySavedBaseline();

    UPROPERTY(EditAnywhere, Category="GI Lighting|10 Random Lights") FGIRandomLightSettings RandomLights;
    /** Applies a reproducible random variation of current bound scene lights; advances seed after success. */
    UFUNCTION(Category="GI Lighting|10 Random Lights") void RandomizeSceneLights();

    UPROPERTY(EditAnywhere, Category="GI Lighting|11 Training Batch", meta=(ClampMin="2",ClampMax="256",DisplayName="随机状态数量（功能状态另加）")) int32 TrainingStateCount=16;
    UPROPERTY(EditAnywhere, Category="GI Lighting|11 Training Batch", meta=(DisplayName="功能状态选项")) FGIFunctionalLightSettings FunctionalStates;
    UPROPERTY() FGILightingState FunctionalReferenceState;
    UPROPERTY() bool bHasFunctionalReference=false;
    /** Append to an existing plan without changing its random states or validation assignment. */
    UFUNCTION() void AppendFunctionalTrainingStates();
    UPROPERTY(EditAnywhere, Category="GI Lighting|11 Training Batch", meta=(ClampMin="1",ClampMax="255")) int32 ValidationStateCount=4;
    UPROPERTY(EditAnywhere, Category="GI Lighting|11 Training Batch") int32 TrainingSplitSeed=2026;
    UPROPERTY(EditAnywhere, Category="GI Lighting|11 Training Batch") FString TrainingBatchName=TEXT("GITraining");
    /** Generated from one captured reference state. Starting a batch freezes this plan to disk. */
    UPROPERTY(EditAnywhere, Category="GI Lighting|11 Training Batch") TArray<FGITrainingState> TrainingStates;
    /** Zero-based index in Training States. Changing the index alone does not apply it. */
    UPROPERTY(EditAnywhere, Category="GI Lighting|11 Training Batch", meta=(ClampMin="0", UIMin="0")) int32 SelectedTrainingStateIndex=0;
    UPROPERTY(VisibleAnywhere, Transient, Category="GI Lighting|11 Training Batch") FString TrainingStatePreviewStatus=TEXT("No training state applied");
    /** Apply selected lights to the scene and Working State. Does not bake or load baked lighting. */
    UFUNCTION(Category="GI Lighting|11 Training Batch") void ApplySelectedTrainingState();
    /** Select and apply the previous state, wrapping at the beginning. */
    UFUNCTION(Category="GI Lighting|11 Training Batch") void PreviousTrainingState();
    /** Select and apply the next state, wrapping at the end. */
    UFUNCTION(Category="GI Lighting|11 Training Batch") void NextTrainingState();
    /** CPU baseline for every state is mandatory. Optionally also run GPU comparison for every state. */
    UPROPERTY(EditAnywhere, Category="GI Lighting|11 Training Batch") bool bTrainingGPUComparison=false;
    /** Training states are stored together as a complete batch. No automatic capture deletion. */
    UPROPERTY(EditAnywhere, Category="GI Lighting|11 Training Batch") FString TrainingBatchDirectory;
    UPROPERTY(VisibleAnywhere, Transient, Category="GI Lighting|11 Training Batch") FString TrainingBatchStatus=TEXT("Not started");
    UFUNCTION(Category="GI Lighting|11 Training Batch") void GenerateRandomTrainingStates();
    UFUNCTION(Category="GI Lighting|11 Training Batch") void StartTrainingBatch();
    UFUNCTION(Category="GI Lighting|11 Training Batch") void ResumeTrainingBatch();
    /** Stops between states; a running solve is allowed to finish. */
    UFUNCTION(Category="GI Lighting|11 Training Batch") void PauseTrainingBatch();
    UFUNCTION(Category="GI Lighting|11 Training Batch") void ValidateTrainingBatch();

    /** Capture actual scene parameters, then run CPU Lightmass with pre-quantization export. */
    UFUNCTION(Category = "GI Lighting|5 Raw Export")
    void BuildCPUAndExportRaw();

    /** Read completion markers and verify file checksums from the last export. */
    UFUNCTION(Category = "GI Lighting|5 Raw Export")
    void ValidateLastRawExport();

    /** Append supported lights from currently loaded actors; keep existing IDs and bindings. */
    UFUNCTION(Category = "GI Lighting|1 Bindings")
    void AddAllLoadedLights();

    UFUNCTION(Category = "GI Lighting|1 Bindings")
    void AddSelectedLights();

    /** Scene -> working state. Does not overwrite a Data Asset. */
    UFUNCTION(Category = "GI Lighting|3 Working State")
    void CaptureSceneToWorkingState();

    /** Working state -> scene. Validates the entire state before changing any light. */
    UFUNCTION(Category = "GI Lighting|3 Working State")
    void ApplyWorkingState();

    /** Data Asset -> working state, without modifying the scene. */
    UFUNCTION(Category = "GI Lighting|2 Data Asset")
    void LoadDataAsset();

    UFUNCTION(Category = "GI Lighting|2 Data Asset")
    void LoadAndApplyDataAsset();

    /** Working state -> selected Data Asset. Marks dirty; use normal Save to persist to disk. */
    UFUNCTION(Category = "GI Lighting|2 Data Asset")
    void WriteWorkingStateToDataAsset();

    /** Scene -> working state -> selected Data Asset. */
    UFUNCTION(Category = "GI Lighting|2 Data Asset")
    void CaptureSceneToDataAsset();

    /** Export working state to a new asset using the Content Browser save-location dialog. */
    UFUNCTION(Category = "GI Lighting|2 Data Asset")
    void CreateNewDataAsset();

#if WITH_EDITOR
    // Shared implementation for editor actions and automated round-trip tests.
    bool IsGIWorkBusy() const;
    bool IsTrainingBatchRunning() const { return bTrainingBatchRunning; }
    bool TryCaptureScene(FGILightingState& OutState, FString& OutError) const;
    bool TryApplyState(const FGILightingState& State, FString& OutError);
#endif

private:
#if WITH_EDITOR
    FDelegateHandle RawBuildFailedHandle;
    FDelegateHandle RawBuildSucceededHandle;
    FTSTicker::FDelegateHandle RawCaptureTicker;
    bool bRawCaptureFailed = false;
    bool bRawWorldPartitionRunning = false;
    FTSTicker::FDelegateHandle TrainingTicker;
    bool bTrainingBatchRunning=false;
    bool bTrainingWaitingForCapture=false;
    bool bTrainingPauseRequested=false;
    int32 TrainingNextState=0;
    FString TrainingExpectedCapture;
    TArray<FGITrainingState> FrozenTrainingStates;
    TSharedPtr<FJsonObject> TrainingManifest;
    bool TickTrainingBatch(float DeltaTime);
    void ApplyTrainingStateIndex(int32 Index);
    void FailTrainingBatch(const FString& Error);
    bool PublishComparisonBaseline(const FString& ReportDirectory,FString& Error);
    bool PollRawCapture(float DeltaTime);
    void OnRawBuildFailed();
    bool WriteRawCaptureSnapshot(FString& OutError);
    void ClearPendingRawExport();
    bool CheckEditorWorld(FString& OutError) const;
    bool ResolveBindings(TMap<FName, ULightComponentBase*>& OutLights, FString& OutError) const;
    void AddLightsFromActors(const TArray<AActor*>& Actors);
    void Report(const FString& Message, bool bSuccess);
#endif
};
