#pragma once
#include "CoreMinimal.h"
#include "Widgets/SCompoundWidget.h"
#include "HAL/PlatformProcess.h"
class FJsonObject;
template<typename OptionType> class SComboBox;
DECLARE_DELEGATE_OneParam(FGITrainingOpenPlayback,const FString&);

class SGITrainingPipeline : public SCompoundWidget
{
public:
    SLATE_BEGIN_ARGS(SGITrainingPipeline){}
        SLATE_ATTRIBUTE(FString,ManagerBatch)
        SLATE_ATTRIBUTE(bool,CaptureBusy)
        SLATE_EVENT(FGITrainingOpenPlayback,OnOpenPlayback)
    SLATE_END_ARGS()
    void Construct(const FArguments& Args);
    virtual ~SGITrainingPipeline()override;
    bool IsRunning()const{return Running;}
    bool StartStage(const FString& Stage);
    void Refresh();
#if WITH_DEV_AUTOMATION_TESTS
    void SetTestPaths(const FString& InBatch,const FString& InWorkspace){Batch=InBatch;Workspace=InWorkspace;JobDirectory.Empty();InspectBatch();}
    FString GetMessage()const{return Message;}
#endif
private:
    TAttribute<FString> ManagerBatch;
    TAttribute<bool> CaptureBusy;
    FGITrainingOpenPlayback OpenPlayback;
    FString Batch,Workspace,Prepared,JobDirectory,Message,BatchSummary,LogTail,ArtifactSummary,InspectedBatch;
    FProcHandle Process;
    TSharedPtr<FJsonObject> Metadata;
    TArray<TSharedPtr<FJsonObject>> ReferenceStates;
    TSharedPtr<SComboBox<TSharedPtr<FJsonObject>>> ReferencePicker;
    int32 StateIndex=0,StateCount=0,SmokeSteps=3000,BatchSize=8192;
    bool Running=false,BatchComplete=false,WorkspaceCompatible=true;
    bool bPhysicalLightInputs=false;
    FString ReadinessSummary,QualitySummary;
    int32 QualityMaximum=100000,QualityEvery=1000;
    float Fraction=0;
    void SavePreferences();
    void InspectBatch();
    void NewWorkspace();
    bool CanStage(const FString& Stage)const;
    FString Artifact(const TCHAR* Key)const;
    void OpenArtifact(const TCHAR* Key);
    TSharedRef<SWidget> StageButton(const TCHAR* Label,const TCHAR* Stage);
    TSharedRef<SWidget> Number(const TCHAR* Label,int32& Value,int32 Minimum,int32 Maximum);
};
