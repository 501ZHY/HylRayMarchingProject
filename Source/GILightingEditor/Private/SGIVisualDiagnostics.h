#pragma once
#include "CoreMinimal.h"
#include "Widgets/SCompoundWidget.h"
#include "HAL/PlatformProcess.h"
class FJsonObject;
template<typename T> class SComboBox;
DECLARE_DELEGATE_RetVal(TSharedPtr<FJsonObject>,FGIGetCamera);
DECLARE_DELEGATE_OneParam(FGISetCamera,TSharedPtr<FJsonObject>);
class SGIVisualDiagnostics : public SCompoundWidget
{
public:
    SLATE_BEGIN_ARGS(SGIVisualDiagnostics){}
        SLATE_ATTRIBUTE(FString,Dataset)
        SLATE_ATTRIBUTE(FString,SourceMap)
        SLATE_EVENT(FGIGetCamera,GetCamera)
        SLATE_EVENT(FGISetCamera,SetCamera)
    SLATE_END_ARGS()
    void Construct(const FArguments& Args);
    virtual ~SGIVisualDiagnostics()override;
    void SaveCamera();
    bool Start();
    void Refresh();
    void OpenReport();
    bool IsRunning()const{return Running;}
    FString GetStatus()const{return Status;}
#if WITH_DEV_AUTOMATION_TESTS
    void SetTestPlan(const FString& Path){PlanPath=Path;LoadPlan();}
    void AddTestRegions();
    void ExerciseReport();
    FString GetOutput()const{return Output;}
    TSharedPtr<class SWindow> GetReportWindow()const{return ReportWindow;}
    bool IsReportReady()const{return ReportReady;}
    bool IsReportInteractive()const{return ReportInteractive;}
#endif
private:
    TAttribute<FString> Dataset,SourceMap;
    FGIGetCamera GetCamera;FGISetCamera SetCamera;
    FString PlanPath,Name=TEXT("Camera_01"),Status,Output;
    TSharedPtr<FJsonObject> Plan;
    TArray<TSharedPtr<FString>> Names;
    TSharedPtr<SComboBox<TSharedPtr<FString>>> Picker;
    FProcHandle Process;bool Running=false;
    TSharedPtr<class SWindow> ReportWindow;
    TSharedPtr<class SWebBrowser> ReportBrowser;
    bool ReportReady=false,ReportInteractive=false;
    float X0=.25f,Y0=.5f,X1=.75f,Y1=.5f,Absolute=.002f,Relative=.05f,BadFraction=.01f,Peak=4.f;
    void LoadPlan();void SavePlan();void AddRegion(bool Line);void SaveLimits();
    TSharedPtr<FJsonObject> Selected()const;
    TSharedRef<SWidget> Number(const TCHAR* Label,float& Value,float Maximum);
};
