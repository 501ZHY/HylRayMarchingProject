#pragma once
#include "CoreMinimal.h"
#include "Widgets/SCompoundWidget.h"

class SGIValidationViewport;
class SEditableTextBox;
class FJsonObject;
template<typename OptionType> class SComboBox;

/** Offline comparison in its own preview world; never changes the level's BuiltData. */
class SGIOfflineValidation : public SCompoundWidget
{
public:
    SLATE_BEGIN_ARGS(SGIOfflineValidation){} SLATE_END_ARGS()
    void Construct(const FArguments&);
    bool LoadRun(const FString& Directory);
    bool SelectState(int32 Index);
    void SelectMode(int32 Mode);
    int32 GetStateCount()const{return States.Num();}
    bool HasModelPrediction()const{return HasPrediction;}
    FString GetStatus()const{return Status;}
    FString GetBuildIdentityText()const{return ReplayIdentity+TEXT("\n")+BuildIdentity;}
    class AGIRawPlayback* GetPlayback()const;
    TSharedPtr<class SGIVisualDiagnostics> GetDiagnostics()const{return Diagnostics;}
private:
    TSharedPtr<SGIValidationViewport> View;
    TSharedPtr<class SGIVisualDiagnostics> Diagnostics;
    TSharedPtr<SEditableTextBox> PathBox;
    TSharedPtr<SComboBox<TSharedPtr<FJsonObject>>> Picker;
    TArray<TSharedPtr<FJsonObject>> States;
    TSharedPtr<FJsonObject> Manifest;
    FString RunDirectory,Status,Metrics;
    FString ReplayMap,ReplayCaptureId,ReplayIdentity,BuildIdentity;
    int32 Selected=INDEX_NONE,Mode=1;
    float Gain=1.f,ErrorRange=.02f;
    bool Selecting=false;
    bool HasPrediction=true;
    TSharedRef<SWidget> ModeButton(const TCHAR* Label,int32 Index);
    void RefreshBuildIdentity();
};
