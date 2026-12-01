#include "SGIOfflineValidation.h"
#include "SGIVisualDiagnostics.h"
#include "GILighting/GIRawPlayback.h"
#include "GILighting/GIBuildProvenance.h"
#include "Editor.h"
#include "SEditorViewport.h"
#include "EditorViewportClient.h"
#include "PreviewScene.h"
#include "Components/StaticMeshComponent.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SComboBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SSpinBox.h"
#include "Widgets/Text/STextBlock.h"
#include "Widgets/Layout/SWrapBox.h"
#include "Widgets/Layout/SBox.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "Misc/ConfigCacheIni.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformProcess.h"
#include "Serialization/JsonSerializer.h"

namespace
{
FText T(const TCHAR* S){return FText::FromString(S);}
bool Read(const FString& Path,TSharedPtr<FJsonObject>& O)
{FString S;return FFileHelper::LoadFileToString(S,*Path)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(S),O)&&O.IsValid();}
FText StateName(TSharedPtr<FJsonObject> S)
{return S.IsValid()?FText::FromString(S->GetStringField(TEXT("state_id"))+TEXT(" · ")+S->GetStringField(TEXT("split"))):T(TEXT("尚未加载回放"));}
}

class SGIValidationViewport : public SEditorViewport
{
public:
    SLATE_BEGIN_ARGS(SGIValidationViewport){} SLATE_END_ARGS()
    void Construct(const FArguments&)
    {
        Scene=MakeUnique<FPreviewScene>(FPreviewScene::ConstructionValues().SetCreateDefaultLighting(false).SetCreatePhysicsScene(false).SetTransactional(false));
        SEditorViewport::Construct(SEditorViewport::FArguments());
        Actor=Scene->GetWorld()->SpawnActor<AGIRawPlayback>();
    }
    virtual ~SGIValidationViewport()override{if(Client)Client->Viewport=nullptr;}
    AGIRawPlayback* GetActor()const{return Actor.Get();}
    void Frame(bool Inside=false)
    {
        if(!Actor.IsValid())return;
        FBox Bounds(ForceInit);TArray<UStaticMeshComponent*> Components;Actor->GetComponents(Components);
        for(auto* C:Components)if(C->Bounds.BoxExtent.GetMax()<100000)Bounds+=C->Bounds.GetBox();
        if(Bounds.IsValid)
        {
            if(Inside){const FVector Center=Bounds.GetCenter();const FVector Position=Center+FVector(-.3,-.3,0)*Bounds.GetExtent().GetMax();Client->SetViewLocation(Position);Client->SetViewRotation((Center-Position).Rotation());}
            else {Client->SetViewRotation(FRotator(-20,-45,0));Client->FocusViewportOnBox(Bounds,true);}
        }
        RefreshViewport();
    }
    void RefreshViewport(){if(Client)Client->Invalidate();}
    TSharedPtr<FJsonObject> Camera()const
    {
        if(!Client||!Client->Viewport)return nullptr;
        auto O=MakeShared<FJsonObject>();auto Add=[O](const TCHAR* Key,FVector V){TArray<TSharedPtr<FJsonValue>> A;for(double F:{V.X,V.Y,V.Z})A.Add(MakeShared<FJsonValueNumber>(F));O->SetArrayField(Key,A);};
        const FRotator R=Client->GetViewRotation();const FRotationMatrix M(R);Add(TEXT("position"),Client->GetViewLocation());Add(TEXT("forward"),M.GetScaledAxis(EAxis::X));Add(TEXT("right"),M.GetScaledAxis(EAxis::Y));Add(TEXT("up"),M.GetScaledAxis(EAxis::Z));Add(TEXT("rotation"),FVector(R.Pitch,R.Yaw,R.Roll));
        const auto Size=Client->Viewport->GetSizeXY();O->SetNumberField(TEXT("width"),640);O->SetNumberField(TEXT("height"),FMath::Clamp(FMath::RoundToInt(640.f*Size.Y/FMath::Max(Size.X,1)),64,1080));O->SetNumberField(TEXT("fov"),Client->ViewFOV);O->SetNumberField(TEXT("gain"),1);return O;
    }
    void RestoreCamera(TSharedPtr<FJsonObject> O)
    {
        if(!Client||!O)return;auto V=[O](const TCHAR* Key){const auto& A=O->GetArrayField(Key);return FVector(A[0]->AsNumber(),A[1]->AsNumber(),A[2]->AsNumber());};
        const FVector R=V(TEXT("rotation"));Client->SetViewLocation(V(TEXT("position")));Client->SetViewRotation(FRotator(R.X,R.Y,R.Z));Client->ViewFOV=O->GetNumberField(TEXT("fov"));RefreshViewport();
    }
    virtual TSharedRef<FEditorViewportClient> MakeEditorViewportClient()override
    {
        Client=MakeShared<FEditorViewportClient>(nullptr,Scene.Get(),SharedThis(this));
        Client->SetViewMode(VMI_Lit);Client->SetRealtime(true);
        Client->EngineShowFlags.SetGrid(false);Client->EngineShowFlags.SetSelectionOutline(false);
        Client->EngineShowFlags.SetTonemapper(false);Client->EngineShowFlags.SetEyeAdaptation(false);
        Client->EngineShowFlags.SetBloom(false);Client->EngineShowFlags.SetFog(false);
        Client->EngineShowFlags.SetGame(false);Client->EngineShowFlags.SetEditor(true);
        Client->ExposureSettings.bFixed=true;Client->ExposureSettings.FixedEV100=0.f;
        return Client.ToSharedRef();
    }
private:
    TUniquePtr<FPreviewScene> Scene;
    TSharedPtr<FEditorViewportClient> Client;
    TWeakObjectPtr<AGIRawPlayback> Actor;
};

AGIRawPlayback* SGIOfflineValidation::GetPlayback()const{return View?View->GetActor():nullptr;}
void SGIOfflineValidation::Construct(const FArguments&)
{
    GConfig->GetString(TEXT("GI.OfflineValidation"),TEXT("RunDirectory"),RunDirectory,GEditorPerProjectIni);
    if(RunDirectory.IsEmpty())RunDirectory=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GITrainingRuns"));
    auto Controls=SNew(SWrapBox).UseAllottedSize(true).InnerSlotPadding(FVector2D(6,6));
    Controls->AddSlot()[SNew(SButton).Text(T(TEXT("上一个状态"))).IsEnabled_Lambda([this](){return States.Num()>1;}).OnClicked_Lambda([this](){SelectState((Selected-1+States.Num())%States.Num());return FReply::Handled();})];
    Controls->AddSlot()[SAssignNew(Picker,SComboBox<TSharedPtr<FJsonObject>>).OptionsSource(&States)
        .OnGenerateWidget_Lambda([](auto S){return SNew(STextBlock).Text(StateName(S));})
        .OnSelectionChanged_Lambda([this](auto S,ESelectInfo::Type){if(!Selecting&&S.IsValid())SelectState(States.IndexOfByKey(S));})
        [SNew(STextBlock).Text_Lambda([this](){return States.IsValidIndex(Selected)?StateName(States[Selected]):T(TEXT("尚未加载回放"));})]];
    Controls->AddSlot()[SNew(SButton).Text(T(TEXT("下一个状态"))).IsEnabled_Lambda([this](){return States.Num()>1;}).OnClicked_Lambda([this](){SelectState((Selected+1)%States.Num());return FReply::Handled();})];
    Controls->AddSlot()[ModeButton(TEXT("原始归档光照"),0)];Controls->AddSlot()[ModeButton(TEXT("模型预测"),1)];
    Controls->AddSlot()[ModeButton(TEXT("原生 HQ"),2)];Controls->AddSlot()[ModeButton(TEXT("预测误差"),3)];
    Controls->AddSlot()[ModeButton(TEXT("原始/HQ误差"),4)];
    Controls->AddSlot()[SNew(SButton).Text(T(TEXT("框选场景"))).OnClicked_Lambda([this](){View->Frame();return FReply::Handled();})];
    Controls->AddSlot()[SNew(SButton).Text(T(TEXT("进入场景中心"))).OnClicked_Lambda([this](){View->Frame(true);return FReply::Handled();})];
    Controls->AddSlot()[SNew(SButton).Text(T(TEXT("刷新烘焙身份"))).OnClicked_Lambda([this](){RefreshBuildIdentity();return FReply::Handled();})];
    Controls->AddSlot()[SNew(SHorizontalBox)+SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(0,0,6,0)[SNew(STextBlock).Text(T(TEXT("显示增益")))]
        +SHorizontalBox::Slot().AutoWidth()[SNew(SBox).WidthOverride(90)[SNew(SSpinBox<float>).MinValue(0.f).MaxValue(10000.f).MinSliderValue(0.f).MaxSliderValue(100.f).Value_Lambda([this](){return Gain;})
        .OnValueChanged_Lambda([this](float V){Gain=V;SelectMode(Mode);})]]];
    Controls->AddSlot()[SNew(SHorizontalBox)+SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(0,0,6,0)[SNew(STextBlock).Text(T(TEXT("误差上限")))]
        +SHorizontalBox::Slot().AutoWidth()[SNew(SBox).WidthOverride(100)[SNew(SSpinBox<float>).MinValue(.000001f).MaxValue(100.f).MinSliderValue(.00001f).MaxSliderValue(.1f).Value_Lambda([this](){return ErrorRange;})
        .OnValueChanged_Lambda([this](float V){ErrorRange=V;SelectMode(Mode);})]]];
    ChildSlot[SNew(SVerticalBox)
        +SVerticalBox::Slot().AutoHeight().Padding(0,4)[SNew(STextBlock).AutoWrapText(true).Text(T(TEXT("独立归档预览；下拉框选择状态，按钮选择显示内容。仅 Lightmap，未叠加 Stationary 实时直接光；点采样，不等同于编辑器 Lighting Only。右键 + WASD；显示增益不影响数值报告。")))]
        +SVerticalBox::Slot().AutoHeight().Padding(0,4)[SNew(SHorizontalBox)
            +SHorizontalBox::Slot().FillWidth(1)[SAssignNew(PathBox,SEditableTextBox).Text(FText::FromString(RunDirectory)).HintText(T(TEXT("参考回放或训练运行目录，包含 playback.json")))]
            +SHorizontalBox::Slot().AutoWidth().Padding(6,0)[SNew(SButton).Text(T(TEXT("加载验证回放"))).OnClicked_Lambda([this](){LoadRun(PathBox->GetText().ToString());return FReply::Handled();})]
            +SHorizontalBox::Slot().AutoWidth()[SNew(SButton).Text(T(TEXT("打开误差报告"))).IsEnabled_Lambda([this](){return Manifest.IsValid();}).OnClicked_Lambda([this](){FPlatformProcess::LaunchFileInDefaultExternalApplication(*(RunDirectory/TEXT("report.html")));return FReply::Handled();})]]
        +SVerticalBox::Slot().AutoHeight()[Controls]
        +SVerticalBox::Slot().AutoHeight()[SAssignNew(Diagnostics,SGIVisualDiagnostics).Dataset_Lambda([this](){auto* A=GetPlayback();return A?A->DatasetDirectory:FString();}).SourceMap_Lambda([this](){return ReplayMap;})
            .GetCamera_Lambda([this](){return View?View->Camera():TSharedPtr<FJsonObject>();}).SetCamera_Lambda([this](auto C){if(View)View->RestoreCamera(C);})]
        +SVerticalBox::Slot().AutoHeight().Padding(0,4)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(GetBuildIdentityText());})]
        +SVerticalBox::Slot().AutoHeight().Padding(0,4)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(Metrics);})]
        +SVerticalBox::Slot().FillHeight(1)[SAssignNew(View,SGIValidationViewport)]
        +SVerticalBox::Slot().AutoHeight().Padding(0,4)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(Status);})]];
    RefreshBuildIdentity();
    RegisterActiveTimer(5.f,FWidgetActiveTimerDelegate::CreateLambda([this](double,float){RefreshBuildIdentity();return EActiveTimerReturnType::Continue;}));
}
void SGIOfflineValidation::RefreshBuildIdentity()
{
    BuildIdentity=GIBuildProvenance::Describe(GEditor?GEditor->GetEditorWorldContext().World():nullptr,ReplayMap,ReplayCaptureId);
}
TSharedRef<SWidget> SGIOfflineValidation::ModeButton(const TCHAR* Label,int32 Index)
{
    return SNew(SButton).Text(T(Label)).IsEnabled_Lambda([this,Index](){return Selected!=INDEX_NONE&&(HasPrediction||(Index!=1&&Index!=3));})
        .ButtonColorAndOpacity_Lambda([this,Index](){return Mode==Index?FLinearColor(.12f,.35f,.55f):FLinearColor(.18f,.18f,.18f);})
        .OnClicked_Lambda([this,Index](){SelectMode(Index);return FReply::Handled();});
}
void SGIOfflineValidation::SelectMode(int32 Index)
{
    Mode=FMath::Clamp(Index,0,4);if(!HasPrediction&&(Mode==1||Mode==3))Mode=0;if(auto* A=GetPlayback())
    {A->PreviewMode=EGIOfflinePlaybackMode(Mode);A->DisplayGain=Gain;A->ErrorScale=ErrorRange;A->ApplyDisplaySettings();View->RefreshViewport();}
}
bool SGIOfflineValidation::LoadRun(const FString& Directory)
{
    FString Root=Directory.TrimStartAndEnd().TrimQuotes();FPaths::NormalizeDirectoryName(Root);
    TSharedPtr<FJsonObject> Loaded;
    if(!Read(Root/TEXT("playback.json"),Loaded)||Loaded->GetStringField(TEXT("status"))!=TEXT("complete"))
    {Status=TEXT("加载失败：目录中缺少完整 playback.json，请先准备原始/HQ参考，或导出预测回放。");return false;}
    const TArray<TSharedPtr<FJsonValue>>* Entries=nullptr;
    if(!Loaded->TryGetArrayField(TEXT("states"),Entries)||Entries->IsEmpty()){Status=TEXT("回放不包含任何状态。");return false;}
    TArray<TSharedPtr<FJsonObject>> NewStates;
    for(auto V:*Entries)
    {
        auto S=V->AsObject();FString Dir,Hash;
        if(!S.IsValid()||!S->TryGetStringField(TEXT("dataset_directory"),Dir)||!S->TryGetStringField(TEXT("dataset_md5"),Hash)||LexToString(FMD5Hash::HashFile(*(Dir/TEXT("dataset.json"))))!=Hash)
        {Status=TEXT("加载失败：某个状态的 dataset.json 缺失或校验值不匹配。");return false;}
        NewStates.Add(S);
    }
    RunDirectory=Root;Manifest=Loaded;States=MoveTemp(NewStates);Selected=INDEX_NONE;Picker->RefreshOptions();PathBox->SetText(FText::FromString(Root));
    GConfig->SetString(TEXT("GI.OfflineValidation"),TEXT("RunDirectory"),*RunDirectory,GEditorPerProjectIni);GConfig->Flush(false,GEditorPerProjectIni);
    return SelectState(0);
}
bool SGIOfflineValidation::SelectState(int32 Index)
{
    if(!States.IsValidIndex(Index))return false;
    const bool First=Selected==INDEX_NONE;auto S=States[Index];auto* A=GetPlayback();
    HasPrediction=true;S->TryGetBoolField(TEXT("has_prediction"),HasPrediction);if(!HasPrediction&&(Mode==1||Mode==3))Mode=0;
    A->DatasetDirectory=S->GetStringField(TEXT("dataset_directory"));A->PreviewMode=EGIOfflinePlaybackMode(Mode);A->BuildPlayback();Status=A->Status;
    if(!Status.StartsWith(TEXT("Ready")))return false;
    ReplayMap.Empty();ReplayCaptureId.Empty();ReplayIdentity=TEXT("归档烘焙身份：未读取");
    TSharedPtr<FJsonObject> Dataset,Native;
    if(Read(A->DatasetDirectory/TEXT("dataset.json"),Dataset))
    {
        const auto Capture=Dataset->GetObjectField(TEXT("capture_state"));const auto Lighting=Capture->GetObjectField(TEXT("lighting_state"));
        ReplayMap=Lighting->GetStringField(TEXT("sourceMap"));FString Time;Capture->TryGetStringField(TEXT("captured_utc"),Time);
        if(Read(Dataset->GetStringField(TEXT("source"))/TEXT("NativeHQ/manifest.json"),Native))Native->TryGetStringField(TEXT("capture_id"),ReplayCaptureId);
        ReplayIdentity=FString::Printf(TEXT("回放归档：%s | UTC %s | Capture %s\n来源地图：%s"),*Lighting->GetStringField(TEXT("stateId")),Time.IsEmpty()?TEXT("未知"):*Time,ReplayCaptureId.IsEmpty()?TEXT("未知"):*ReplayCaptureId,*ReplayMap);
    }
    RefreshBuildIdentity();
    Selected=Index;Selecting=true;Picker->SetSelectedItem(S);Selecting=false;SelectMode(Mode);if(First)View->Frame(true);
    auto M=S->GetObjectField(TEXT("metrics"));
    auto MAE=[M](const TCHAR* Pair,const TCHAR* Domain){return M->GetObjectField(Pair)->GetObjectField(Domain)->GetNumberField(TEXT("rgb_mae"));};
    if(!HasPrediction)
    {
        Metrics=FString::Printf(TEXT("归档参考，无 AI 预测。原始→HQ：表面 RGB MAE %.7g | 32 方向 %.7g。点采样基线通过不能证明编辑器画面接缝已修复。"),MAE(TEXT("raw_vs_hq"),TEXT("surface")),MAE(TEXT("raw_vs_hq"),TEXT("fixed_directions")));
        return true;
    }
    Metrics=FString::Printf(TEXT("%s · 表面 RGB MAE：模型→原始 %.7g | 原始→HQ 基线 %.7g | 模型→HQ %.7g | 训练均值→原始 %.7g\n32 方向 RGB MAE：模型→原始 %.7g | 原始→HQ 基线 %.7g。热图：黑色=0，红→黄色=更大误差，上限固定。"),
        *S->GetStringField(TEXT("state_id")),MAE(TEXT("model_vs_raw"),TEXT("surface")),MAE(TEXT("raw_vs_hq"),TEXT("surface")),MAE(TEXT("model_vs_hq"),TEXT("surface")),MAE(TEXT("train_mean_vs_raw"),TEXT("surface")),MAE(TEXT("model_vs_raw"),TEXT("fixed_directions")),MAE(TEXT("raw_vs_hq"),TEXT("fixed_directions")));
    const TSharedPtr<FJsonObject>* Identity=nullptr;
    if((S->TryGetObjectField(TEXT("model_identity"),Identity)||Manifest->TryGetObjectField(TEXT("model_identity"),Identity))&&(*Identity)->HasField(TEXT("step")))
    {
        bool Accepted=false;(*Identity)->TryGetBoolField(TEXT("accepted"),Accepted);
        Metrics=FString::Printf(TEXT("回放模型：%s | 第 %d 步 | 联合训练 / %d 方向 | %s\n"),*(*Identity)->GetStringField(TEXT("role")),(*Identity)->GetIntegerField(TEXT("step")),(*Identity)->GetIntegerField(TEXT("directions")),Accepted?TEXT("画质达标"):TEXT("未通过画质验收"))+Metrics;
    }
    const TSharedPtr<FJsonObject>* Checks=nullptr;bool BeatsMean=true;
    if(Manifest->TryGetObjectField(TEXT("quality_checks"),Checks)&&(*Checks)->TryGetBoolField(TEXT("validation_beats_training_mean"),BeatsMean)&&!BeatsMean)
        Metrics=TEXT("质量检查未通过：本次模型在验证集上尚不如训练状态均值。回放用于诊断，不代表达到可用精度。\n")+Metrics;
    return true;
}

#if WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Tests/AutomationEditorCommon.h"
#include "Framework/Application/SlateApplication.h"
#include "Widgets/SWindow.h"
#include "ImageUtils.h"
#include "ShaderCompiler.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Editor.h"

class FGIValidatePlaybackStates : public IAutomationLatentCommand
{
    FAutomationTestBase* Test;
    TSharedRef<SGIOfflineValidation> Panel;
    TSharedRef<SWindow> Window;
    TWeakObjectPtr<UWorld> OriginalWorld;
    TArray<UStaticMeshComponent*> OriginalComponents;
    TArray<UTexture*> OriginalTextures;
    FVector CameraLocation;
    int32 State=0,Mode=0;
    double Next=FPlatformTime::Seconds()+1.0;
public:
    FGIValidatePlaybackStates(FAutomationTestBase* T,TSharedRef<SGIOfflineValidation> P,TSharedRef<SWindow> W)
        :Test(T),Panel(P),Window(W),OriginalWorld(GEditor->GetEditorWorldContext().World())
    {
        Panel->GetPlayback()->GetComponents(OriginalComponents);
        if(Panel->HasModelPrediction())ReadTextures(OriginalComponents,OriginalTextures);
    }
    static void ReadTextures(const TArray<UStaticMeshComponent*>& Components,TArray<UTexture*>& Textures)
    {
        for(auto* C:Components)if(auto* M=Cast<UMaterialInstanceDynamic>(C->GetMaterial(0)))
            for(const TCHAR* Name:{TEXT("ColorCoefficients"),TEXT("DirectionCoefficients"),TEXT("PredColor"),TEXT("PredDirection"),TEXT("HQColor"),TEXT("HQDirection")})
            {UTexture* Texture=nullptr;M->GetTextureParameterValue(FMaterialParameterInfo(Name),Texture);Textures.Add(Texture);}
    }
    virtual bool Update()override
    {
        if(FPlatformTime::Seconds()<Next)return false;
        auto* A=Panel->GetPlayback();
        Test->TestTrue(TEXT("Preview stays outside source world"),A->GetWorld()!=OriginalWorld.Get());
        Test->TestEqual(TEXT("Editor world unchanged"),GEditor->GetEditorWorldContext().World(),OriginalWorld.Get());
        Test->TestEqual(TEXT("Requested display mode applied"),int32(A->PreviewMode),Mode);
        TArray<FColor> Pixels;FIntVector Size;
        if(Test->TestTrue(TEXT("Validation viewport captured"),FSlateApplication::Get().TakeScreenshot(Panel,Pixels,Size)))
        {
            const FString Dir=FPaths::ProjectSavedDir()/TEXT("Automation/GIOfflinePlayback");IFileManager::Get().MakeDirectory(*Dir,true);
            TArray64<uint8> Png;FImageUtils::PNGCompressImageArray(Size.X,Size.Y,Pixels,Png);
            Test->TestTrue(TEXT("Validation screenshot written"),FFileHelper::SaveArrayToFile(Png,*(Dir/FString::Printf(TEXT("state_%d_mode_%d.png"),State,Mode))));
        }
        ++Mode;if(!Panel->HasModelPrediction()&&(Mode==1||Mode==3))++Mode;
        if(Mode>=5)
        {
            Mode=0;
            if(++State>=Panel->GetStateCount()){Window->RequestDestroyWindow();return true;}
            if(!Test->TestTrue(TEXT("Next archived validation state loads"),Panel->SelectState(State)))
            {Test->AddError(Panel->GetStatus());Window->RequestDestroyWindow();return true;}
            Test->TestTrue(TEXT("State switching reuses geometry"),Panel->GetStatus().Contains(TEXT("geometry reused")));
            TArray<UStaticMeshComponent*> Components;A->GetComponents(Components);
            Test->TestTrue(TEXT("Mesh component identities remain stable"),Components==OriginalComponents);
            if(!OriginalTextures.IsEmpty()&&Panel->HasModelPrediction())
            {TArray<UTexture*> Textures;ReadTextures(Components,Textures);Test->TestTrue(TEXT("Full prediction state changes reuse texture objects"),Textures==OriginalTextures);}
        }
        Panel->SelectMode(Mode);Next=FPlatformTime::Seconds()+.5;return false;
    }
};
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIOfflinePlaybackTest,"Hyl.GILighting.OfflinePredictionPlayback",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIOfflinePlaybackTest::RunTest(const FString&)
{
    FString Run;if(!FParse::Value(FCommandLine::Get(),TEXT("GIPredictionRun="),Run)){AddError(TEXT("Pass -GIPredictionRun=<training run with playback.json>"));return false;}
    FAutomationEditorCommonUtils::CreateNewMap();
    auto Panel=SNew(SGIOfflineValidation);auto Window=SNew(SWindow).Title(T(TEXT("GI 离线预测验证"))).ClientSize(FVector2D(1400,950))[Panel];
    FSlateApplication::Get().AddWindow(Window);
    if(!TestTrue(TEXT("Completed prediction run loads"),Panel->LoadRun(Run))){AddError(Panel->GetStatus());Window->RequestDestroyWindow();return false;}
    int32 ExpectedStates=4;FParse::Value(FCommandLine::Get(),TEXT("GIPredictionExpectedStates="),ExpectedStates);
    TestEqual(TEXT("Expected archived states"),Panel->GetStateCount(),ExpectedStates);
    TestTrue(TEXT("Playback distinguishes archived state from display mode"),Panel->GetBuildIdentityText().Contains(TEXT("回放归档："))&&Panel->GetBuildIdentityText().Contains(TEXT("Capture")));
    GShaderCompilingManager->FinishAllCompilation();Panel->SelectMode(0);
    ADD_LATENT_AUTOMATION_COMMAND(FGIValidatePlaybackStates(this,Panel,Window));return true;
}

class FGIWaitVisualReport : public IAutomationLatentCommand
{
    FAutomationTestBase* Test;TSharedRef<SGIOfflineValidation> Panel;TSharedRef<SWindow> Window;double Deadline=FPlatformTime::Seconds()+240,PaintReadyAt=0;bool Opened=false,Exercised=false;
public:
    FGIWaitVisualReport(FAutomationTestBase* T,TSharedRef<SGIOfflineValidation> P,TSharedRef<SWindow> W):Test(T),Panel(P),Window(W){}
    bool Update()override
    {
        auto D=Panel->GetDiagnostics();
        if(Opened)
        {
            if(!D->IsReportReady()&&FPlatformTime::Seconds()<Deadline)return false;
            if(D->IsReportReady()&&!Exercised){D->ExerciseReport();Exercised=true;Deadline=FPlatformTime::Seconds()+15;return false;}
            if(Exercised&&!D->IsReportInteractive()&&FPlatformTime::Seconds()<Deadline)return false;
            if(D->IsReportInteractive()){if(PaintReadyAt==0)PaintReadyAt=FPlatformTime::Seconds()+2;if(FPlatformTime::Seconds()<PaintReadyAt)return false;}
            Test->TestTrue(TEXT("Embedded report JavaScript and images loaded"),D->IsReportReady());
            Test->TestTrue(TEXT("Pair selection, split, worst-region, blink and profile interactions work"),D->IsReportInteractive());
            if(auto W=D->GetReportWindow())
            {
                TArray<FColor> Pixels;FIntVector Size;
                if(FSlateApplication::Get().TakeScreenshot(W.ToSharedRef(),Pixels,Size)){TArray64<uint8> Png;FImageUtils::PNGCompressImageArray(Size.X,Size.Y,Pixels,Png);FFileHelper::SaveArrayToFile(Png,*(D->GetOutput()/TEXT("workbench_report.png")));}
                W->RequestDestroyWindow();
            }
            Window->RequestDestroyWindow();return true;
        }
        D->Refresh();if(D->IsRunning()&&FPlatformTime::Seconds()<Deadline)return false;
        Test->TestFalse(TEXT("Fixed-camera worker completed"),D->IsRunning());Test->TestTrue(TEXT("Fixed-camera report complete"),D->GetStatus().StartsWith(TEXT("complete")));
        Test->TestTrue(TEXT("Visual HTML written"),IFileManager::Get().FileExists(*(D->GetOutput()/TEXT("report.html"))));
        if(!D->GetStatus().StartsWith(TEXT("complete")))Test->AddError(D->GetStatus());
        D->OpenReport();Opened=true;Deadline=FPlatformTime::Seconds()+30;return false;
    }
};
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIVisualReportTest,"Hyl.GILighting.FixedCameraReport",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIVisualReportTest::RunTest(const FString&)
{
    FString Run;if(!FParse::Value(FCommandLine::Get(),TEXT("GIPredictionRun="),Run)){AddError(TEXT("Pass GIPredictionRun"));return false;}
    FAutomationEditorCommonUtils::CreateNewMap();auto Panel=SNew(SGIOfflineValidation);auto Window=SNew(SWindow).Title(T(TEXT("GI Fixed Camera Test"))).ClientSize(FVector2D(1400,950))[Panel];FSlateApplication::Get().AddWindow(Window);
    if(!Panel->LoadRun(Run)){AddError(Panel->GetStatus());Window->RequestDestroyWindow();return false;}
    GShaderCompilingManager->FinishAllCompilation();FSlateApplication::Get().Tick();
    auto D=Panel->GetDiagnostics();D->SetTestPlan(FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GIQuality/Restaurant_InitialCamera.json")));D->SaveCamera();D->AddTestRegions();
    if(!TestTrue(TEXT("Fixed camera diagnostics starts"),D->Start())){AddError(D->GetStatus());Window->RequestDestroyWindow();return false;}
    ADD_LATENT_AUTOMATION_COMMAND(FGIWaitVisualReport(this,Panel,Window));return true;
}
#endif
