#include "GIPythonExecutable.h"
#include "SGIVisualDiagnostics.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SComboBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SSpinBox.h"
#include "Widgets/Text/STextBlock.h"
#include "Widgets/Layout/SWrapBox.h"
#include "Widgets/Layout/SExpandableArea.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/SWindow.h"
#include "Framework/Application/SlateApplication.h"
#include "SWebBrowser.h"
#include "WebBrowserModule.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/ConfigCacheIni.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
namespace
{
FText T(const TCHAR* S){return FText::FromString(S);}
bool Read(const FString& Path,TSharedPtr<FJsonObject>& O){FString S;return FFileHelper::LoadFileToString(S,*Path)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(S),O)&&O.IsValid();}
bool Write(const FString& Path,const TSharedRef<FJsonObject>& O){IFileManager::Get().MakeDirectory(*FPaths::GetPath(Path),true);FString S;return FJsonSerializer::Serialize(O,TJsonWriterFactory<>::Create(&S))&&FFileHelper::SaveStringToFile(S,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);}
TArray<TSharedPtr<FJsonValue>> Numbers(std::initializer_list<double> Values){TArray<TSharedPtr<FJsonValue>> A;for(double V:Values)A.Add(MakeShared<FJsonValueNumber>(V));return A;}
}
void SGIVisualDiagnostics::Construct(const FArguments& A)
{
    Dataset=A._Dataset;SourceMap=A._SourceMap;GetCamera=A._GetCamera;SetCamera=A._SetCamera;
    GConfig->GetString(TEXT("GI.Quality"),TEXT("Plan"),PlanPath,GEditorPerProjectIni);
    if(PlanPath.IsEmpty())PlanPath=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GIQuality/Acceptance.json"));
    GConfig->GetString(TEXT("GI.Quality"),TEXT("Output"),Output,GEditorPerProjectIni);
    auto Buttons=SNew(SWrapBox).UseAllottedSize(true).InnerSlotPadding(FVector2D(5,4));
    Buttons->AddSlot()[SNew(SBox).WidthOverride(130)[SNew(SEditableTextBox).Text_Lambda([this](){return FText::FromString(Name);}).OnTextCommitted_Lambda([this](const FText& V,ETextCommit::Type){Name=V.ToString();})]];
    Buttons->AddSlot()[SNew(SButton).Text(T(TEXT("保存当前相机"))).OnClicked_Lambda([this](){SaveCamera();return FReply::Handled();})];
    Buttons->AddSlot()[SNew(SButton).Text_Lambda([this](){FString Role;auto V=Selected();if(V)V->TryGetStringField(TEXT("role"),Role);return T(Role==TEXT("validation")?TEXT("相机用途：留出验证（点击切换）"):TEXT("相机用途：训练监督（点击切换）"));})
        .IsEnabled_Lambda([this](){return !Running&&Selected().IsValid();})
        .OnClicked_Lambda([this](){auto V=Selected();if(V){FString Role;V->TryGetStringField(TEXT("role"),Role);V->SetStringField(TEXT("role"),Role==TEXT("validation")?TEXT("train"):TEXT("validation"));SavePlan();}return FReply::Handled();})];
    Buttons->AddSlot()[SAssignNew(Picker,SComboBox<TSharedPtr<FString>>).OptionsSource(&Names).OnGenerateWidget_Lambda([](auto S){return SNew(STextBlock).Text(FText::FromString(*S));}).OnSelectionChanged_Lambda([this](auto S,ESelectInfo::Type){if(S.IsValid()){Name=*S;if(auto V=Selected())SetCamera.ExecuteIfBound(V);}})[SNew(STextBlock).Text_Lambda([this](){return FText::FromString(Name+TEXT(" · 已存相机"));})]];
    Buttons->AddSlot()[SNew(SButton).Text(T(TEXT("生成固定相机对照"))).IsEnabled_Lambda([this](){return !Running&&!Dataset.Get(FString()).IsEmpty();}).OnClicked_Lambda([this](){Start();return FReply::Handled();})];
    Buttons->AddSlot()[SNew(SButton).Text(T(TEXT("打开画质诊断窗口"))).OnClicked_Lambda([this](){OpenReport();return FReply::Handled();})];
    Buttons->AddSlot()[SNew(SButton).Text(T(TEXT("新建相机方案"))).OnClicked_Lambda([this](){PlanPath=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GIQuality")/(FGuid::NewGuid().ToString()+TEXT(".json")));LoadPlan();SavePlan();return FReply::Handled();})];
    auto Fields=SNew(SWrapBox).UseAllottedSize(true).InnerSlotPadding(FVector2D(6,4));
    Fields->AddSlot()[Number(TEXT("X0"),X0,1)];Fields->AddSlot()[Number(TEXT("Y0"),Y0,1)];Fields->AddSlot()[Number(TEXT("X1"),X1,1)];Fields->AddSlot()[Number(TEXT("Y1"),Y1,1)];
    Fields->AddSlot()[SNew(SButton).Text(T(TEXT("添加矩形区域"))).OnClicked_Lambda([this](){AddRegion(false);return FReply::Handled();})];
    Fields->AddSlot()[SNew(SButton).Text(T(TEXT("添加剖面线"))).OnClicked_Lambda([this](){AddRegion(true);return FReply::Handled();})];
    Fields->AddSlot()[SNew(SButton).Text(T(TEXT("清除当前区域/剖面"))).OnClicked_Lambda([this](){if(auto V=Selected()){V->SetArrayField(TEXT("regions"),{});V->SetArrayField(TEXT("profiles"),{});SavePlan();}return FReply::Handled();})];
    Fields->AddSlot()[Number(TEXT("绝对容差"),Absolute,10)];Fields->AddSlot()[Number(TEXT("相对容差"),Relative,1)];Fields->AddSlot()[Number(TEXT("允许超差比例"),BadFraction,1)];Fields->AddSlot()[Number(TEXT("最大容差倍数"),Peak,100)];
    Fields->AddSlot()[SNew(SButton).Text(T(TEXT("保存画质门槛"))).OnClicked_Lambda([this](){SaveLimits();return FReply::Handled();})];
    ChildSlot[SNew(SVerticalBox)+SVerticalBox::Slot().AutoHeight()[Buttons]
        +SVerticalBox::Slot().AutoHeight()[SNew(SExpandableArea).InitiallyCollapsed(true).HeaderContent()[SNew(STextBlock).Text(T(TEXT("局部区域 / 接缝剖面 / 画质门槛（坐标 0..1，左上为原点）")))].BodyContent()[SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight()[Fields]
            +SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text(T(TEXT("矩形要求 X0<X1、Y0<Y1；剖面使用两端点。全图与所有32×32网格自动检查。容差=绝对值+相对值×max(|参考亮度|,0.01)，门槛需自行校准。保存相机不会修改原关卡。")))]]]
        +SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(Status+TEXT("\n画质方案：")+PlanPath);})]];
    LoadPlan();RegisterActiveTimer(1,FWidgetActiveTimerDelegate::CreateLambda([this](double,float){Refresh();return EActiveTimerReturnType::Continue;}));
}
SGIVisualDiagnostics::~SGIVisualDiagnostics(){if(Process.IsValid())FPlatformProcess::CloseProc(Process);}
TSharedRef<SWidget> SGIVisualDiagnostics::Number(const TCHAR* Label,float& Value,float Maximum)
{
    float* P=&Value;return SNew(SVerticalBox)+SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).Text(T(Label))]+SVerticalBox::Slot().AutoHeight()[SNew(SBox).WidthOverride(90)[SNew(SSpinBox<float>).MinValue(0).MaxValue(Maximum).Value_Lambda([P](){return *P;}).OnValueChanged_Lambda([P](float V){*P=V;})]];
}
void SGIVisualDiagnostics::LoadPlan()
{
    Plan.Reset();Names.Empty();
    if(!Read(PlanPath,Plan)){Plan=MakeShared<FJsonObject>();Plan->SetNumberField(TEXT("schema_version"),1);Plan->SetArrayField(TEXT("views"),{});}
    const TArray<TSharedPtr<FJsonValue>>* V=nullptr;if(Plan->TryGetArrayField(TEXT("views"),V))for(auto Row:*V)Names.Add(MakeShared<FString>(Row->AsObject()->GetStringField(TEXT("name"))));
    if(Picker)Picker->RefreshOptions();
    const TSharedPtr<FJsonObject>* L=nullptr;if(Plan->TryGetObjectField(TEXT("limits"),L)){Absolute=(*L)->GetNumberField(TEXT("absolute"));Relative=(*L)->GetNumberField(TEXT("relative"));BadFraction=(*L)->GetNumberField(TEXT("bad_fraction"));Peak=(*L)->GetNumberField(TEXT("peak_ratio"));}
    int32 ValidationViews=0;if(V)for(auto Row:*V){FString Role;Row->AsObject()->TryGetStringField(TEXT("role"),Role);if(Role==TEXT("validation"))++ValidationViews;}
    Status=FString::Printf(TEXT("已保存 %d 个固定相机，其中 %d 个留出验证视角（不进入训练采样，参与选模和验收）。画质判定仅覆盖这些视角；没有留出相机时不宣称跨视角验证。"),Names.Num(),ValidationViews);
}
TSharedPtr<FJsonObject> SGIVisualDiagnostics::Selected()const
{if(Plan)for(auto V:Plan->GetArrayField(TEXT("views")))if(V->AsObject()->GetStringField(TEXT("name"))==Name)return V->AsObject();return nullptr;}
void SGIVisualDiagnostics::SavePlan()
{
    if(!Write(PlanPath,Plan.ToSharedRef())){Status=TEXT("无法保存画质方案。");return;}
    GConfig->SetString(TEXT("GI.Quality"),TEXT("Plan"),*PlanPath,GEditorPerProjectIni);GConfig->Flush(false,GEditorPerProjectIni);LoadPlan();
}
void SGIVisualDiagnostics::SaveLimits()
{
    auto L=MakeShared<FJsonObject>();L->SetNumberField(TEXT("absolute"),Absolute);L->SetNumberField(TEXT("relative"),Relative);L->SetNumberField(TEXT("bad_fraction"),BadFraction);L->SetNumberField(TEXT("peak_ratio"),Peak);L->SetNumberField(TEXT("luminance_floor"),.01);L->SetNumberField(TEXT("gradient_bad_fraction"),.02);L->SetNumberField(TEXT("consecutive"),2);Plan->SetObjectField(TEXT("limits"),L);SavePlan();
}
void SGIVisualDiagnostics::SaveCamera()
{
    if(Dataset.Get(FString()).IsEmpty()||!GetCamera.IsBound()){Status=TEXT("先加载原始/HQ或预测回放。");return;}
    auto Camera=GetCamera.Execute();if(!Camera.IsValid())return;
    Camera->SetNumberField(TEXT("width"),640);Camera->SetNumberField(TEXT("height"),360);
    FString Map;Plan->TryGetStringField(TEXT("source_map"),Map);if(!Map.IsEmpty()&&Map!=SourceMap.Get()){Status=TEXT("地图不同，请新建相机方案。");return;}
    Camera->SetStringField(TEXT("name"),Name);auto Old=Selected();
    FString Role=TEXT("train");if(Old)Old->TryGetStringField(TEXT("role"),Role);Camera->SetStringField(TEXT("role"),Role);
    Camera->SetArrayField(TEXT("regions"),Old?Old->GetArrayField(TEXT("regions")):TArray<TSharedPtr<FJsonValue>>());Camera->SetArrayField(TEXT("profiles"),Old?Old->GetArrayField(TEXT("profiles")):TArray<TSharedPtr<FJsonValue>>());
    auto Views=Plan->GetArrayField(TEXT("views"));Views.RemoveAll([this](auto V){return V->AsObject()->GetStringField(TEXT("name"))==Name;});Views.Add(MakeShared<FJsonValueObject>(Camera));Plan->SetArrayField(TEXT("views"),Views);
    Plan->SetStringField(TEXT("geometry_dataset"),Dataset.Get());Plan->SetStringField(TEXT("source_map"),SourceMap.Get());SaveLimits();
}
void SGIVisualDiagnostics::AddRegion(bool Line)
{
    auto V=Selected();if(!V){Status=TEXT("先保存或选择一个相机。");return;}
    if((!Line&&(X0>=X1||Y0>=Y1))||(Line&&FMath::IsNearlyEqual(X0,X1)&&FMath::IsNearlyEqual(Y0,Y1))){Status=TEXT("区域无面积，或剖面端点重合。");return;}
    const TCHAR* Key=Line?TEXT("profiles"):TEXT("regions");auto A=V->GetArrayField(Key);auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("name"),FString::Printf(TEXT("%s_%d"),Line?TEXT("Profile"):TEXT("ROI"),A.Num()+1));R->SetArrayField(Line?TEXT("line"):TEXT("rect"),Numbers({X0,Y0,X1,Y1}));A.Add(MakeShared<FJsonValueObject>(R));V->SetArrayField(Key,A);SavePlan();
}
bool SGIVisualDiagnostics::Start()
{
    if(Running||Names.IsEmpty()){Status=TEXT("先保存固定相机，或等待当前诊断完成。");return false;}
    Output=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GIVisualReports")/(FDateTime::Now().ToString(TEXT("%Y%m%d_%H%M%S"))+TEXT("_")+FGuid::NewGuid().ToString().Left(8)));
    auto Q=MakeShared<FJsonObject>();Q->SetStringField(TEXT("dataset"),Dataset.Get());Q->SetStringField(TEXT("plan"),Output/TEXT("plan.json"));Q->SetStringField(TEXT("output"),Output);
    if(!Write(Output/TEXT("plan.json"),Plan.ToSharedRef())||!Write(Output/TEXT("request.json"),Q)){Status=TEXT("无法保存诊断请求。");return false;}
    const FString Project=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),Python=GIPythonExecutable(Project);
    const FString Args=FString::Printf(TEXT("-u \"%s\" --request \"%s\""),*(Project/TEXT("GITraining/visual_worker.py")),*(Output/TEXT("request.json")));
    if(Process.IsValid())FPlatformProcess::CloseProc(Process);Process=FPlatformProcess::CreateProc(*Python,*Args,true,true,true,nullptr,0,*Project,nullptr);Running=Process.IsValid();
    Status=Running?TEXT("正在生成固定相机画面与区域报告…"):TEXT("无法启动画质诊断 Python。");GConfig->SetString(TEXT("GI.Quality"),TEXT("Output"),*Output,GEditorPerProjectIni);GConfig->Flush(false,GEditorPerProjectIni);return Running;
}
void SGIVisualDiagnostics::Refresh()
{
    TSharedPtr<FJsonObject> S;if(!Output.IsEmpty()&&Read(Output/TEXT("status.json"),S)){Running=S->GetStringField(TEXT("status"))==TEXT("running");Status=S->GetStringField(TEXT("status"))+TEXT(" · ")+S->GetStringField(TEXT("message"));}
    if(Running&&Process.IsValid()&&!FPlatformProcess::IsProcRunning(Process)){Running=false;Status=TEXT("诊断进程提前退出，请检查结果目录中的 worker.log。");}
}
void SGIVisualDiagnostics::OpenReport()
{
    FString Page;if(!FFileHelper::LoadFileToString(Page,*(Output/TEXT("report.html")))){Status=TEXT("请先生成画质诊断报告。");return;}
    // SWebBrowserView only uses an already loaded module; this tool does not use the UMG browser plugin.
    if(!IWebBrowserModule::Get().IsWebModuleAvailable()){Status=TEXT("编辑器网页模块不可用，请检查 WebBrowser 日志。");return;}
    ReportReady=false;ReportInteractive=false;TWeakPtr<SGIVisualDiagnostics> Weak=SharedThis(this);
    FString Url=Output/TEXT("report.html");FPaths::NormalizeFilename(Url);Url=TEXT("file:///")+Url;
    auto Window=SNew(SWindow).Title(T(TEXT("GI 固定相机画质诊断"))).ClientSize(FVector2D(1400,950))
        [SAssignNew(ReportBrowser,SWebBrowser).InitialURL(Url).ShowControls(false).ShowAddressBar(false)
            .OnTitleChanged_Lambda([Weak](const FText& Title){if(auto P=Weak.Pin()){P->ReportReady|=Title.ToString()==TEXT("GI visual report ready");P->ReportInteractive=Title.ToString()==TEXT("GI visual interactions passed");}})];
    ReportWindow=Window;FSlateApplication::Get().AddWindow(Window);
}
#if WITH_DEV_AUTOMATION_TESTS
void SGIVisualDiagnostics::AddTestRegions()
{
    if(auto V=Selected()){V->SetArrayField(TEXT("regions"),{});V->SetArrayField(TEXT("profiles"),{});}
    X0=.2f;Y0=.2f;X1=.8f;Y1=.8f;AddRegion(false);Y0=Y1=.5f;AddRegion(true);
}
void SGIVisualDiagnostics::ExerciseReport()
{
    if(ReportBrowser)ReportBrowser->ExecuteJavascript(TEXT("(()=>{const q=id=>document.getElementById(id);q('pair').value='model_raw';q('pair').dispatchEvent(new Event('change'));q('split').value=65;q('split').dispatchEvent(new Event('input'));document.querySelector('#worst tr.pick').click();q('blink').click();q('blink').click();if(document.querySelectorAll('#profiles svg path').length>=3 && q('metrics').textContent.includes('MAE'))document.title='GI visual interactions passed';})()"));
}
#endif
