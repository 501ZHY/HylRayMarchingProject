#include "GIPythonExecutable.h"
#include "SGITrainingPipeline.h"
#include "GILighting/GINativeLightFeatures.h"
#include "Widgets/Input/SCheckBox.h"
#include "Editor.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SComboBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SSpinBox.h"
#include "Widgets/Text/STextBlock.h"
#include "Widgets/Layout/SScrollBox.h"
#include "Widgets/Layout/SWrapBox.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SExpandableArea.h"
#include "Widgets/Notifications/SProgressBar.h"
#include "Styling/AppStyle.h"
#include "Misc/ConfigCacheIni.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
#include "DesktopPlatformModule.h"
#include "IDesktopPlatform.h"

namespace
{
FText T(const TCHAR* Value){return FText::FromString(Value);}
bool Read(const FString& Path,TSharedPtr<FJsonObject>& Out)
{FString Text;return FFileHelper::LoadFileToString(Text,*Path)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Out)&&Out.IsValid();}
bool Write(const FString& Path,const TSharedRef<FJsonObject>& Object)
{FString Text;return FJsonSerializer::Serialize(Object,TJsonWriterFactory<>::Create(&Text))&&FFileHelper::SaveStringToFile(Text,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);}
const TCHAR* Section=TEXT("GI.SharedLightingPipeline");
FText StateLabel(const TSharedPtr<FJsonObject>& State)
{if(!State)return T(TEXT("选择参考状态"));return FText::FromString(State->GetStringField(TEXT("state_id"))+(State->GetStringField(TEXT("split"))==TEXT("validation")?TEXT(" · 验证"):TEXT(" · 训练")));}
TSharedRef<FJsonObject> SharedSettings(int32 SmokeSteps,int32 BatchSize,int32 Maximum,int32 Every)
{
    const auto S=MakeShared<FJsonObject>();
    S->SetStringField(TEXT("architecture"),TEXT("shared_light"));S->SetStringField(TEXT("protocol"),TEXT("heldout"));
    S->SetBoolField(TEXT("quality_driven"),true);S->SetNumberField(TEXT("quality_max_steps"),Maximum);S->SetNumberField(TEXT("quality_every"),Every);
    S->SetNumberField(TEXT("smoke_steps"),SmokeSteps);S->SetNumberField(TEXT("batch_size"),BatchSize);
    S->SetBoolField(TEXT("independent_state_slices"),false);S->SetBoolField(TEXT("progressive_supervision"),false);S->SetBoolField(TEXT("detail_optimization"),false);
    return S;
}
}

void SGITrainingPipeline::Construct(const FArguments& Args)
{
    ManagerBatch=Args._ManagerBatch;CaptureBusy=Args._CaptureBusy;OpenPlayback=Args._OnOpenPlayback;
    const bool Saved=GConfig->GetString(Section,TEXT("Batch"),Batch,GEditorPerProjectIni);
    GConfig->GetString(Section,TEXT("Workspace"),Workspace,GEditorPerProjectIni);GConfig->GetString(Section,TEXT("Prepared"),Prepared,GEditorPerProjectIni);
    GConfig->GetString(Section,TEXT("Job"),JobDirectory,GEditorPerProjectIni);
    if(!Saved)
    {
        // Reuse neutral source data, never revive a legacy architecture or experiment.
        GConfig->GetString(TEXT("GI.TrainingPipeline"),TEXT("Batch"),Batch,GEditorPerProjectIni);
        GConfig->GetString(TEXT("GI.TrainingPipeline"),TEXT("Prepared"),Prepared,GEditorPerProjectIni);
        if(!Batch.IsEmpty())NewWorkspace();
    }
    for(auto Pair:{TPair<const TCHAR*,int32*>(TEXT("SmokeSteps"),&SmokeSteps),{TEXT("BatchSize"),&BatchSize},{TEXT("QualityMaximum"),&QualityMaximum},{TEXT("QualityEvery"),&QualityEvery}})
        GConfig->GetInt(Section,Pair.Key,*Pair.Value,GEditorPerProjectIni);
    GConfig->GetBool(Section,TEXT("PhysicalLightInputs"),bPhysicalLightInputs,GEditorPerProjectIni);
    SmokeSteps=FMath::Clamp(SmokeSteps,750,100000);BatchSize=FMath::Clamp(BatchSize,256,65536);
    QualityMaximum=FMath::Clamp(QualityMaximum,20000,1000000);QualityEvery=FMath::Clamp(QualityEvery,500,10000);
    auto Note=[](const TCHAR* Text)->TSharedRef<SWidget>{return SNew(STextBlock).Text(T(Text)).AutoWrapText(true);};
    auto Actions=[](std::initializer_list<TSharedRef<SWidget>> Items)->TSharedRef<SWidget>
    {auto Row=SNew(SWrapBox).UseAllottedSize(true).InnerSlotPadding(FVector2D(8,6));for(const auto& Item:Items)Row->AddSlot()[Item];return Row;};
    auto Card=[&](const TCHAR* Title,TSharedRef<SWidget> Content)->TSharedRef<SWidget>
    {return SNew(SBorder).Padding(12).BorderImage(FAppStyle::GetBrush("ToolPanel.GroupBorder"))[SNew(SVerticalBox)
        +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,8)[SNew(STextBlock).Text(T(Title)).Font(FAppStyle::GetFontStyle("BoldFont"))]
        +SVerticalBox::Slot().AutoHeight()[Content]];};
    auto PathRow=[this](const TCHAR* Label,FString& Value)->TSharedRef<SWidget>
    {FString* Target=&Value;return SNew(SVerticalBox)+SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).Text(T(Label))]
        +SVerticalBox::Slot().AutoHeight().Padding(0,3,0,8)[SNew(SEditableTextBox).IsEnabled_Lambda([this](){return !Running;}).Text_Lambda([Target](){return FText::FromString(*Target);})
            .OnTextCommitted_Lambda([this,Target](const FText& Text,ETextCommit::Type){const FString NewValue=Text.ToString().TrimStartAndEnd().TrimQuotes();if(*Target==NewValue)return;*Target=NewValue;if(Target==&Batch){InspectBatch();NewWorkspace();}else if(Target==&Workspace){JobDirectory.Empty();Metadata.Reset();LogTail.Empty();}SavePreferences();Refresh();})];};
    auto OpenButton=[this](const TCHAR* Label,const TCHAR* Key)->TSharedRef<SWidget>
    {const FString Name(Key);return SNew(SButton).Text(T(Label)).IsEnabled_Lambda([this,Name](){return !Running&&!Artifact(*Name).IsEmpty();})
        .OnClicked_Lambda([this,Name](){OpenArtifact(*Name);return FReply::Handled();});};
    auto BatchActions=Actions({
        SNew(SButton).Text(T(TEXT("使用当前关卡的采集批次"))).IsEnabled_Lambda([this](){return !Running&&!ManagerBatch.Get(FString()).IsEmpty();})
            .OnClicked_Lambda([this](){const FString NewBatch=ManagerBatch.Get();if(Batch!=NewBatch){Batch=NewBatch;InspectBatch();NewWorkspace();}return FReply::Handled();}),
        SNew(SButton).Text(T(TEXT("选择已有批次"))).IsEnabled_Lambda([this](){return !Running;})
            .OnClicked_Lambda([this](){FString Chosen;if(auto* Platform=FDesktopPlatformModule::Get())if(Platform->OpenDirectoryDialog(nullptr,TEXT("选择包含 batch.json 的目录"),Batch,Chosen)){if(Batch!=Chosen){Batch=Chosen;InspectBatch();NewWorkspace();}}return FReply::Handled();})});
    auto Parameters=Actions({Number(TEXT("每步样本数"),BatchSize,256,65536),Number(TEXT("小规模验证步数"),SmokeSteps,750,100000),Number(TEXT("安全步数上限"),QualityMaximum,20000,1000000),Number(TEXT("画质检查间隔"),QualityEvery,500,10000)});
    ChildSlot[SNew(SScrollBox)+SScrollBox::Slot()[SNew(SVerticalBox)
        +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,10)[SNew(SBorder).Padding(14).BorderBackgroundColor(FLinearColor(.07f,.19f,.26f))
            [SNew(SVerticalBox)+SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).Text(T(TEXT("共享多灯 · 实际灯光条件 / 留出验证"))).Font(FAppStyle::GetFontStyle("HeadingExtraSmall"))]
            +SVerticalBox::Slot().AutoHeight().Padding(0,5)[Note(TEXT("当前方案：64 宽解码器 / UV8。面向固定几何与材质，学习灯光变化后的静态表面 GI；完整训练按画质达标停止。"))]]]
        +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,8)[Card(TEXT("1  选择采集批次"),SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight()[BatchActions]
            +SVerticalBox::Slot().AutoHeight().Padding(0,5)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(BatchSummary);})])]
        +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,8)[Card(TEXT("2  核对原始光照与 HQ"),SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight()[SAssignNew(ReferencePicker,SComboBox<TSharedPtr<FJsonObject>>).OptionsSource(&ReferenceStates).IsEnabled_Lambda([this](){return !Running;})
                .OnGenerateWidget_Lambda([](auto State){return SNew(STextBlock).Text(StateLabel(State));})
                .OnSelectionChanged_Lambda([this](auto State,ESelectInfo::Type){if(State.IsValid())StateIndex=ReferenceStates.IndexOfByKey(State);})
                [SNew(STextBlock).Text_Lambda([this](){return StateLabel(ReferenceStates.IsValidIndex(StateIndex)?ReferenceStates[StateIndex]:nullptr);})]]
            +SVerticalBox::Slot().AutoHeight().Padding(0,5)[Actions({StageButton(TEXT("检查批次并准备原始/HQ回放"),TEXT("reference_check")),OpenButton(TEXT("打开原始/HQ回放"),TEXT("reference")),StageButton(TEXT("确认已检查回放"),TEXT("review"))})]
            +SVerticalBox::Slot().AutoHeight()[Note(TEXT("在回放页检查同状态的原始/HQ，并保存固定相机、细节区域与画质门槛。"))])]
        +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,8)[Card(TEXT("3  准备数据与小规模验证"),SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight()[Actions({StageButton(TEXT("转换数据并检查共享输入"),TEXT("prepare")),StageButton(TEXT("运行小规模验证"),TEXT("smoke")),OpenButton(TEXT("查看小规模回放"),TEXT("smoke"))})]
            +SVerticalBox::Slot().AutoHeight().Padding(0,5)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(ReadinessSummary);})])]
        +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,8)[Card(TEXT("4  训练与验证结果"),SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight()[Note(TEXT("小规模验证通过后，一次完成正式训练、误差报告和预测导出。只有训练集达标或达到安全上限时，会明确标记结果。"))]
            +SVerticalBox::Slot().AutoHeight().Padding(0,5)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(QualitySummary);})]
            +SVerticalBox::Slot().AutoHeight()[Actions({StageButton(TEXT("开始训练 → 报告 → 导出"),TEXT("train_and_export")),OpenButton(TEXT("打开最佳模型回放"),TEXT("prediction")),OpenButton(TEXT("打开最新模型回放"),TEXT("latest")),
                SNew(SButton).Text(T(TEXT("打开误差报告"))).IsEnabled_Lambda([this](){return !Artifact(TEXT("evaluated")).IsEmpty()||!Artifact(TEXT("smoke")).IsEmpty();})
                    .OnClicked_Lambda([this](){FString Root=Artifact(TEXT("evaluated"));if(Root.IsEmpty())Root=Artifact(TEXT("smoke"));FPlatformProcess::LaunchFileInDefaultExternalApplication(*(Root/TEXT("report.html")));return FReply::Handled();})})])]
        +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,8)[SNew(SExpandableArea).InitiallyCollapsed(true).HeaderContent()[Note(TEXT("高级设置 · 数据路径与性能预算"))].BodyContent()[SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight().Padding(0,8)[SNew(SCheckBox)
                .IsEnabled_Lambda([this](){return !Running;})
                .IsChecked_Lambda([this](){return bPhysicalLightInputs?ECheckBoxState::Checked:ECheckBoxState::Unchecked;})
                .OnCheckStateChanged_Lambda([this](ECheckBoxState State){bPhysicalLightInputs=State==ECheckBoxState::Checked;SavePreferences();})
                [Note(TEXT("新增输入：UE 有效线性 RGB + 灯面相对位置 / 距离 / 方向（需重新小规模验证）"))]]
            +SVerticalBox::Slot().AutoHeight().Padding(0,8)[Parameters]
            +SVerticalBox::Slot().AutoHeight()[PathRow(TEXT("采集批次目录"),Batch)]
            +SVerticalBox::Slot().AutoHeight()[PathRow(TEXT("当前共享多灯实验目录"),Workspace)]
            +SVerticalBox::Slot().AutoHeight()[PathRow(TEXT("复用已转换数据（可选；包含 prepared.json）"),Prepared)]
            +SVerticalBox::Slot().AutoHeight()[Actions({SNew(SButton).Text(T(TEXT("新建共享多灯实验"))).IsEnabled_Lambda([this](){return !Running;}).OnClicked_Lambda([this](){NewWorkspace();return FReply::Handled();}),StageButton(TEXT("重新生成报告与回放"),TEXT("report_and_export"))})]
            +SVerticalBox::Slot().AutoHeight().Padding(0,6)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(ArtifactSummary);})]]]
        +SVerticalBox::Slot().AutoHeight().Padding(0,8)[SNew(SProgressBar).Percent_Lambda([this](){return TOptional<float>(Fraction);})]
        +SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(Message);})]
        +SVerticalBox::Slot().AutoHeight().Padding(0,6)[Actions({
            SNew(SButton).Text(T(TEXT("停止当前任务"))).IsEnabled_Lambda([this](){return Running;}).OnClicked_Lambda([this](){FFileHelper::SaveStringToFile(TEXT("cancel"),*(JobDirectory/TEXT("cancel.flag")));Message=TEXT("已请求停止，等待当前安全检查点；已有产物保留。");return FReply::Handled();}),
            SNew(SButton).Text(T(TEXT("打开完整日志"))).IsEnabled_Lambda([this](){return IFileManager::Get().FileExists(*(JobDirectory/TEXT("worker.log")));}).OnClicked_Lambda([this](){FPlatformProcess::LaunchFileInDefaultExternalApplication(*(JobDirectory/TEXT("worker.log")));return FReply::Handled();}),
            SNew(SButton).Text(T(TEXT("打开结果目录"))).IsEnabled_Lambda([this](){return IFileManager::Get().DirectoryExists(*Workspace);}).OnClicked_Lambda([this](){FPlatformProcess::ExploreFolder(*Workspace);return FReply::Handled();})})]
        +SVerticalBox::Slot().AutoHeight()[SNew(SExpandableArea).InitiallyCollapsed(true).HeaderContent()[Note(TEXT("日志详情"))].BodyContent()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(LogTail);})]]]];
    InspectBatch();Refresh();RegisterActiveTimer(1.f,FWidgetActiveTimerDelegate::CreateLambda([this](double,float){Refresh();return EActiveTimerReturnType::Continue;}));
}
SGITrainingPipeline::~SGITrainingPipeline(){if(Process.IsValid())FPlatformProcess::CloseProc(Process);}
void SGITrainingPipeline::SavePreferences()
{
    GConfig->SetBool(Section,TEXT("PhysicalLightInputs"),bPhysicalLightInputs,GEditorPerProjectIni);
    GConfig->SetString(Section,TEXT("Batch"),*Batch,GEditorPerProjectIni);GConfig->SetString(Section,TEXT("Workspace"),*Workspace,GEditorPerProjectIni);
    GConfig->SetString(Section,TEXT("Prepared"),*Prepared,GEditorPerProjectIni);GConfig->SetString(Section,TEXT("Job"),*JobDirectory,GEditorPerProjectIni);
    for(auto Pair:{TPair<const TCHAR*,int32>(TEXT("SmokeSteps"),SmokeSteps),{TEXT("BatchSize"),BatchSize},{TEXT("QualityMaximum"),QualityMaximum},{TEXT("QualityEvery"),QualityEvery}})GConfig->SetInt(Section,Pair.Key,Pair.Value,GEditorPerProjectIni);
    GConfig->Flush(false,GEditorPerProjectIni);
}
void SGITrainingPipeline::InspectBatch()
{
    TSharedPtr<FJsonObject> B;BatchComplete=false;StateCount=0;ReferenceStates.Empty();
    if(Read(Batch/TEXT("batch.json"),B))
    {
        const auto& States=B->GetArrayField(TEXT("states"));StateCount=States.Num();BatchComplete=B->GetStringField(TEXT("status"))==TEXT("complete")&&StateCount==B->GetIntegerField(TEXT("expected_states"));
        if(InspectedBatch!=Batch)StateIndex=FMath::Max(0,StateCount-1);InspectedBatch=Batch;
        for(const auto& State:States)ReferenceStates.Add(State->AsObject());
        BatchSummary=FString::Printf(TEXT("%s\n%d/%d 状态 · %d 训练 + %d 验证 · %s"),*FPaths::GetCleanFilename(Batch),StateCount,B->GetIntegerField(TEXT("expected_states")),B->GetIntegerField(TEXT("train_count")),B->GetIntegerField(TEXT("validation_count")),BatchComplete?TEXT("采集已完成"):TEXT("采集未完成"));
    }
    else BatchSummary=TEXT("尚未选择完整采集批次。完成采集后点击“使用当前关卡的采集批次”。");
    if(ReferencePicker){ReferencePicker->RefreshOptions();if(ReferenceStates.IsValidIndex(StateIndex))ReferencePicker->SetSelectedItem(ReferenceStates[StateIndex]);}
}
void SGITrainingPipeline::NewWorkspace()
{
    TSharedPtr<FJsonObject> P;FString PreparedBatch;
    if(!Read(Prepared/TEXT("prepared.json"),P)||!P->TryGetStringField(TEXT("batch_directory"),PreparedBatch)||!FPaths::IsSamePath(PreparedBatch,Batch))Prepared.Empty();
    Workspace=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GIWorkflows")/(TEXT("SharedLighting_")+FDateTime::Now().ToString(TEXT("%Y%m%d_%H%M%S"))+TEXT("_")+FGuid::NewGuid().ToString(EGuidFormats::Digits).Left(8)));
    JobDirectory.Empty();Metadata.Reset();LogTail.Empty();WorkspaceCompatible=true;Message=TEXT("已选择新的共享多灯实验。可以复用同批次转换数据。");SavePreferences();
}
FString SGITrainingPipeline::Artifact(const TCHAR* Key)const
{const TSharedPtr<FJsonObject>* A=nullptr;FString Value;if(Metadata&&Metadata->TryGetObjectField(TEXT("artifacts"),A))(*A)->TryGetStringField(Key,Value);return Value;}
void SGITrainingPipeline::OpenArtifact(const TCHAR* Key){const FString Path=Artifact(Key);if(!Path.IsEmpty())OpenPlayback.ExecuteIfBound(Path);}
bool SGITrainingPipeline::CanStage(const FString& Stage)const
{
    if(Running||CaptureBusy.Get(false)||!BatchComplete||!WorkspaceCompatible)return false;
    const bool Ready=!Artifact(TEXT("prepared")).IsEmpty()||!Prepared.IsEmpty();
    if(Stage==TEXT("review"))return !Artifact(TEXT("reference")).IsEmpty();
    if(Stage==TEXT("shared_check"))return Ready;
    if(Stage==TEXT("smoke")||Stage==TEXT("train_and_export")||Stage==TEXT("full")||Stage==TEXT("pipeline"))
    {
        if(!Metadata||!Metadata->HasField(TEXT("reference_review"))||!Ready)return false;
        if(Stage==TEXT("smoke")||Stage==TEXT("pipeline"))return true;
        TSharedPtr<FJsonObject> C;bool Passed=false;
        return Read(Artifact(TEXT("smoke"))/TEXT("config.json"),C)&&C->TryGetBoolField(TEXT("smoke_passed"),Passed)&&Passed&&C->GetStringField(TEXT("architecture"))==TEXT("shared_light");
    }
    if(Stage==TEXT("evaluate")||Stage==TEXT("report_and_export"))return !Artifact(TEXT("full")).IsEmpty();
    if(Stage==TEXT("export"))return !Artifact(TEXT("evaluated")).IsEmpty();
    return true;
}
TSharedRef<SWidget> SGITrainingPipeline::StageButton(const TCHAR* Label,const TCHAR* Stage)
{const FString Name(Stage);return SNew(SButton).Text(T(Label)).IsEnabled_Lambda([this,Name](){return CanStage(Name);}).OnClicked_Lambda([this,Name](){StartStage(Name);return FReply::Handled();});}
TSharedRef<SWidget> SGITrainingPipeline::Number(const TCHAR* Label,int32& Value,int32 Minimum,int32 Maximum)
{int32* Target=&Value;return SNew(SVerticalBox)+SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).Text(T(Label))]
    +SVerticalBox::Slot().AutoHeight()[SNew(SBox).WidthOverride(155)[SNew(SSpinBox<int32>).MinValue(Minimum).MaxValue(Maximum).Value_Lambda([Target](){return *Target;}).IsEnabled_Lambda([this](){return !Running;}).OnValueChanged_Lambda([this,Target](int32 V){*Target=V;SavePreferences();})]];}
bool SGITrainingPipeline::StartStage(const FString& Stage)
{
    if(!CanStage(Stage)){Message=TEXT("前置步骤未完成，或当前任务仍在运行。请按页面顺序操作。");return false;}
    if(Workspace.IsEmpty())NewWorkspace();
    const FString Project=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());const FString Python=GIPythonExecutable(Project),Script=Project/TEXT("GITraining/workflow.py");
    if(!IFileManager::Get().FileExists(*Python)||!IFileManager::Get().FileExists(*Script)){Message=TEXT("未找到项目 Python 环境或训练脚本。");return false;}
    if(StateIndex<0||StateIndex>=StateCount){Message=TEXT("请选择有效的参考状态。");return false;}
    FString QualityPlan;GConfig->GetString(TEXT("GI.Quality"),TEXT("Plan"),QualityPlan,GEditorPerProjectIni);
    if((Stage==TEXT("full")||Stage==TEXT("pipeline")||Stage==TEXT("train_and_export"))&&!IFileManager::Get().FileExists(*QualityPlan)){Message=TEXT("请先在回放页保存固定相机与画质门槛。");return false;}
    JobDirectory=Workspace/TEXT("Jobs")/FGuid::NewGuid().ToString(EGuidFormats::Digits);IFileManager::Get().MakeDirectory(*JobDirectory,true);
    const auto Request=MakeShared<FJsonObject>();Request->SetStringField(TEXT("workspace"),FPaths::ConvertRelativePathToFull(Workspace));Request->SetStringField(TEXT("batch"),FPaths::ConvertRelativePathToFull(Batch));Request->SetStringField(TEXT("stage"),Stage);Request->SetNumberField(TEXT("state_index"),StateIndex);
    Request->SetStringField(TEXT("ui_profile"),TEXT("shared_static_v1"));Request->SetStringField(TEXT("quality_plan"),QualityPlan);
    if(!Prepared.IsEmpty())Request->SetStringField(TEXT("prepared"),FPaths::ConvertRelativePathToFull(Prepared));
    const auto Settings=SharedSettings(SmokeSteps,BatchSize,QualityMaximum,QualityEvery);
    Settings->SetBoolField(TEXT("physical_light_inputs"),bPhysicalLightInputs);Request->SetObjectField(TEXT("settings"),Settings);
    if(bPhysicalLightInputs&&(Stage==TEXT("prepare")||Stage==TEXT("shared_check")||Stage==TEXT("smoke")||Stage==TEXT("full")||Stage==TEXT("train_and_export")||Stage==TEXT("pipeline")))
    {
        const FString NativePath=JobDirectory/TEXT("native_light_inputs.json");FString Error;
        if(!GINativeLightFeatures::ExportBatch(Batch,NativePath,Error)){Message=TEXT("UE 灯光特征导出失败：")+Error;return false;}
        Request->SetStringField(TEXT("native_light_inputs"),NativePath);
    }
    const FString RequestPath=JobDirectory/TEXT("request.json");if(!Write(RequestPath,Request)){Message=TEXT("无法保存任务请求。");return false;}
    if(Process.IsValid())FPlatformProcess::CloseProc(Process);
    const FString Arguments=FString::Printf(TEXT("-u \"%s\" --request \"%s\""),*Script,*RequestPath);
    Process=FPlatformProcess::CreateProc(*Python,*Arguments,true,true,true,nullptr,0,*Project,nullptr);
    if(!Process.IsValid()){Message=TEXT("无法启动训练任务。");return false;}
    Running=true;Fraction=0;Message=TEXT("任务已启动，正在加载环境…");SavePreferences();return true;
}
void SGITrainingPipeline::Refresh()
{
    Metadata.Reset();Read(Workspace/TEXT("workflow.json"),Metadata);WorkspaceCompatible=true;
    for(const TCHAR* Key:{TEXT("smoke"),TEXT("full")})
    {const FString Root=Artifact(Key);TSharedPtr<FJsonObject> C;FString Architecture;if(!Root.IsEmpty()&&Read(Root/TEXT("config.json"),C)&&C->TryGetStringField(TEXT("architecture"),Architecture)&&Architecture!=TEXT("shared_light"))WorkspaceCompatible=false;}
    TSharedPtr<FJsonObject> S;
    if(!JobDirectory.IsEmpty()&&Read(JobDirectory/TEXT("status.json"),S))
    {
        const FString Status=S->GetStringField(TEXT("status"));Running=Status==TEXT("running");Fraction=S->GetNumberField(TEXT("fraction"));
        FString Stage;S->TryGetStringField(TEXT("stage"),Stage);Message=Status+TEXT(" · ")+Stage+TEXT(" · ")+S->GetStringField(TEXT("message"));
        if(Running){double Pid=0;if(S->TryGetNumberField(TEXT("pid"),Pid)&&Pid>0&&!FPlatformProcess::IsApplicationRunning(uint32(Pid))){Running=false;Message=TEXT("进程已退出，未写完成状态；请查看日志后重试。");}}
    }
    else if(Process.IsValid()&&!FPlatformProcess::IsProcRunning(Process)){Running=false;Message=TEXT("任务进程已退出，未生成状态文件；请检查环境和日志。");}
    if(!WorkspaceCompatible)Message=TEXT("当前目录属于旧模型实验。请在高级设置中“新建共享多灯实验”。");
    FString Log;if(!JobDirectory.IsEmpty()&&FFileHelper::LoadFileToString(Log,*(JobDirectory/TEXT("worker.log"))))LogTail=Log.Right(3500);
    ArtifactSummary=TEXT("产物路径：\n");for(const TCHAR* Key:{TEXT("reference"),TEXT("prepared"),TEXT("shared_inputs"),TEXT("smoke"),TEXT("full"),TEXT("prediction")})if(!Artifact(Key).IsEmpty())ArtifactSummary+=FString(Key)+TEXT(": ")+Artifact(Key)+TEXT("\n");
    ReadinessSummary=Metadata&&Metadata->HasField(TEXT("reference_review"))?TEXT("代表状态回放已确认。 "):TEXT("代表状态回放尚未确认。 ");
    const TSharedPtr<FJsonObject>* Ready=nullptr;
    if(Metadata&&Metadata->TryGetObjectField(TEXT("shared_readiness"),Ready))
    {
        ReadinessSummary+=FString::Printf(TEXT("共享输入：%d灯，%d训练/%d验证。"),(*Ready)->GetIntegerField(TEXT("lights")),(*Ready)->GetIntegerField(TEXT("training_states")),(*Ready)->GetIntegerField(TEXT("validation_states")));
        const TArray<TSharedPtr<FJsonValue>>* Coverage=nullptr;int32 Off=0,Color=0,Outside=0;
        if((*Ready)->TryGetArrayField(TEXT("light_coverage"),Coverage))for(const auto& Row:*Coverage){Off+=Row->AsObject()->GetBoolField(TEXT("has_off_sample"))?1:0;Color+=Row->AsObject()->GetBoolField(TEXT("rgb_varies"))?1:0;}
        if((*Ready)->TryGetArrayField(TEXT("validation_range"),Coverage))for(const auto& Row:*Coverage)Outside+=Row->AsObject()->GetIntegerField(TEXT("parameters_outside_training_range"))>0?1:0;
        ReadinessSummary+=FString::Printf(TEXT("\n%d盏灯有关闭样本，%d盏灯有RGB变化；%d个验证状态存在超出训练参数范围的分量。"),Off,Color,Outside);
    }
    else ReadinessSummary+=TEXT("等待转换并检查共享输入。");
    FString Plan;GConfig->GetString(TEXT("GI.Quality"),TEXT("Plan"),Plan,GEditorPerProjectIni);TSharedPtr<FJsonObject> Q;
    const TArray<TSharedPtr<FJsonValue>>* Views=nullptr;
    QualitySummary=Read(Plan,Q)&&Q->TryGetArrayField(TEXT("views"),Views)?FString::Printf(TEXT("画质方案：%d个固定相机。完整训练沿用批次的留出验证状态。"),Views->Num()):TEXT("尚未保存画质方案，请到回放页保存固定相机与门槛。");
    FString Verdict;if(Metadata&&Metadata->TryGetStringField(TEXT("quality_verdict"),Verdict))QualitySummary+=TEXT("\n最近验收：")+Verdict;
}

#if WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
class FGIWaitWorkflow : public IAutomationLatentCommand
{
    FAutomationTestBase* Test;TSharedRef<SGITrainingPipeline> Panel;double Deadline=FPlatformTime::Seconds()+300;
public:
    FGIWaitWorkflow(FAutomationTestBase* T,TSharedRef<SGITrainingPipeline> P):Test(T),Panel(P){}
    bool Update()override
    {
        Panel->Refresh();
        if(Panel->IsRunning()&&FPlatformTime::Seconds()<Deadline)return false;
        Test->TestFalse(TEXT("Worker finished within timeout"),Panel->IsRunning());
        Test->TestTrue(TEXT("UI-launched Python stage completed"),Panel->GetMessage().StartsWith(TEXT("complete")));
        if(!Panel->GetMessage().StartsWith(TEXT("complete")))Test->AddError(Panel->GetMessage());
        return true;
    }
};
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIWorkflowTest,"Hyl.GILighting.TrainingWorkflow",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIWorkflowTest::RunTest(const FString&)
{
    FString BatchPath,WorkspacePath;
    if(!FParse::Value(FCommandLine::Get(),TEXT("GIWorkflowBatch="),BatchPath)||!FParse::Value(FCommandLine::Get(),TEXT("GIWorkflowWorkspace="),WorkspacePath)){AddError(TEXT("Pass GIWorkflowBatch and GIWorkflowWorkspace"));return false;}
    FString Stage=TEXT("check");FParse::Value(FCommandLine::Get(),TEXT("GIWorkflowStage="),Stage);
    if(Stage!=TEXT("check")&&Stage!=TEXT("reference")){AddError(TEXT("Automation allows only check/reference stages"));return false;}
    auto Panel=SNew(SGITrainingPipeline);Panel->SetTestPaths(BatchPath,WorkspacePath);
    if(!TestTrue(TEXT("Workbench starts independent worker"),Panel->StartStage(Stage))){AddError(Panel->GetMessage());return false;}
    TestFalse(TEXT("Duplicate launch blocked"),Panel->StartStage(TEXT("check")));
    ADD_LATENT_AUTOMATION_COMMAND(FGIWaitWorkflow(this,Panel));return true;
}
#endif
