#include "Modules/ModuleManager.h"
#include "SGIOfflineValidation.h"
#include "SGITrainingPipeline.h"
#include "GILighting/GILightingStateManager.h"
#include "GILighting/GIBuildProvenance.h"
#include "Editor.h"
#include "Engine/Selection.h"
#include "Engine/Level.h"
#include "EngineUtils.h"
#include "ScopedTransaction.h"
#include "ToolMenus.h"
#include "PropertyEditorModule.h"
#include "IDetailsView.h"
#include "IDetailCustomization.h"
#include "DetailLayoutBuilder.h"
#include "DetailCategoryBuilder.h"
#include "DetailWidgetRow.h"
#include "PropertyHandle.h"
#include "IDetailPropertyRow.h"
#include "IPropertyTypeCustomization.h"
#include "IDetailChildrenBuilder.h"
#include "Framework/Docking/TabManager.h"
#include "Widgets/Docking/SDockTab.h"
#include "Widgets/SCompoundWidget.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SComboBox.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SScrollBox.h"
#include "Widgets/Layout/SWidgetSwitcher.h"
#include "Widgets/Layout/SWrapBox.h"
#include "Widgets/Layout/SExpandableArea.h"
#include "Widgets/Text/STextBlock.h"
#include "Styling/AppStyle.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformProcess.h"
#include "Misc/Paths.h"
#if WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"
#include "Tests/AutomationEditorCommon.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "Framework/Application/SlateApplication.h"
#include "ImageUtils.h"
#include "PropertyPath.h"
#include "Engine/DirectionalLight.h"
#endif

namespace GILightingWindow
{
static const FName TabName(TEXT("GILightingWorkbench"));
class SWorkbench;
static TWeakPtr<SWorkbench> Workbench;
static void Open(AGILightingStateManager* Manager=nullptr);
static FText Text(const TCHAR* Value){return FText::FromString(Value);}
struct FGroup { FString Title; TArray<FName> Fields; };

class FTrainingStateDetails : public IPropertyTypeCustomization
{
public:
    virtual void CustomizeHeader(TSharedRef<IPropertyHandle> Handle,FDetailWidgetRow& Row,IPropertyTypeCustomizationUtils&) override
    {
        auto State=Handle->GetChildHandle(TEXT("State"));
        auto Id=State.IsValid()?State->GetChildHandle(TEXT("StateId")):nullptr;
        auto Validation=Handle->GetChildHandle(TEXT("bValidation"));
        Row.NameContent()[Handle->CreatePropertyNameWidget()];
        Row.ValueContent()[SNew(STextBlock).Text_Lambda([Id,Validation]()
        {
            FName Name;bool IsValidation=false;
            if(Id.IsValid())Id->GetValue(Name);
            if(Validation.IsValid())Validation->GetValue(IsValidation);
            return FText::FromString(Name.ToString()+(IsValidation?TEXT(" · 验证"):TEXT(" · 训练")));
        })];
    }
    virtual void CustomizeChildren(TSharedRef<IPropertyHandle> Handle,IDetailChildrenBuilder& Children,IPropertyTypeCustomizationUtils&) override
    {
        uint32 Count=0;Handle->GetNumChildren(Count);
        for(uint32 I=0;I<Count;++I)if(auto Child=Handle->GetChildHandle(I))Children.AddProperty(Child.ToSharedRef());
    }
};

// Explicit categories and field order replace the Actor's alphabetical category layout.
class FPageDetails : public IDetailCustomization
{
public:
    TArray<FGroup> Groups;
    explicit FPageDetails(const TArray<FGroup>& InGroups):Groups(InGroups){}
    virtual void CustomizeDetails(IDetailLayoutBuilder& Builder) override
    {
        TArray<FName> Categories;Builder.GetCategoryNames(Categories);
        for(FName Category:Categories)Builder.HideCategory(Category);
        // AActor's parent customization creates this category after our own customization.
        Builder.HideCategory(TEXT("TransformCommon"));
        for(int32 I=0;I<Groups.Num();++I)
        {
            auto& Category=Builder.EditCategory(FName(*FString::Printf(TEXT("GIWindow_%08x_%d"),GetTypeHash(Groups[I].Title),I)),FText::FromString(Groups[I].Title));
            Category.SetSortOrder(I);
            if(Groups[I].Title==TEXT("配对结果")||Groups[I].Title==TEXT("编辑完整计划"))Category.InitiallyCollapsed(true);
            for(FName Field:Groups[I].Fields)
            {
                auto Property=Builder.GetProperty(Field,AGILightingStateManager::StaticClass());
                if(Property->IsValidHandle())
                {
                    auto& Row=Category.AddProperty(Property);
                    if(Field==TEXT("TrainingStates"))Row.ShouldAutoExpand(false);
                    if(Field==TEXT("HQValidationDirectory"))Row.DisplayName(Text(TEXT("采集目录（留空使用最后一次）")));
                    else if(Field==TEXT("bHQValidationUseGPU"))Row.DisplayName(Text(TEXT("同时做 GPU 对照（含 CPU 参考）")));
                    else if(Field==TEXT("bArchiveComparisonBaselines"))Row.DisplayName(Text(TEXT("对照成功后保存基线")));
                    else if(Field==TEXT("SelectedTrainingStateIndex"))Row.DisplayName(Text(TEXT("选中状态索引（从 0 开始）")));
                    else if(Field==TEXT("TrainingStates"))Row.DisplayName(Text(TEXT("训练状态列表")));
                }
            }
        }
    }
};

// Existing Actors retain serialized data; their Details panel becomes an entry point.
class FManagerDetails : public IDetailCustomization
{
public:
    virtual void CustomizeDetails(IDetailLayoutBuilder& Builder) override
    {
        TArray<TWeakObjectPtr<UObject>> Objects;Builder.GetObjectsBeingCustomized(Objects);
        TWeakObjectPtr<AGILightingStateManager> Manager;
        if(Objects.Num()==1)Manager=Cast<AGILightingStateManager>(Objects[0].Get());
        TArray<FName> Categories;Builder.GetCategoryNames(Categories);
        for(FName Category:Categories)if(Category.ToString().StartsWith(TEXT("GI Lighting")))Builder.HideCategory(Category);
        auto& Category=Builder.EditCategory(TEXT("GI Workbench"),Text(TEXT("GI 光照工作台")));Category.SetSortOrder(0);
        Category.AddCustomRow(Text(TEXT("打开 GI 光照工作台"))).WholeRowContent()
        [SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight().Padding(0,4)
            [SNew(STextBlock).Text(Text(TEXT("灯光状态、采集、校验与基线已移至独立窗口。配置仍保存在此 Actor 中。"))).AutoWrapText(true)]
            +SVerticalBox::Slot().AutoHeight().Padding(0,4)
            [SNew(SButton).Text(Text(TEXT("打开 GI 光照工作台"))).OnClicked_Lambda([Manager](){Open(Manager.Get());return FReply::Handled();})]];
    }
};
struct FManagerChoice
{
    TWeakObjectPtr<AGILightingStateManager> Actor;
    explicit FManagerChoice(AGILightingStateManager* InActor):Actor(InActor){}
};

class SWorkbench : public SCompoundWidget
{
public:
    SLATE_BEGIN_ARGS(SWorkbench){} SLATE_END_ARGS()
    void Construct(const FArguments&)
    {
        Switcher=SNew(SWidgetSwitcher);
        Switcher->AddSlot()[ScenePage()];Switcher->AddSlot()[PlanPage()];
        Switcher->AddSlot()[CapturePage()];Switcher->AddSlot()[ValidationPage()];
        SAssignNew(Playback,SGIOfflineValidation);
        Switcher->AddSlot()[SAssignNew(Training,SGITrainingPipeline).ManagerBatch_Lambda([this](){return Manager.IsValid()?Manager->TrainingBatchDirectory:FString();})
            .CaptureBusy_Lambda([this](){return (GEditor&&GEditor->IsLightingBuildCurrentlyRunning())||(Manager.IsValid()&&Manager->IsGIWorkBusy());})
            .OnOpenPlayback_Lambda([this](const FString& Root){if(Playback->LoadRun(Root)){ActivePage=5;Switcher->SetActiveWidgetIndex(5);}})];
        Switcher->AddSlot()[Playback.ToSharedRef()];
        auto Navigation=SNew(SHorizontalBox);
        const TCHAR* Names[]={TEXT("1  灯光绑定"),TEXT("2  状态计划"),TEXT("3  烘焙采集"),TEXT("4  原始/HQ校验"),TEXT("5  共享多灯训练"),TEXT("6  画质与回放")};
        for(int32 I=0;I<6;++I)Navigation->AddSlot().FillWidth(1).Padding(2)
            [SNew(SButton).HAlign(HAlign_Center).Text(Text(Names[I]))
                .ButtonColorAndOpacity_Lambda([this,I](){return ActivePage==I?FLinearColor(.12f,.35f,.55f):FLinearColor(.18f,.18f,.18f);})
                .OnClicked_Lambda([this,I](){ActivePage=I;Switcher->SetActiveWidgetIndex(I);return FReply::Handled();})];
        ChildSlot[SNew(SBorder).Padding(12)[SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,8)
            [SNew(SHorizontalBox)
                +SHorizontalBox::Slot().FillWidth(1)
                [SAssignNew(ManagerPicker,SComboBox<TSharedPtr<FManagerChoice>>).OptionsSource(&Choices)
                    .IsEnabled_Lambda([this](){return !Busy();})
                    .OnComboBoxOpening_Lambda([this](){RefreshManagers();})
                    .OnGenerateWidget_Lambda([](TSharedPtr<FManagerChoice> Choice){return SNew(STextBlock).Text(ChoiceText(Choice));})
                    .OnSelectionChanged_Lambda([this](TSharedPtr<FManagerChoice> Choice,ESelectInfo::Type){if(Choice.IsValid())SetTarget(Choice->Actor.Get());})
                    [SNew(STextBlock).Text_Lambda([this](){auto* M=Manager.Get();return M?FText::FromString(M->GetActorLabel()+TEXT(" · ")+M->GetLevel()->GetOutermost()->GetName()):Text(TEXT("选择当前关卡的 GI Manager"));})]]
                +SHorizontalBox::Slot().AutoWidth().Padding(8,0)
                [SNew(SButton).Text(Text(TEXT("使用选中 Actor"))).IsEnabled_Lambda([this](){return !Busy();})
                    .OnClicked_Lambda([this](){if(GEditor){auto* M=Cast<AGILightingStateManager>(GEditor->GetSelectedActors()->GetTop(AGILightingStateManager::StaticClass()));if(M)SetTarget(M);}return FReply::Handled();})]
                +SHorizontalBox::Slot().AutoWidth()
                [SNew(SButton).Text(Text(TEXT("创建 GI Manager"))).IsEnabled_Lambda([this](){return CanCreate();})
                    .OnClicked_Lambda([this](){CreateManager();return FReply::Handled();})]]
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)
            [SNew(STextBlock).Text_Lambda([this](){return FText::FromString(Manager.IsValid()?TEXT("配置随关卡保存 · 关闭窗口不会中止采集 · 所有采集均保留"):(Choices.Num()>1?TEXT("当前关卡有多个 Manager，请在上方明确选择。窗口不会自动切换目标。"):TEXT("未找到已加载的 Manager。请加载对应分区，或创建一个 Manager。")));}).AutoWrapText(true)]
            +SVerticalBox::Slot().AutoHeight()[Navigation]
            +SVerticalBox::Slot().FillHeight(1).Padding(0,8)[Switcher.ToSharedRef()]
            +SVerticalBox::Slot().AutoHeight()[SNew(SBorder).Padding(8)[SNew(SBox).MaxDesiredHeight(140)
                [SNew(SScrollBox)+SScrollBox::Slot()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return StatusText();})]]]]]];
        RefreshManagers();
    }
    virtual void Tick(const FGeometry& Geometry,double Time,float Delta) override
    {
        SCompoundWidget::Tick(Geometry,Time,Delta);
        if(Time-LastRefresh>.5){LastRefresh=Time;RefreshManagers();}
    }
    void SetTarget(AGILightingStateManager* Target)
    {
        if(Target && (!EditorWorld() || Target->GetWorld()!=EditorWorld() || Target->IsTemplate()))return;
        if(Target && Target!=Manager.Get() && Busy())return;
        if(Manager.Get()==Target && Target)return;
        Manager=Target;for(auto& View:Views)View->SetObject(Target);
    }
    AGILightingStateManager* GetTarget() const{return Manager.Get();}
    int32 GetPageCount() const{return Switcher->GetNumWidgets();}
#if WITH_DEV_AUTOMATION_TESTS
    void ShowPage(int32 Page){ActivePage=Page;Switcher->SetActiveWidgetIndex(Page);}
    TArray<FName> VisibleFields(int32 Page) const
    {
        TArray<FName> Result;
        for(const auto& Path:Views[Page]->GetPropertiesInOrderDisplayed())
            if(Path.IsValid()&&Path.GetRootProperty().Property.IsValid())Result.AddUnique(Path.GetRootProperty().Property->GetFName());
        return Result;
    }
#endif
private:
    TWeakObjectPtr<AGILightingStateManager> Manager;
    TWeakObjectPtr<UWorld> LastWorld;
    TArray<TSharedPtr<FManagerChoice>> Choices;
    TSharedPtr<SComboBox<TSharedPtr<FManagerChoice>>> ManagerPicker;
    TArray<TSharedPtr<IDetailsView>> Views;
    TSharedPtr<SWidgetSwitcher> Switcher;
    TSharedPtr<SGITrainingPipeline> Training;
    TSharedPtr<SGIOfflineValidation> Playback;
    int32 ActivePage=0;
    double LastRefresh=0;
    FString WindowMessage;
    static UWorld* EditorWorld(){return GEditor?GEditor->GetEditorWorldContext().World():nullptr;}
    static FText ChoiceText(TSharedPtr<FManagerChoice> Choice)
    {auto* M=Choice.IsValid()?Choice->Actor.Get():nullptr;return M?FText::FromString(M->GetActorLabel()+TEXT(" · ")+M->GetLevel()->GetOutermost()->GetName()):Text(TEXT("已卸载"));}
    bool Busy() const
    {
        if(Training.IsValid()&&Training->IsRunning())return true;
        if((GEditor&&(GEditor->PlayWorld||GEditor->IsLightingBuildCurrentlyRunning()))||(Manager.IsValid()&&Manager->IsGIWorkBusy()))return true;
        for(const auto& Choice:Choices)if(Choice->Actor.IsValid()&&Choice->Actor->IsGIWorkBusy())return true;
        return false;
    }
    bool Editable() const{return Manager.IsValid()&&Manager->GetWorld()==EditorWorld()&&!Busy();}
    bool CanCreate() const{return EditorWorld() && Choices.IsEmpty() && !Busy();}
    void RefreshManagers()
    {
        UWorld* World=EditorWorld();TArray<AGILightingStateManager*> Found;
        if(World)for(TActorIterator<AGILightingStateManager> It(World);It;++It)if(IsValid(*It))Found.Add(*It);
        Found.Sort([](const auto& A,const auto& B){return A.GetPathName()<B.GetPathName();});
        bool Changed=LastWorld.Get()!=World||Choices.Num()!=Found.Num();
        if(!Changed)for(int32 I=0;I<Found.Num();++I)if(Choices[I]->Actor.Get()!=Found[I]){Changed=true;break;}
        if(!Changed)return;
        LastWorld=World;Choices.Reset();for(auto* M:Found)Choices.Add(MakeShared<FManagerChoice>(M));
        if(!Manager.IsValid()||!Found.Contains(Manager.Get()))SetTarget(nullptr);
        if(!Manager.IsValid()&&Found.Num()==1)SetTarget(Found[0]);
        if(ManagerPicker)ManagerPicker->RefreshOptions();
    }
    void CreateManager()
    {
        RefreshManagers();if(!CanCreate())return;
        const FScopedTransaction Transaction(Text(TEXT("创建 GI Manager")));EditorWorld()->Modify();
        FActorSpawnParameters Params;Params.ObjectFlags|=RF_Transactional;
        if(auto* M=EditorWorld()->SpawnActor<AGILightingStateManager>(Params))
        {M->SetActorLabel(TEXT("GI Manager"));M->MarkPackageDirty();RefreshManagers();SetTarget(M);}
    }
    FText StatusText() const
    {
        if(ActivePage==4)return Text(TEXT("训练使用冻结采集批次，不修改当前关卡；失败时查看本次任务日志。原始/HQ检查确认后才允许进入训练。"));
        if(ActivePage==5)return Text(TEXT("独立回放无需 GI Manager，也不修改当前关卡。状态直接读取各自归档，无需重新烘焙。"));
        auto* M=Manager.Get();if(!M)return Text(TEXT("请选择或创建 GI Manager。"));
        FString S=M->LastOperation;
        if(M->IsTrainingBatchRunning())S=M->TrainingBatchStatus+TEXT("\n")+S;
        if(M->IsGIWorkBusy()&&!M->RawExportProgress.IsEmpty())S=M->RawExportProgress+TEXT("\n")+S;
        if(!WindowMessage.IsEmpty())S=WindowMessage+TEXT("\n")+S;
        return FText::FromString(S.IsEmpty()?TEXT("就绪"):S);
    }
    TSharedRef<SWidget> Note(const TCHAR* Message){return SNew(STextBlock).Text(Text(Message)).AutoWrapText(true);}
    TSharedRef<SWidget> Action(const TCHAR* Label,void(AGILightingStateManager::*Method)(),const TCHAR* Hint=TEXT(""),bool Pause=false)
    {
        return SNew(SButton).Text(Text(Label)).ToolTipText(Text(Hint))
            .IsEnabled_Lambda([this,Pause](){return Pause?(Manager.IsValid()&&Manager->IsTrainingBatchRunning()):Editable();})
            .OnClicked_Lambda([this,Method,Pause](){if((Pause&&Manager.IsValid()&&Manager->IsTrainingBatchRunning())||Editable()){WindowMessage.Empty();(Manager.Get()->*Method)();}return FReply::Handled();});
    }
    TSharedRef<SWrapBox> Actions(std::initializer_list<TSharedRef<SWidget>> Widgets)
    {auto Box=SNew(SWrapBox).UseAllottedSize(true).InnerSlotPadding(FVector2D(6,6));for(const auto& Widget:Widgets)Box->AddSlot()[Widget];return Box;}
    TSharedRef<SWidget> Properties(TArray<FGroup> Groups)
    {
        FDetailsViewArgs Args;Args.bUpdatesFromSelection=false;Args.bLockable=false;Args.NameAreaSettings=FDetailsViewArgs::HideNameArea;
        Args.bHideSelectionTip=true;Args.bShowOptions=false;Args.bShowPropertyMatrixButton=false;
        auto View=FModuleManager::LoadModuleChecked<FPropertyEditorModule>(TEXT("PropertyEditor")).CreateDetailView(Args);
        View->RegisterInstancedCustomPropertyLayout(AGILightingStateManager::StaticClass(),FOnGetDetailCustomizationInstance::CreateLambda([Groups](){return MakeShared<FPageDetails>(Groups);}));
        View->RegisterInstancedCustomPropertyTypeLayout(TEXT("GITrainingState"),FOnGetPropertyTypeCustomizationInstance::CreateLambda([](){return MakeShared<FTrainingStateDetails>();}));
        View->SetIsPropertyEditingEnabledDelegate(FIsPropertyEditingEnabled::CreateSP(this,&SWorkbench::Editable));Views.Add(View);return View;
    }
    TSharedRef<SWidget> Folder(const TCHAR* Label,TFunction<FString(const AGILightingStateManager&)> Path)
    {
        return SNew(SButton).Text(Text(Label)).IsEnabled_Lambda([this](){return Manager.IsValid();})
            .OnClicked_Lambda([this,Path](){if(auto* M=Manager.Get()){const FString Dir=Path(*M);if(!Dir.IsEmpty()&&IFileManager::Get().DirectoryExists(*Dir)){FPlatformProcess::ExploreFolder(*Dir);WindowMessage.Empty();}else WindowMessage=TEXT("目录不存在，请先完成对应操作。");}return FReply::Handled();});
    }
    TSharedRef<SWidget> ScenePage()
    {
        return SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)[Note(TEXT("先绑定灯光，再加载或编辑状态。资产与关卡修改后请正常保存。添加全部灯光只扫描已加载的 Actor。"))]
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)[Actions({
                Action(TEXT("添加选中灯光"),&AGILightingStateManager::AddSelectedLights),Action(TEXT("添加全部已加载灯光"),&AGILightingStateManager::AddAllLoadedLights),
                Action(TEXT("加载资产并应用"),&AGILightingStateManager::LoadAndApplyDataAsset),Action(TEXT("场景 → 当前资产"),&AGILightingStateManager::CaptureSceneToDataAsset,TEXT("读取场景参数并写入选中的 DataAsset，之后保存资产。")),
                Action(TEXT("读取场景到工作状态"),&AGILightingStateManager::CaptureSceneToWorkingState),Action(TEXT("应用工作状态"),&AGILightingStateManager::ApplyWorkingState),Action(TEXT("工作状态另存为新资产"),&AGILightingStateManager::CreateNewDataAsset)})]
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)
            [SNew(SExpandableArea).InitiallyCollapsed(true).HeaderContent()[Note(TEXT("分步操作"))].BodyContent()[Actions({Action(TEXT("仅加载资产到工作状态"),&AGILightingStateManager::LoadDataAsset),Action(TEXT("工作状态 → 当前资产"),&AGILightingStateManager::WriteWorkingStateToDataAsset)})]]
            +SVerticalBox::Slot().FillHeight(1)[Properties({{TEXT("灯光绑定"),{TEXT("Bindings")}},{TEXT("光照状态"),{TEXT("StateAsset"),TEXT("WorkingState")}}})];
    }
    TSharedRef<SWidget> PlanPage()
    {
        return SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)[Note(TEXT("随机数量不含功能状态；19 盏有效灯默认另加 20 个训练状态，验证数量不变。先将场景灯光设置为有效参考亮度；全暗仅关闭绑定灯。生成不烘焙；修改后的计划会新建批次并重新采集全部计划状态，旧档案不会自动合并。"))]
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)[Actions({Action(TEXT("随机改变当前场景"),&AGILightingStateManager::RandomizeSceneLights),Action(TEXT("生成随机 + 功能训练计划"),&AGILightingStateManager::GenerateRandomTrainingStates),Action(TEXT("向现有计划追加功能状态"),&AGILightingStateManager::AppendFunctionalTrainingStates),Action(TEXT("上一个"),&AGILightingStateManager::PreviousTrainingState),Action(TEXT("应用选中状态"),&AGILightingStateManager::ApplySelectedTrainingState),Action(TEXT("下一个"),&AGILightingStateManager::NextTrainingState)})]
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){auto* M=Manager.Get();return M?FText::FromString(FString::Printf(TEXT("计划 %d 个状态 · 索引 %d\n%s"),M->TrainingStates.Num(),M->SelectedTrainingStateIndex,*M->TrainingStatePreviewStatus)):FText::GetEmpty();})]
            +SVerticalBox::Slot().FillHeight(1)[Properties({{TEXT("选择状态"),{TEXT("SelectedTrainingStateIndex")}},{TEXT("状态数量与划分"),{TEXT("TrainingStateCount"),TEXT("ValidationStateCount"),TEXT("TrainingSplitSeed")}},{TEXT("功能状态（仅训练集，复用生成计划时的参考灯光）"),{TEXT("FunctionalStates")}},{TEXT("随机范围"),{TEXT("RandomLights")}},{TEXT("编辑完整计划"),{TEXT("TrainingStates")}}})];
    }
    TSharedRef<SWidget> CapturePage()
    {
        return SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)[Note(TEXT("单次：当前场景 → CPU Lightmass → 原始导出 → 配对检查。批次：按冻结计划逐状态采集，并完成对照与基线归档。暂停会等待当前状态结束。"))]
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)[Actions({Action(TEXT("采集当前场景（含配对检查）"),&AGILightingStateManager::BuildCPUAndExportRaw),Action(TEXT("采集全部计划状态"),&AGILightingStateManager::StartTrainingBatch),Action(TEXT("暂停批次"),&AGILightingStateManager::PauseTrainingBatch,TEXT("当前状态采集及基线保存完成后暂停。"),true),Action(TEXT("恢复已有批次"),&AGILightingStateManager::ResumeTrainingBatch),Action(TEXT("检查批次完整性"),&AGILightingStateManager::ValidateTrainingBatch),Folder(TEXT("打开采集目录"),[](const auto& M){return M.LastRawExportDirectory;}),Folder(TEXT("打开批次目录"),[](const auto& M){return M.TrainingBatchDirectory;})})]
            +SVerticalBox::Slot().FillHeight(1)[Properties({{TEXT("单次采集与公共设置"),{TEXT("RawExportQuality"),TEXT("LastRawExportDirectory"),TEXT("RawExportProgress")}},{TEXT("训练批次"),{TEXT("TrainingBatchName"),TEXT("bTrainingGPUComparison"),TEXT("TrainingBatchDirectory"),TEXT("TrainingBatchStatus")}}})];
    }
    TSharedRef<SWidget> ValidationPage()
    {
        auto Latest=SNew(SButton).Text(Text(TEXT("选择最新普通采集并检查"))).IsEnabled_Lambda([this](){return Editable();})
            .OnClicked_Lambda([this](){if(Editable()){auto* M=Manager.Get();M->ValidateLatestCapturePairing();if(!M->PairingCheckedDirectory.IsEmpty()){M->Modify();M->HQValidationDirectory=M->PairingCheckedDirectory;M->MarkPackageDirty();}WindowMessage.Empty();}return FReply::Handled();});
        return SNew(SVerticalBox)
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)[Note(TEXT("共用一个采集目录；留空使用最后一次采集。GPU 模式已包含 CPU 参考，不必再单独运行 CPU。默认对照成功后自动保存新基线。"))]
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)[Actions({Action(TEXT("配对检查 + 数值对照 + 基线"),&AGILightingStateManager::RunHQValidation,TEXT("依据 GPU 和自动归档选项执行；归档关闭时只生成对照报告。")),Action(TEXT("仅检查配对完整性"),&AGILightingStateManager::ValidateHQInput),Latest,Folder(TEXT("打开对照报告"),[](const auto& M){return M.bHQValidationUseGPU?M.GPUComparisonReportDirectory:M.CPUComparisonReportDirectory;}),Folder(TEXT("打开基线目录"),[](const auto& M){return M.LastBaselineDirectory;})})]
            +SVerticalBox::Slot().AutoHeight().Padding(0,0,0,6)
            [SNew(SExpandableArea).InitiallyCollapsed(true).HeaderContent()[Note(TEXT("已有报告 / 基线操作"))].BodyContent()[Actions({Action(TEXT("归档已有报告为新基线"),&AGILightingStateManager::SaveComparisonAsBaseline),Action(TEXT("校验保存的基线"),&AGILightingStateManager::VerifySavedBaseline)})]]
            +SVerticalBox::Slot().FillHeight(1)[Properties({{TEXT("对照输入"),{TEXT("HQValidationDirectory"),TEXT("bHQValidationUseGPU"),TEXT("bArchiveComparisonBaselines")}},{TEXT("配对结果"),{TEXT("PairingStatus"),TEXT("PairingCheckedDirectory"),TEXT("PairingCaptureId"),TEXT("PairingMappingCount"),TEXT("PairingHQTextureCount"),TEXT("PairingMipCount"),TEXT("PairingCheckedAtUtc"),TEXT("PairingDetails")}},{TEXT("数值对照结果"),{TEXT("CPUComparisonStatus"),TEXT("CPUComparisonReportDirectory"),TEXT("GPUComparisonStatus"),TEXT("GPUComparisonReportDirectory")}},{TEXT("基线归档"),{TEXT("LastBaselineDirectory"),TEXT("BaselineStatus"),TEXT("BaselineSourceReportDirectory")}}})];
    }
};
static void Open(AGILightingStateManager* Manager)
{
    FGlobalTabmanager::Get()->TryInvokeTab(TabName);
    if(Manager)if(auto Panel=Workbench.Pin())Panel->SetTarget(Manager);
}
}

class FGILightingEditorModule : public IModuleInterface
{
public:
    virtual void StartupModule() override
    {
        BuildStarted=FEditorDelegates::OnLightingBuildStarted.AddLambda([](){if(GEditor)GIBuildProvenance::Invalidate(GEditor->GetEditorWorldContext().World());});
        using namespace GILightingWindow;
        FGlobalTabmanager::Get()->RegisterNomadTabSpawner(TabName,FOnSpawnTab::CreateLambda([](const FSpawnTabArgs&)
        {
            auto Panel=SNew(SWorkbench);Workbench=Panel;
            return SNew(SDockTab).TabRole(ETabRole::NomadTab)[Panel];
        })).SetDisplayName(Text(TEXT("GI 光照工作台"))).SetTooltipText(Text(TEXT("灯光状态、训练采集、数值校验与基线"))).SetMenuType(ETabSpawnerMenuType::Hidden);
        auto& Properties=FModuleManager::LoadModuleChecked<FPropertyEditorModule>(TEXT("PropertyEditor"));
        Properties.RegisterCustomClassLayout(AGILightingStateManager::StaticClass()->GetFName(),FOnGetDetailCustomizationInstance::CreateLambda([](){return MakeShared<FManagerDetails>();}));
        Properties.NotifyCustomizationModuleChanged();
        UToolMenus::RegisterStartupCallback(FSimpleMulticastDelegate::FDelegate::CreateRaw(this,&FGILightingEditorModule::RegisterMenus));
    }
    virtual void ShutdownModule() override
    {
        FEditorDelegates::OnLightingBuildStarted.Remove(BuildStarted);
        UToolMenus::UnRegisterStartupCallback(this);UToolMenus::UnregisterOwner(this);
        if(auto Tab=FGlobalTabmanager::Get()->FindExistingLiveTab(GILightingWindow::TabName))Tab->RequestCloseTab();
        FGlobalTabmanager::Get()->UnregisterNomadTabSpawner(GILightingWindow::TabName);
        if(auto* Properties=FModuleManager::GetModulePtr<FPropertyEditorModule>(TEXT("PropertyEditor")))
        {Properties->UnregisterCustomClassLayout(AGILightingStateManager::StaticClass()->GetFName());Properties->NotifyCustomizationModuleChanged();}
    }
    void RegisterMenus()
    {
        FToolMenuOwnerScoped Owner(this);
        UToolMenus::Get()->ExtendMenu(TEXT("LevelEditor.MainMenu.Window"))->FindOrAddSection(TEXT("WindowLayout"))
            .AddMenuEntry(TEXT("GILightingWorkbench"),GILightingWindow::Text(TEXT("GI 光照工作台")),GILightingWindow::Text(TEXT("打开 GI 灯光状态、采集与验证工具")),FSlateIcon(),FUIAction(FExecuteAction::CreateLambda([](){GILightingWindow::Open();})));
    }
    FDelegateHandle BuildStarted;
};
IMPLEMENT_MODULE(FGILightingEditorModule,GILightingEditor)

#if WITH_DEV_AUTOMATION_TESTS
class FGIWindowScreenshots : public IAutomationLatentCommand
{
    FAutomationTestBase* Test;
    TWeakPtr<GILightingWindow::SWorkbench> Panel;
    int32 Page=0;
    double Next=FPlatformTime::Seconds()+1.0;
public:
    FGIWindowScreenshots(FAutomationTestBase* InTest,TSharedPtr<GILightingWindow::SWorkbench> InPanel):Test(InTest),Panel(InPanel){}
    virtual bool Update() override
    {
        if(FPlatformTime::Seconds()<Next)return false;
        auto P=Panel.Pin();if(!P){Test->AddError(TEXT("Workbench lost"));return true;}
        const FName Expected[]={TEXT("Bindings"),TEXT("RandomLights"),TEXT("RawExportQuality"),TEXT("HQValidationDirectory")};
        if(Page<4)
        {
            const auto Fields=P->VisibleFields(Page);
            Test->TestTrue(FString::Printf(TEXT("Page %d has intended fields"),Page),Fields.Contains(Expected[Page]));
            Test->TestFalse(TEXT("Actor transform is not shown in workbench"),Fields.Contains(TEXT("RootComponent")));
        }
        TArray<FColor> Pixels;FIntVector Size;
        if(Test->TestTrue(TEXT("Workbench screenshot captured"),FSlateApplication::Get().TakeScreenshot(P.ToSharedRef(),Pixels,Size)))
        {
            const FString Dir=FPaths::ProjectSavedDir()/TEXT("Automation/GIWorkbench");IFileManager::Get().MakeDirectory(*Dir,true);
            TArray64<uint8> PNG;FImageUtils::PNGCompressImageArray(Size.X,Size.Y,Pixels,PNG);
            Test->TestTrue(TEXT("Screenshot saved"),FFileHelper::SaveArrayToFile(PNG,*(Dir/FString::Printf(TEXT("page_%d.png"),Page+1))));
        }
        if(++Page<6){P->ShowPage(Page);Next=FPlatformTime::Seconds()+.5;return false;}
        P->SetTarget(nullptr);Test->TestNull(TEXT("Manager target can be cleared"),P->GetTarget());
        if(auto Tab=FGlobalTabmanager::Get()->FindExistingLiveTab(GILightingWindow::TabName))Tab->RequestCloseTab();
        return true;
    }
};

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIWorkbenchTest,"Hyl.GILighting.WorkbenchWindow",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIWorkbenchTest::RunTest(const FString&)
{
    UWorld* World=FAutomationEditorCommonUtils::CreateNewMap();
    GILightingWindow::Open();auto Panel=GILightingWindow::Workbench.Pin();
    if(!TestTrue(TEXT("Window registered and opens"),Panel.IsValid()))return false;
    TestNull(TEXT("Empty map has no target"),Panel->GetTarget());
    auto* A=World->SpawnActor<AGILightingStateManager>();A->SetActorLabel(TEXT("GI Manager - Window Test"));
    World->SpawnActor<ADirectionalLight>();A->AddAllLoadedLights();A->FunctionalStates.bEnabled=false;A->GenerateRandomTrainingStates();
    GILightingWindow::Open(A);TestEqual(TEXT("Opening Actor targets that Manager"),Panel->GetTarget(),A);
    auto* B=World->SpawnActor<AGILightingStateManager>();Panel->SetTarget(B);TestEqual(TEXT("Explicit second Manager selection"),Panel->GetTarget(),B);Panel->SetTarget(A);
    TestEqual(TEXT("Six workflow pages"),Panel->GetPageCount(),6);
    TestFalse(TEXT("Actor no longer exposes action buttons"),A->FindFunctionChecked(TEXT("BuildCPUAndExportRaw"))->HasMetaData(TEXT("CallInEditor")));
    if(auto Window=FSlateApplication::Get().FindWidgetWindow(Panel.ToSharedRef()))Window->Resize(FVector2D(1200,900));
    ADD_LATENT_AUTOMATION_COMMAND(FGIWindowScreenshots(this,Panel));return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIWorkbenchValidationTest,"Hyl.GILighting.WorkbenchValidation",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIWorkbenchValidationTest::RunTest(const FString&)
{
    FString Root;if(!FParse::Value(FCommandLine::Get(),TEXT("GIWindowCapture="),Root)){AddError(TEXT("Pass -GIWindowCapture=<paired capture>"));return false;}
    auto* M=FAutomationEditorCommonUtils::CreateNewMap()->SpawnActor<AGILightingStateManager>();
    M->LastRawExportDirectory=TEXT("Original capture selection");M->HQValidationDirectory=Root;
    M->ValidateHQInput();TestEqual(TEXT("Shared input pairing succeeds"),M->PairingStatus,FString(TEXT("Verified")));
    TestEqual(TEXT("Pairing preserves last build selection"),M->LastRawExportDirectory,FString(TEXT("Original capture selection")));
    M->bHQValidationUseGPU=false;M->RunHQValidation();
    TestTrue(TEXT("Combined CPU workflow succeeds"),M->CPUComparisonStatus.StartsWith(TEXT("Completed")));
    TestTrue(TEXT("CPU baseline archived"),M->BaselineStatus.StartsWith(TEXT("Saved immutable")));
    const FString CPUVersion=M->LastBaselineDirectory;
    M->bHQValidationUseGPU=true;M->RunHQValidation();
    TestTrue(TEXT("Combined GPU workflow succeeds"),M->GPUComparisonStatus.StartsWith(TEXT("Completed")));
    TestTrue(TEXT("GPU baseline archived"),M->BaselineStatus.StartsWith(TEXT("Saved immutable")));
    TestNotEqual(TEXT("New comparison creates a separate baseline"),M->LastBaselineDirectory,CPUVersion);
    TestEqual(TEXT("GPU and CPU share one report"),M->CPUComparisonReportDirectory,M->GPUComparisonReportDirectory);
    TestEqual(TEXT("Comparison preserves last build selection"),M->LastRawExportDirectory,FString(TEXT("Original capture selection")));
    return true;
}
#endif
