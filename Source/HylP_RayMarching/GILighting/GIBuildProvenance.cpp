#include "GIBuildProvenance.h"
#if WITH_EDITOR
#include "Engine/World.h"
#include "Engine/MapBuildDataRegistry.h"
#include "Engine/LightMapTexture2D.h"
#include "LightMap.h"
#include "SceneManagement.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/AutomationTest.h"

namespace GIBuildProvenance
{
using FJson=TSharedPtr<FJsonObject>;
static bool Read(const FString& Path,FJson& Out)
{FString Text;return FFileHelper::LoadFileToString(Text,*Path)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Out)&&Out.IsValid();}
static FString Hash(const FString& Path){return LexToString(FMD5Hash::HashFile(*Path));}
static bool Write(const FString& Path,const FJson& Object)
{
    FString Text;FJsonSerializer::Serialize(Object.ToSharedRef(),TJsonWriterFactory<>::Create(&Text));
    IFileManager::Get().MakeDirectory(*FPaths::GetPath(Path),true);
    const FString Temp=Path+TEXT(".tmp");
    return FFileHelper::SaveStringToFile(Text,*Temp,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)&&IFileManager::Get().Move(*Path,*Temp,true,true);
}
FString Directory(const FString& Map)
{FTCHARToUTF8 Utf(*Map);return FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GILightingBuildHistory")/FMD5::HashBytes((const uint8*)Utf.Get(),Utf.Length()));}
static void Append(const FString& Dir,const FJson& Object)
{
    FString Text;FJsonSerializer::Serialize(Object.ToSharedRef(),TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&Text));
    FFileHelper::SaveStringToFile(Text+TEXT("\n"),*(Dir/TEXT("history.jsonl")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,&IFileManager::Get(),FILEWRITE_Append);
}
static bool InvalidateAt(const FString& Dir)
{
    FJson Record;if(!Read(Dir/TEXT("latest.json"),Record))return false;
    Record->SetBoolField(TEXT("eligible_as_current"),false);
    Record->SetStringField(TEXT("invalidated_utc"),FDateTime::UtcNow().ToIso8601());
    Record->SetStringField(TEXT("invalidation_reason"),TEXT("A later lighting build started; its result is not yet associated with a successful tool capture."));
    const bool OK=Write(Dir/TEXT("latest.json"),Record);if(OK)Append(Dir,Record);return OK;
}
void Invalidate(UWorld* World)
{if(World)InvalidateAt(Directory(World->GetOutermost()->GetName()));}

bool RecordCapture(UWorld* World,const FString& Capture,FString& Error)
{
    FJson State,Native,Session;
    if(!World||!Read(Capture/TEXT("state.json"),State)||!Read(Capture/TEXT("NativeHQ/manifest.json"),Native)||!Read(Capture/TEXT("session.json"),Session))
    {Error=TEXT("Cannot read completed capture identity.");return false;}
    FString Status,NativeStatus;Session->TryGetStringField(TEXT("status"),Status);Native->TryGetStringField(TEXT("status"),NativeStatus);
    const FString Map=World->GetOutermost()->GetName();
    if(Status!=TEXT("complete")||NativeStatus!=TEXT("complete")||Native->GetStringField(TEXT("map"))!=Map||State->GetObjectField(TEXT("lighting_state"))->GetStringField(TEXT("sourceMap"))!=Map)
    {Error=TEXT("Incomplete capture or different source map; current-build identity was not recorded.");return false;}
    FJson Record=MakeShared<FJsonObject>();
    Record->SetNumberField(TEXT("schema_version"),1);Record->SetStringField(TEXT("source_map"),Map);
    Record->SetStringField(TEXT("capture_directory"),FPaths::ConvertRelativePathToFull(Capture));
    Record->SetStringField(TEXT("capture_id"),Native->GetStringField(TEXT("capture_id")));
    Record->SetStringField(TEXT("state_id"),State->GetObjectField(TEXT("lighting_state"))->GetStringField(TEXT("stateId")));
    Record->SetStringField(TEXT("captured_utc"),State->GetStringField(TEXT("captured_utc")));
    Record->SetStringField(TEXT("recorded_utc"),FDateTime::UtcNow().ToIso8601());
    Record->SetStringField(TEXT("state_md5"),Hash(Capture/TEXT("state.json")));
    Record->SetStringField(TEXT("native_manifest_md5"),Hash(Capture/TEXT("NativeHQ/manifest.json")));
    Record->SetObjectField(TEXT("state_snapshot"),State.ToSharedRef());
    Record->SetBoolField(TEXT("eligible_as_current"),true);
    const FString Dir=Directory(Map);
    if(!Write(Capture/TEXT("build_identity.json"),Record)||!Write(Dir/TEXT("latest.json"),Record))
    {Error=TEXT("Cannot persist build identity; capture data is intact but current-build provenance is unavailable.");return false;}
    Append(Dir,Record);return true;
}

// Check the actual loaded registry's mapping -> lightmap texture association,
// source GUID and decode parameters. Never load an unloaded WP cell for a label.
static FString VerifyLoadedIdentity(const FJson& Native)
{
    TMap<FString,FJson> Textures;
    for(const auto& V:Native->GetArrayField(TEXT("textures")))Textures.Add(V->AsObject()->GetStringField(TEXT("id")),V->AsObject());
    if(Textures.IsEmpty()||Native->GetArrayField(TEXT("mappings")).IsEmpty())return TEXT("归档缺少 HQ 标识");
    for(const auto& V:Native->GetArrayField(TEXT("mappings")))
    {
        const auto Row=V->AsObject();FGuid Guid;
        if(!FGuid::Parse(Row->GetStringField(TEXT("component_build_data_id")),Guid))return TEXT("归档 BuildData ID 无效");
        auto* Registry=FindObject<UMapBuildDataRegistry>(nullptr,*Row->GetStringField(TEXT("registry_path")));
        if(!Registry)return TEXT("部分 BuiltData 尚未加载，不能确认整个场景匹配");
        const auto* Data=Registry->GetMeshBuildData(Guid);
        if(!Data||!Data->LightMap)return TEXT("当前 BuiltData 的 mapping 已改变");
        const auto Interaction=Data->LightMap->GetInteraction(ERHIFeatureLevel::SM5);
        if(Interaction.GetType()!=LMIT_Texture)return TEXT("当前 mapping 没有 HQ 纹理");
        auto* Texture=Interaction.GetTexture(0);
        const auto* Expected=Textures.Find(Row->GetStringField(TEXT("hq_texture")));
        if(!Texture||!Expected||Texture->GetPathName()!=(*Expected)->GetStringField(TEXT("asset_path"))||Texture->Source.GetId().ToString()!=(*Expected)->GetStringField(TEXT("source_id")))
            return TEXT("当前 HQ 纹理标识与归档不同");
        const auto Scale=Interaction.GetCoordinateScale(),Bias=Interaction.GetCoordinateBias();
        const auto& UV=Row->GetArrayField(TEXT("uv_scale_bias"));
        if(UV.Num()!=4||!FMath::IsNearlyEqual(double(Scale.X),UV[0]->AsNumber(),1e-7)||!FMath::IsNearlyEqual(double(Scale.Y),UV[1]->AsNumber(),1e-7)||!FMath::IsNearlyEqual(double(Bias.X),UV[2]->AsNumber(),1e-7)||!FMath::IsNearlyEqual(double(Bias.Y),UV[3]->AsNumber(),1e-7))return TEXT("当前 Lightmap UV 分配已改变");
        const TCHAR* Keys[]={TEXT("scale0"),TEXT("scale1"),TEXT("add0"),TEXT("add1")};
        for(int K=0;K<4;++K)
        {
            const FVector4f Value=K<2?Interaction.GetScaleArray()[K]:Interaction.GetAddArray()[K-2];
            const auto& Values=Row->GetArrayField(Keys[K]);if(Values.Num()!=4)return TEXT("归档解码参数无效");
            for(int J=0;J<4;++J)if(!FMath::IsNearlyEqual(double(Value[J]),Values[J]->AsNumber(),1e-7))return TEXT("当前 HQ 解码参数已改变");
        }
    }
    return {};
}
FString Describe(UWorld* World,const FString& ReplayMap,const FString& ReplayCaptureId)
{
    if(!World)return TEXT("当前编辑器地图：不可用。");
    const FString Map=World->GetOutermost()->GetName();FJson Record;
    if(!Read(Directory(Map)/TEXT("latest.json"),Record))return TEXT("当前编辑器地图：没有烘焙状态记录。历史 Build 不猜测归属；下一次工具采集成功后自动记录。");
    const FString Header=FString::Printf(TEXT("最近成功采集：%s | UTC %s | Capture %s"),*Record->GetStringField(TEXT("state_id")),*Record->GetStringField(TEXT("captured_utc")),*Record->GetStringField(TEXT("capture_id")));
    bool Eligible=false;Record->TryGetBoolField(TEXT("eligible_as_current"),Eligible);
    if(!Eligible)return Header+TEXT("\n当前 BuiltData：归属未确认，记录之后又启动过光照 Build。");
    const FString Capture=Record->GetStringField(TEXT("capture_directory"));FJson Native;
    if(Hash(Capture/TEXT("state.json"))!=Record->GetStringField(TEXT("state_md5"))||Hash(Capture/TEXT("NativeHQ/manifest.json"))!=Record->GetStringField(TEXT("native_manifest_md5"))||!Read(Capture/TEXT("NativeHQ/manifest.json"),Native))
        return Header+TEXT("\n当前 BuiltData：无法核验，归档缺失或校验值改变。");
    const FString Problem=VerifyLoadedIdentity(Native);
    if(!Problem.IsEmpty())return Header+TEXT("\n当前 BuiltData：未确认匹配；")+Problem;
    const bool Same=ReplayMap==Map&&!ReplayCaptureId.IsEmpty()&&ReplayCaptureId==Record->GetStringField(TEXT("capture_id"));
    return Header+TEXT("\n当前 BuiltData：HQ 标识及解码参数匹配。")+(ReplayCaptureId.IsEmpty()?TEXT(""):Same?TEXT("与当前回放来自同一次采集。"):TEXT("与当前回放不是同一次采集。"))+TEXT("（不代表实时灯光、曝光或画面采样方式一致）");
}

#if WITH_DEV_AUTOMATION_TESTS
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIBuildIdentityTest,"Hyl.GILighting.BuildIdentityJournal",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIBuildIdentityTest::RunTest(const FString&)
{
    const FString Dir=FPaths::ProjectSavedDir()/TEXT("Automation/GIBuildIdentity")/FGuid::NewGuid().ToString();
    FJson Record=MakeShared<FJsonObject>();Record->SetBoolField(TEXT("eligible_as_current"),true);Record->SetStringField(TEXT("capture_id"),TEXT("frozen-capture"));Record->SetStringField(TEXT("state_id"),TEXT("Random_063"));
    TestTrue(TEXT("Initial journal persists"),Write(Dir/TEXT("latest.json"),Record));
    TestTrue(TEXT("Later build invalidates identity"),InvalidateAt(Dir));FJson Loaded;
    TestTrue(TEXT("Journal survives reload"),Read(Dir/TEXT("latest.json"),Loaded));
    if(Loaded){TestFalse(TEXT("Stale capture cannot claim current BuiltData"),Loaded->GetBoolField(TEXT("eligible_as_current")));TestEqual(TEXT("Historical capture is preserved"),Loaded->GetStringField(TEXT("capture_id")),FString(TEXT("frozen-capture")));}
    TestTrue(TEXT("History appended"),IFileManager::Get().FileSize(*(Dir/TEXT("history.jsonl")))>0);
    TestNotEqual(TEXT("Maps have separate history"),Directory(TEXT("/Game/A")),Directory(TEXT("/Game/B")));
    TestNotEqual(TEXT("Unicode map names have separate history"),Directory(TEXT("/Game/清晨")),Directory(TEXT("/Game/夕阳")));
    FString Error;TestFalse(TEXT("No successful capture is fabricated"),RecordCapture(nullptr,Dir,Error));
    const FString Map=TEXT("/Temp/GIBuildIdentity_")+FGuid::NewGuid().ToString(EGuidFormats::Digits);
    UWorld* World=NewObject<UWorld>(CreatePackage(*Map));
    const FString Capture=Dir/TEXT("Capture");FJson State=MakeShared<FJsonObject>(),Lighting=MakeShared<FJsonObject>(),Native=MakeShared<FJsonObject>(),Session=MakeShared<FJsonObject>();
    Lighting->SetStringField(TEXT("sourceMap"),Map);Lighting->SetStringField(TEXT("stateId"),TEXT("Random_063"));State->SetObjectField(TEXT("lighting_state"),Lighting.ToSharedRef());State->SetStringField(TEXT("captured_utc"),TEXT("2026-11-16T00:00:00Z"));
    Native->SetStringField(TEXT("status"),TEXT("complete"));Native->SetStringField(TEXT("map"),Map);Native->SetStringField(TEXT("capture_id"),TEXT("test-capture"));Native->SetArrayField(TEXT("textures"),{});Native->SetArrayField(TEXT("mappings"),{});
    Session->SetStringField(TEXT("status"),TEXT("incomplete"));Write(Capture/TEXT("state.json"),State);Write(Capture/TEXT("NativeHQ/manifest.json"),Native);Write(Capture/TEXT("session.json"),Session);
    TestFalse(TEXT("Incomplete capture cannot become latest build"),RecordCapture(World,Capture,Error));
    Session->SetStringField(TEXT("status"),TEXT("complete"));Write(Capture/TEXT("session.json"),Session);
    TestTrue(TEXT("Completed capture identity persists"),RecordCapture(World,Capture,Error));
    TestTrue(TEXT("Per-capture identity exists"),Read(Capture/TEXT("build_identity.json"),Loaded));
    if(Loaded)TestEqual(TEXT("Actual captured state retained"),Loaded->GetObjectField(TEXT("state_snapshot"))->GetObjectField(TEXT("lighting_state"))->GetStringField(TEXT("stateId")),FString(TEXT("Random_063")));
    TestTrue(TEXT("Missing HQ identity never claims native match"),Describe(World,Map,TEXT("test-capture")).Contains(TEXT("未确认匹配")));
    State->SetStringField(TEXT("tampered"),TEXT("changed"));Write(Capture/TEXT("state.json"),State);
    TestTrue(TEXT("Changed archive is detected"),Describe(World,Map,TEXT("test-capture")).Contains(TEXT("校验值改变")));
    Invalidate(World);TestTrue(TEXT("Manual rebuild invalidates recorded state"),Describe(World,Map,TEXT("test-capture")).Contains(TEXT("启动过光照 Build")));
    return true;
}
#endif
}
#endif
