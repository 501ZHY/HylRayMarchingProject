#include "GITrainingArchive.h"
#if WITH_EDITOR
#include "Serialization/JsonSerializer.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "Misc/PackageName.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformFileManager.h"
#include "UObject/Package.h"

namespace GITrainingArchive
{
bool Read(const FString& Path,FJson& O)
{
    FString S;return FFileHelper::LoadFileToString(S,*Path)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(S),O)&&O.IsValid();
}
bool Write(const FString& Path,const FJson& O)
{
    FString S;if(!O || !FJsonSerializer::Serialize(O.ToSharedRef(),TJsonWriterFactory<>::Create(&S))) return false;
    IFileManager::Get().MakeDirectory(*FPaths::GetPath(Path),true);
    const FString Temp=Path+TEXT(".tmp_")+FGuid::NewGuid().ToString();
    return FFileHelper::SaveStringToFile(S,*Temp,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)&&IFileManager::Get().Move(*Path,*Temp,true,true,false,true);
}
FString HashFile(const FString& P){return LexToString(FMD5Hash::HashFile(*P));}
static FString HashText(const FString& S){FTCHARToUTF8 U(*S);return FMD5::HashBytes((const uint8*)U.Get(),U.Length());}
static FString JsonText(const FJson& O){FString S;FJsonSerializer::Serialize(O.ToSharedRef(),TJsonWriterFactory<>::Create(&S));return S;}
static uint32 U32(const uint8* P){uint32 V;FMemory::Memcpy(&V,P,4);return V;}
static FString SurfaceFingerprintHash(const FJson& Fingerprint)
{
    FJson Identity=MakeShared<FJsonObject>();TArray<FString> Keys;Fingerprint->Values.GetKeys(Keys);Keys.Sort();
    for(const auto& Key:Keys)if(Key!=TEXT("valid_mask_md5"))Identity->SetField(Key,Fingerprint->Values[Key]);
    return HashText(JsonText(Identity));
}
static bool SafeRelative(const FString& S)
{return !S.IsEmpty() && FPaths::IsRelative(S) && !S.Contains(TEXT("..")) && !S.Contains(TEXT(":")) && !S.StartsWith(TEXT("/")) && !S.StartsWith(TEXT("\\"));}

bool PublishBaseline(const FString& ReportDirectory,const FString& BaselineRoot,FString& VersionDirectory,FString& Error)
{
    VersionDirectory.Empty();FJson Report,Session,Native,State;
    FString Status,Root,CaptureId;
    if(!Read(ReportDirectory/TEXT("report.json"),Report)||!Report->TryGetStringField(TEXT("status"),Status)||Status!=TEXT("complete")||
        !Report->TryGetStringField(TEXT("capture_directory"),Root)||!Report->TryGetStringField(TEXT("capture_id"),CaptureId))
    {Error=TEXT("Baseline requires a completed comparison report.");return false;}
    FGuid Guid;if(!FGuid::ParseExact(CaptureId,EGuidFormats::Digits,Guid)) {Error=TEXT("Invalid baseline capture ID.");return false;}
    bool Paired=false;
    if(!Read(Root/TEXT("session.json"),Session)||Session->GetStringField(TEXT("status"))!=TEXT("complete")||Session->GetStringField(TEXT("capture_id"))!=CaptureId||
        !Session->TryGetBoolField(TEXT("native_hq_paired"),Paired)||!Paired||!Read(Root/TEXT("state.json"),State)||!Read(Root/TEXT("NativeHQ/manifest.json"),Native)||
        Report->GetStringField(TEXT("state_md5"))!=HashFile(Root/TEXT("state.json"))||Report->GetStringField(TEXT("native_manifest_md5"))!=HashFile(Root/TEXT("NativeHQ/manifest.json"))||
        Session->GetStringField(TEXT("native_hq_manifest_md5"))!=Report->GetStringField(TEXT("native_manifest_md5")))
    {Error=TEXT("Baseline source is missing, changed or not the report's paired capture.");return false;}
    const TArray<TSharedPtr<FJsonValue>> *Mappings=nullptr,*Textures=nullptr,*Jobs=nullptr;
    if(!Native->TryGetArrayField(TEXT("mappings"),Mappings)||Mappings->IsEmpty()||!Native->TryGetArrayField(TEXT("textures"),Textures)||!Native->TryGetArrayField(TEXT("raw_jobs"),Jobs))
    {Error=TEXT("Native baseline reference manifest is incomplete.");return false;}
    for(const auto& V:*Mappings)
    {
        const FJson M=V->AsObject();const FString Key=M->GetStringField(TEXT("raw_job"))/M->GetStringField(TEXT("raw_mapping"));
        if(!SafeRelative(Key)||IFileManager::Get().FileSize(*(Root/(Key+TEXT(".giraw"))))<0||HashFile(Root/(Key+TEXT(".giraw")))!=M->GetStringField(TEXT("raw_md5"))||HashFile(Root/(Key+TEXT(".json")))!=M->GetStringField(TEXT("raw_metadata_md5")))
        {Error=TEXT("Raw reference changed since comparison: ")+Key;return false;}
    }
    for(const auto& V:*Jobs)
    {const FJson J=V->AsObject();const FString Job=J->GetStringField(TEXT("job"));if(!SafeRelative(Job)||HashFile(Root/Job/TEXT("result.json"))!=J->GetStringField(TEXT("result_md5"))){Error=TEXT("Raw job changed since comparison.");return false;}}
    for(const auto& V:*Textures)
    {
        const FJson T=V->AsObject();const FString SourceFile=T->GetStringField(TEXT("source_mip0_file"));
        if(!SafeRelative(SourceFile)||HashFile(Root/TEXT("NativeHQ")/SourceFile)!=T->GetStringField(TEXT("source_mip0_md5"))){Error=TEXT("Native HQ source changed since comparison.");return false;}
        for(const auto& P:T->GetArrayField(TEXT("platform_mips")))
        {const FJson M=P->AsObject();const FString File=M->GetStringField(TEXT("file"));if(!SafeRelative(File)||HashFile(Root/TEXT("NativeHQ")/File)!=M->GetStringField(TEXT("md5"))){Error=TEXT("Native HQ mip changed since comparison.");return false;}}
    }
    VersionDirectory=FPaths::ConvertRelativePathToFull(BaselineRoot/CaptureId/(TEXT("v_")+FDateTime::UtcNow().ToString(TEXT("%Y%m%d_%H%M%S"))+TEXT("_")+FGuid::NewGuid().ToString()));
    FJson Pin=MakeShared<FJsonObject>();Pin->SetStringField(TEXT("reason"),TEXT("Referenced by immutable lighting baseline; never prune as a loose build."));Pin->SetStringField(TEXT("capture_id"),CaptureId);
    // Presence is sufficient for retention protection; existing pins are never removed or overwritten.
    const FString PinPath=Root/TEXT("retention.protected.json");
    if(!IFileManager::Get().FileExists(*PinPath)&&!Write(PinPath,Pin)){Error=TEXT("Cannot protect baseline capture from retention.");return false;}
    FJson Manifest=MakeShared<FJsonObject>();Manifest->SetNumberField(TEXT("schema_version"),1);Manifest->SetStringField(TEXT("status"),TEXT("building"));
    Manifest->SetStringField(TEXT("version_id"),FPaths::GetCleanFilename(VersionDirectory));Manifest->SetStringField(TEXT("created_utc"),FDateTime::UtcNow().ToIso8601());
    Manifest->SetStringField(TEXT("capture_id"),CaptureId);Manifest->SetStringField(TEXT("capture_directory"),Root);Manifest->SetStringField(TEXT("source_report_directory"),ReportDirectory);
    Manifest->SetStringField(TEXT("decoder_version_provenance"),Report->HasField(TEXT("comparison_cpp_md5"))?TEXT("Comparison source hash recorded in report; GPU reports additionally record shader hashes and device."):TEXT("Legacy report: C++ decoder source hash was not recorded at comparison time. Preserve as legacy; do not infer a historical code revision."));
    Manifest->SetStringField(TEXT("policy"),TEXT("Immutable version. Dataset references this manifest hash; newer reports do not replace it. Source capture is retention-protected."));
    if(!Write(VersionDirectory/TEXT("baseline.json"),Manifest)){Error=TEXT("Cannot create baseline version.");return false;}
    TArray<TSharedPtr<FJsonValue>> Files;
    auto Copy=[&](const FString& From,const FString& Rel)
    {
        if(!SafeRelative(Rel)) return false;
        const FString To=VersionDirectory/Rel;IFileManager::Get().MakeDirectory(*FPaths::GetPath(To),true);
        const FString Hash=HashFile(From);const int64 Size=IFileManager::Get().FileSize(*From);
        if(Size<0||IFileManager::Get().Copy(*To,*From,false,false)!=COPY_OK||IFileManager::Get().FileSize(*To)!=Size||HashFile(To)!=Hash||HashFile(From)!=Hash) return false;
        FJson F=MakeShared<FJsonObject>();F->SetStringField(TEXT("file"),Rel);F->SetStringField(TEXT("md5"),Hash);F->SetNumberField(TEXT("bytes"),double(Size));Files.Add(MakeShared<FJsonValueObject>(F));return true;
    };
    IPlatformFile& PF=FPlatformFileManager::Get().GetPlatformFile();bool OK=PF.IsSymlink(*ReportDirectory)==ESymlinkResult::NonSymlink;
    const FString Source=FPaths::ConvertRelativePathToFull(ReportDirectory)+TEXT("/");
    if(OK) OK=PF.IterateDirectoryRecursively(*ReportDirectory,[&](const TCHAR* Path,bool Directory)
    {
        if(PF.IsSymlink(Path)!=ESymlinkResult::NonSymlink){OK=false;return false;}
        if(Directory) return true;
        FString Rel=FPaths::ConvertRelativePathToFull(Path);if(!FPaths::MakePathRelativeTo(Rel,*Source)||!Copy(Path,TEXT("report")/Rel)){OK=false;return false;}return true;
    })&&OK;
    OK=OK&&Copy(Root/TEXT("session.json"),TEXT("reference/session.json"))&&Copy(Root/TEXT("state.json"),TEXT("reference/state.json"))&&Copy(Root/TEXT("NativeHQ/manifest.json"),TEXT("reference/native_hq_manifest.json"));
    Manifest->SetArrayField(TEXT("files"),Files);Manifest->SetStringField(TEXT("status"),OK?TEXT("complete"):TEXT("failed"));
    if(!Write(VersionDirectory/TEXT("baseline.json"),Manifest)||!OK){Error=TEXT("Baseline copy/hash validation failed; partial version is marked failed.");return false;}
    return VerifyBaseline(VersionDirectory,Error);
}
bool VerifyBaseline(const FString& Directory,FString& Error)
{
    FJson M;const TArray<TSharedPtr<FJsonValue>>* Files=nullptr;
    if(!Read(Directory/TEXT("baseline.json"),M)||M->GetStringField(TEXT("status"))!=TEXT("complete")||!M->TryGetArrayField(TEXT("files"),Files)||Files->IsEmpty())
    {Error=TEXT("Baseline is missing/incomplete.");return false;}
    for(const auto& V:*Files)
    {
        const FJson F=V->AsObject();const FString Rel=F?F->GetStringField(TEXT("file")):FString();
        if(!SafeRelative(Rel)||IFileManager::Get().FileSize(*(Directory/Rel))!=int64(F->GetNumberField(TEXT("bytes")))||HashFile(Directory/Rel)!=F->GetStringField(TEXT("md5")))
        {Error=TEXT("Baseline snapshot file changed: ")+Rel;return false;}
    }
    return true;
}

bool BuildCorrespondence(const FString& Root,FJson& Index,FString& Error)
{
    FJson Native,State;
    if(!Read(Root/TEXT("NativeHQ/manifest.json"),Native)||!Read(Root/TEXT("state.json"),State)){Error=TEXT("Missing correspondence inputs.");return false;}
    const FJson Lighting=State->GetObjectField(TEXT("lighting_state"));
    Index=MakeShared<FJsonObject>();Index->SetNumberField(TEXT("schema_version"),2);Index->SetStringField(TEXT("source_map"),Lighting->GetStringField(TEXT("sourceMap")));
    Index->SetStringField(TEXT("quantity"),State->GetStringField(TEXT("quantity")));Index->SetNumberField(TEXT("quality"),State->GetNumberField(TEXT("quality")));
    Index->SetStringField(TEXT("policy"),TEXT("Strict surface identity: actor/component/LOD/type, world geometry/tangents/UV, dimensions and source packages. Solver output validity is per-state, NOT surface identity. Signature retains the full fingerprint for integrity. Legacy v1 fingerprints are compared with the same mask separation without rewriting archives."));
    Index->SetBoolField(TEXT("requires_per_state_valid_mask"),true);
    Index->SetStringField(TEXT("training_validity_policy"),TEXT("Use each state's interior bIsMapped mask for its loss; never treat unmapped texels as zero-valued targets. For paired cross-state texel comparisons use the intersection of both masks."));
    TMap<FString,FString> PackageHashes,JobSettings;TMap<FString,FJson> Records;
    auto AssetHash=[&](const FString& Asset,FString& Hash)
    {
        if(const FString* Existing=PackageHashes.Find(Asset)){Hash=*Existing;return true;}
        if(UObject* Loaded=FindObject<UObject>(nullptr,*Asset)) if(Loaded->GetOutermost()->IsDirty()) {Error=TEXT("Save source asset before training capture: ")+Asset;return false;}
        const FString Package=FPackageName::ObjectPathToPackageName(Asset);FString File;
        if(!FPackageName::DoesPackageExist(Package,&File)){Error=TEXT("Cannot fingerprint source asset: ")+Asset;return false;}
        FString S=Asset+TEXT("|")+HashFile(File);
        for(const TCHAR* Extension:{TEXT("uexp"),TEXT("ubulk")}){const FString Extra=FPaths::ChangeExtension(File,Extension);if(IFileManager::Get().FileExists(*Extra)) S+=TEXT("|")+HashFile(Extra);}
        Hash=HashText(S);PackageHashes.Add(Asset,Hash);return true;
    };
    for(const auto& V:Native->GetArrayField(TEXT("mappings")))
    {
        const FJson M=V->AsObject();const FString Job=M->GetStringField(TEXT("raw_job")),Id=M->GetStringField(TEXT("raw_mapping"));
        FJson Meta;TArray<uint8> Raw;
        if(!Read(Root/Job/(Id+TEXT(".json")),Meta)||!FFileHelper::LoadFileToArray(Raw,*(Root/Job/(Id+TEXT(".giraw"))))||Raw.Num()<52||FMD5::HashBytes(Raw.GetData(),Raw.Num())!=M->GetStringField(TEXT("raw_md5")))
        {Error=TEXT("Corrupt correspondence mapping: ")+Id;return false;}
        const uint8* P=Raw.GetData();const uint32 W=U32(P+24),H=U32(P+28),Pad=U32(P+40),T=U32(P+44),UV=U32(P+48);
        if(U32(P)!=0x57415247||U32(P+4)!=1||U32(P+32)!=4||U32(P+36)!=65||W<=2*Pad||H<=2*Pad||W>16384||H>16384||Pad>1||52+uint64(W)*H*65+uint64(T)*172!=uint64(Raw.Num())) {Error=TEXT("Invalid correspondence raw header.");return false;}
        const int LOD=M->GetIntegerField(TEXT("static_mesh_lod"));
        if(LOD<0){Error=TEXT("Unresolved LOD; cannot safely match cross-state mapping: ")+M->GetStringField(TEXT("component_path"));return false;}
        FString Actor=Meta->GetStringField(TEXT("actor_guid"));FGuid ActorGuid;
        if(!FGuid::Parse(Actor,ActorGuid)||!ActorGuid.IsValid()) Actor=Meta->GetStringField(TEXT("actor_path"));
        const FString Key=Actor+TEXT("|")+Meta->GetStringField(TEXT("component_name"))+TEXT("|")+FString::FromInt(LOD)+TEXT("|")+Meta->GetStringField(TEXT("mapping_type"));
        if(Records.Contains(Key)){Error=TEXT("Ambiguous component/LOD mapping (instance identity needs explicit support): ")+Key;return false;}
        FJson R=MakeShared<FJsonObject>(),Fingerprint=MakeShared<FJsonObject>();
        R->SetStringField(TEXT("stable_key"),Key);R->SetStringField(TEXT("raw_job"),Job);R->SetStringField(TEXT("raw_mapping"),Id);R->SetStringField(TEXT("raw_md5"),M->GetStringField(TEXT("raw_md5")));R->SetStringField(TEXT("component_path"),M->GetStringField(TEXT("component_path")));
        Fingerprint->SetNumberField(TEXT("lod"),LOD);Fingerprint->SetNumberField(TEXT("width"),W);Fingerprint->SetNumberField(TEXT("height"),H);Fingerprint->SetNumberField(TEXT("padding"),Pad);Fingerprint->SetNumberField(TEXT("lightmap_uv_channel"),UV);Fingerprint->SetNumberField(TEXT("triangles"),T);
        const FString Geometry=FMD5::HashBytes(P+52+uint64(W)*H*65,uint64(T)*172);
        if(Geometry!=Meta->GetStringField(TEXT("geometry_md5"))){Error=TEXT("Geometry hash mismatch: ")+Id;return false;}
        Fingerprint->SetStringField(TEXT("world_geometry_tangents_uv_md5"),Geometry);
        TArray<uint8> Mask;Mask.SetNumUninitialized(W*H);for(uint32 I=0;I<W*H;++I) Mask[I]=(I%W>=Pad&&I%W<W-Pad&&I/W>=Pad&&I/W<H-Pad&&P[52+uint64(I)*65+64])?1:0;
        Fingerprint->SetStringField(TEXT("valid_mask_md5"),FMD5::HashBytes(Mask.GetData(),Mask.Num()));
        int64 ValidCount=0;for(uint8 Value:Mask)ValidCount+=Value;
        R->SetNumberField(TEXT("valid_texel_count"),ValidCount);
        TArray<TSharedPtr<FJsonValue>> Assets=Meta->GetArrayField(TEXT("material_assets"));Assets.Insert(MakeShared<FJsonValueString>(Meta->GetStringField(TEXT("mesh_asset"))),0);
        TArray<TSharedPtr<FJsonValue>> AssetSignatures;
        for(const auto& A:Assets){FString Hash;if(!AssetHash(A->AsString(),Hash)) return false;AssetSignatures.Add(MakeShared<FJsonValueString>(A->AsString()+TEXT("|")+Hash));}
        Fingerprint->SetArrayField(TEXT("mesh_and_material_packages"),AssetSignatures);
        R->SetObjectField(TEXT("fingerprint"),Fingerprint);R->SetStringField(TEXT("signature"),HashText(JsonText(Fingerprint)));
        R->SetStringField(TEXT("surface_identity_signature"),SurfaceFingerprintHash(Fingerprint));Records.Add(Key,R);
        if(!JobSettings.Contains(Job))
        {
            FJson Build;if(!Read(Root/Job/TEXT("build.json"),Build)){Error=TEXT("Missing build settings.");return false;}
            FJson Settings=MakeShared<FJsonObject>();Settings->SetObjectField(TEXT("lightmass"),Build->GetObjectField(TEXT("world_lightmass_settings")));
            bool NormalMaps=false;Build->TryGetBoolField(TEXT("normal_maps_for_static_lighting"),NormalMaps);Settings->SetBoolField(TEXT("normal_maps_for_static_lighting"),NormalMaps);
            Settings->SetStringField(TEXT("lightmass_ini_md5"),HashFile(Root/Job/TEXT("Lightmass.ini")));JobSettings.Add(Job,HashText(JsonText(Settings)));
        }
    }
    TArray<FString> Keys;Records.GetKeys(Keys);Keys.Sort();TArray<TSharedPtr<FJsonValue>> Rows;FString Global;
    for(const auto& K:Keys){Rows.Add(MakeShared<FJsonValueObject>(Records[K]));Global+=K+TEXT("|")+Records[K]->GetStringField(TEXT("surface_identity_signature"))+TEXT("\n");}
    TArray<FString> Settings;JobSettings.GenerateValueArray(Settings);Settings.Sort();FString SettingsText;for(const FString& S:Settings)SettingsText+=S+TEXT("\n");
    Index->SetStringField(TEXT("solver_settings_signature"),HashText(SettingsText));Index->SetStringField(TEXT("surface_set_signature"),HashText(Global));Index->SetArrayField(TEXT("mappings"),Rows);Index->SetNumberField(TEXT("mapping_count"),Rows.Num());
    if(Rows.IsEmpty()){Error=TEXT("Empty correspondence index.");return false;}return true;
}
bool CompareCorrespondence(const FJson& A,const FJson& B,FJson& Differences)
{
    Differences=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Changed,Added,Missing,ValidityChanges;
    TMap<FString,FJson> Ref,Now;for(const auto& V:A->GetArrayField(TEXT("mappings")))Ref.Add(V->AsObject()->GetStringField(TEXT("stable_key")),V->AsObject());
    for(const auto& V:B->GetArrayField(TEXT("mappings")))Now.Add(V->AsObject()->GetStringField(TEXT("stable_key")),V->AsObject());
    for(const auto& P:Ref)
    {
        const FJson* Q=Now.Find(P.Key);if(!Q){Missing.Add(MakeShared<FJsonValueString>(P.Key));continue;}
        const FJson Before=P.Value->GetObjectField(TEXT("fingerprint")),After=(*Q)->GetObjectField(TEXT("fingerprint"));
        const bool Integrity=P.Value->GetStringField(TEXT("signature"))==HashText(JsonText(Before))&&(*Q)->GetStringField(TEXT("signature"))==HashText(JsonText(After));
        if(!Integrity||SurfaceFingerprintHash(Before)!=SurfaceFingerprintHash(After))
        {FJson D=MakeShared<FJsonObject>();D->SetStringField(TEXT("key"),P.Key);D->SetBoolField(TEXT("fingerprint_integrity"),Integrity);D->SetObjectField(TEXT("reference"),Before);D->SetObjectField(TEXT("current"),After);Changed.Add(MakeShared<FJsonValueObject>(D));}
        else if(Before->GetStringField(TEXT("valid_mask_md5"))!=After->GetStringField(TEXT("valid_mask_md5")))
        {
            FJson D=MakeShared<FJsonObject>();D->SetStringField(TEXT("key"),P.Key);D->SetStringField(TEXT("component_path"),(*Q)->GetStringField(TEXT("component_path")));
            D->SetStringField(TEXT("reference_mask_md5"),Before->GetStringField(TEXT("valid_mask_md5")));D->SetStringField(TEXT("current_mask_md5"),After->GetStringField(TEXT("valid_mask_md5")));
            ValidityChanges.Add(MakeShared<FJsonValueObject>(D));
        }
    }
    for(const auto& P:Now) if(!Ref.Contains(P.Key)) Added.Add(MakeShared<FJsonValueString>(P.Key));
    const bool Settings=A->GetStringField(TEXT("source_map"))==B->GetStringField(TEXT("source_map"))&&A->GetStringField(TEXT("solver_settings_signature"))==B->GetStringField(TEXT("solver_settings_signature"))&&A->GetStringField(TEXT("quantity"))==B->GetStringField(TEXT("quantity"))&&A->GetNumberField(TEXT("quality"))==B->GetNumberField(TEXT("quality"));
    Differences->SetBoolField(TEXT("scene_and_solver_match"),Settings);Differences->SetArrayField(TEXT("changed"),Changed);Differences->SetArrayField(TEXT("added"),Added);Differences->SetArrayField(TEXT("missing"),Missing);
    Differences->SetArrayField(TEXT("validity_changes"),ValidityChanges);Differences->SetBoolField(TEXT("requires_per_state_valid_mask"),true);
    Differences->SetStringField(TEXT("mask_policy"),TEXT("Validity-only changes do not alter surface identity. Train only mapped interior texels of each state; paired texel comparisons must use mask intersection."));
    const bool OK=Settings&&Changed.IsEmpty()&&Added.IsEmpty()&&Missing.IsEmpty();Differences->SetBoolField(TEXT("compatible"),OK);return OK;
}

bool DescribeValidityChanges(const FString& ReferenceRoot,const FString& CurrentRoot,const FJson& A,const FJson& B,const FJson& Differences,FString& Error)
{
    TMap<FString,FJson> Ref,Now;
    for(const auto& V:A->GetArrayField(TEXT("mappings")))Ref.Add(V->AsObject()->GetStringField(TEXT("stable_key")),V->AsObject());
    for(const auto& V:B->GetArrayField(TEXT("mappings")))Now.Add(V->AsObject()->GetStringField(TEXT("stable_key")),V->AsObject());
    auto LoadMask=[&](const FString& Root,const FJson& Row,TArray<uint8>& Mask)
    {
        const FString Job=Row->GetStringField(TEXT("raw_job")),Id=Row->GetStringField(TEXT("raw_mapping"));TArray<uint8> Bytes;
        if(!SafeRelative(Job)||!SafeRelative(Id)||!FFileHelper::LoadFileToArray(Bytes,*(Root/Job/(Id+TEXT(".giraw"))))||Bytes.Num()<52||FMD5::HashBytes(Bytes.GetData(),Bytes.Num())!=Row->GetStringField(TEXT("raw_md5")))return false;
        const uint32 W=U32(Bytes.GetData()+24),H=U32(Bytes.GetData()+28),Pad=U32(Bytes.GetData()+40);
        const FJson FP=Row->GetObjectField(TEXT("fingerprint"));
        if(W!=FP->GetIntegerField(TEXT("width"))||H!=FP->GetIntegerField(TEXT("height"))||Pad!=FP->GetIntegerField(TEXT("padding"))||W>16384||H>16384||W<=2*Pad||H<=2*Pad||Pad>1||52+uint64(W)*H*65>uint64(Bytes.Num()))return false;
        Mask.SetNumUninitialized(W*H);
        for(uint32 I=0;I<W*H;++I)Mask[I]=(I%W>=Pad&&I%W<W-Pad&&I/W>=Pad&&I/W<H-Pad&&Bytes[52+uint64(I)*65+64])?1:0;
        return FMD5::HashBytes(Mask.GetData(),Mask.Num())==FP->GetStringField(TEXT("valid_mask_md5"));
    };
    int64 TotalChanged=0;
    for(const auto& V:Differences->GetArrayField(TEXT("validity_changes")))
    {
        const FJson D=V->AsObject();const FString Key=D->GetStringField(TEXT("key"));TArray<uint8> Before,After;
        if(!Ref.Contains(Key)||!Now.Contains(Key)||!LoadMask(ReferenceRoot,Ref[Key],Before)||!LoadMask(CurrentRoot,Now[Key],After)||Before.Num()!=After.Num())
        {Error=TEXT("Validity mask/raw-file integrity failed: ")+Key;return false;}
        int64 Common=0,Gained=0,Lost=0;TArray<TSharedPtr<FJsonValue>> Examples;const int W=Now[Key]->GetObjectField(TEXT("fingerprint"))->GetIntegerField(TEXT("width"));
        for(int32 I=0;I<Before.Num();++I)
        {
            Common+=Before[I]&&After[I];Gained+=!Before[I]&&After[I];Lost+=Before[I]&&!After[I];
            if(Before[I]!=After[I]&&Examples.Num()<32)
            {FJson P=MakeShared<FJsonObject>();P->SetNumberField(TEXT("x"),I%W);P->SetNumberField(TEXT("y"),I/W);P->SetNumberField(TEXT("reference"),Before[I]);P->SetNumberField(TEXT("current"),After[I]);Examples.Add(MakeShared<FJsonValueObject>(P));}
        }
        D->SetNumberField(TEXT("reference_valid_texels"),Common+Lost);D->SetNumberField(TEXT("current_valid_texels"),Common+Gained);
        D->SetNumberField(TEXT("intersection_valid_texels"),Common);D->SetNumberField(TEXT("changed_texels"),Gained+Lost);
        D->SetNumberField(TEXT("gained_texels"),Gained);D->SetNumberField(TEXT("lost_texels"),Lost);D->SetArrayField(TEXT("changed_texel_examples"),Examples);TotalChanged+=Gained+Lost;
    }
    Differences->SetNumberField(TEXT("total_changed_validity_texels"),TotalChanged);return true;
}
}
#endif
