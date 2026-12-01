#include "GIRawPlayback.h"
#include "Components/StaticMeshComponent.h"
#include "Components/SceneComponent.h"
#if WITH_EDITOR
#include "Editor.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialExpressionTextureSampleParameter2D.h"
#include "Materials/MaterialExpressionVertexNormalWS.h"
#include "Materials/MaterialExpressionCustom.h"
#include "Materials/MaterialExpressionScalarParameter.h"
#include "MeshDescription.h"
#include "StaticMeshAttributes.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "Misc/ScopedSlowTask.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/FileManager.h"
#include "Engine/World.h"
#include "Misc/AutomationTest.h"
#include "Tests/AutomationEditorCommon.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "ShaderCompiler.h"
#include "RenderingThread.h"
#include "ImageUtils.h"
#include "Serialization/BufferArchive.h"

namespace GIRawPlayback
{
DEFINE_LOG_CATEGORY_STATIC(LogPlayback, Log, All);
bool ReadJson(const FString& Path, TSharedPtr<FJsonObject>& O)
{
    FString S; return FFileHelper::LoadFileToString(S,*Path) && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(S),O) && O.IsValid();
}
bool WriteJson(const FString& Path,const TSharedRef<FJsonObject>& O)
{
    FString S; return FJsonSerializer::Serialize(O,TJsonWriterFactory<>::Create(&S)) && FFileHelper::SaveStringToFile(S,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
uint32 U32(const uint8* P) { uint32 V; FMemory::Memcpy(&V,P,4); return V; }
bool SaveNpy(const FString& Path,const FString& Type,const FString& Shape,const void* Data,int64 Size)
{
    FString Header=FString::Printf(TEXT("{'descr': '%s', 'fortran_order': False, 'shape': (%s), }"),*Type,*Shape);
    while ((10+Header.Len()+1)%64) Header+=TEXT(" ");
    Header+=TEXT("\n");
    FTCHARToUTF8 Utf(*Header);
    TArray<uint8> Bytes;
    const uint8 Magic[]={0x93,'N','U','M','P','Y',1,0};
    Bytes.Append(Magic,8); uint16 Length=Utf.Length(); Bytes.Append((uint8*)&Length,2);
    Bytes.Append((const uint8*)Utf.Get(),Utf.Length()); Bytes.Append((const uint8*)Data,Size);
    if (!FFileHelper::SaveArrayToFile(Bytes,*Path)) return false;
    TArray<uint8> Check;
    return FFileHelper::LoadFileToArray(Check,*Path) && Check==Bytes;
}
bool LoadNpy(const FString& Path,int64 Size,TArray<uint8>& Out)
{
    TArray<uint8> B;
    if(!FFileHelper::LoadFileToArray(B,*Path)||B.Num()<10||B[0]!=0x93||FMemory::Memcmp(B.GetData()+1,"NUMPY",5)||B[6]!=1) return false;
    uint16 H; FMemory::Memcpy(&H,B.GetData()+8,2);
    if(B.Num()!=10+H+Size) return false;
    Out.Append(B.GetData()+10+H,Size); return true;
}
bool Convert(const FString& Root,FString& Destination,FString& Error)
{
    TSharedPtr<FJsonObject> Session,State;
    if(!ReadJson(Root/TEXT("session.json"),Session))
    {Error=TEXT("Cannot read session.json. Archive Directory must point to the raw capture root.");return false;}
    if(!ReadJson(Root/TEXT("state.json"),State))
    {Error=TEXT("Missing or invalid lighting state.json in the raw capture root.");return false;}
    if(Session->GetStringField(TEXT("status"))!=TEXT("complete"))
    {
        bool Paired=false;
        if(Session->TryGetBoolField(TEXT("native_hq_paired"),Paired) && !Paired)
            Error=TEXT("Capture incomplete: native HQ pairing did not finish. Raw mappings may be complete; inspect capture.log for the exact failure. A complete paired capture is required.");
        else Error=TEXT("Capture incomplete or cancelled. Inspect session.json and capture.log.");
        return false;
    }
    Destination=Root+TEXT("_Dataset_")+FGuid::NewGuid().ToString();
    if(!IFileManager::Get().MakeDirectory(*Destination,true)) {Error=TEXT("Cannot create dataset directory.");return false;}
    TSharedRef<FJsonObject> Manifest=MakeShared<FJsonObject>();
    Manifest->SetNumberField(TEXT("version"),1);
    Manifest->SetStringField(TEXT("status"),TEXT("incomplete"));
    Manifest->SetStringField(TEXT("source"),Root);
    Manifest->SetStringField(TEXT("quantity"),TEXT("UE_prequantization_coefficients_NOT_E_over_pi"));
    Manifest->SetStringField(TEXT("channels"),TEXT("C0.rgb,C1.xyz,C2.rgb,C3.xyz,sky_occlusion.xyz,ao"));
    Manifest->SetStringField(TEXT("layout"),TEXT("samples float32[H,W,16], mask uint8[H,W] excludes outer padding, mapped includes padding, triangles float32[T,3,14], elements int32[T]"));
    Manifest->SetStringField(TEXT("reconstruction"),TEXT("max(Ceven.rgb,0)*max(dot(Codd.xyz,normalWS.yzx)+0.282095,0); chroma becomes white below luma 1e-4 as in GetLUVW. No extra pi or receiver albedo."));
    Manifest->SetObjectField(TEXT("capture_state"),State.ToSharedRef());
    WriteJson(Destination/TEXT("dataset.json"),Manifest);
    TArray<TSharedPtr<FJsonValue>> Entries; int64 Valid=0; double Maximum=0;
    FScopedSlowTask Progress( float(Session->GetArrayField(TEXT("jobs")).Num()), FText::FromString(TEXT("Converting raw lightmap data"))); Progress.MakeDialog(true);
    for(const auto& JobValue:Session->GetArrayField(TEXT("jobs")))
    {
        if(Progress.ShouldCancel()){Error=TEXT("Conversion cancelled; dataset remains incomplete.");return false;}
        Progress.EnterProgressFrame();
        const FString Job=JobValue->AsObject()->GetStringField(TEXT("job"));
        FGuid ParsedJob; if(!FGuid::ParseExact(Job,EGuidFormats::Digits,ParsedJob)){Error=TEXT("Invalid job ID");return false;}
        TSharedPtr<FJsonObject> Result;
        if(!ReadJson(Root/Job/TEXT("result.json"),Result)||Result->GetStringField(TEXT("status"))!=TEXT("complete")){Error=TEXT("Incomplete job");return false;}
        const auto& Mappings=Result->GetArrayField(TEXT("mappings"));
        if(Result->GetNumberField(TEXT("expected_mappings"))!=Mappings.Num()){Error=TEXT("Mapping count mismatch");return false;}
        for(const auto& Value:Mappings)
        {
            if(Progress.ShouldCancel()){Error=TEXT("Cancelled");return false;}
            const FString Id=Value->AsString(); FGuid Guid;
            if(!FGuid::ParseExact(Id,EGuidFormats::Digits,Guid)){Error=TEXT("Invalid mapping ID");return false;}
            const FString Stem=Root/Job/Id; TArray<uint8> B; TSharedPtr<FJsonObject> Meta;
            if(!ReadJson(Stem+TEXT(".json"),Meta)||!FFileHelper::LoadFileToArray(B,*(Stem+TEXT(".giraw")))||B.Num()<52||
                Meta->GetNumberField(TEXT("bytes"))!=B.Num()||FMD5::HashBytes(B.GetData(),B.Num())!=Meta->GetStringField(TEXT("md5")))
            {Error=TEXT("Corrupt mapping: ")+Stem;return false;}
            const uint8* P=B.GetData(); const uint32 W=U32(P+24),H=U32(P+28),Pad=U32(P+40),T=U32(P+44);
            if(U32(P)!=0x57415247||U32(P+4)!=1||U32(P+32)!=4||U32(P+36)!=65||W<=2*Pad||H<=2*Pad||Pad>1||
                W>16384||H>16384||52+uint64(W)*H*65+uint64(T)*172!=uint64(B.Num()))
            {Error=TEXT("Unsupported raw header");return false;}
            TArray<float> Samples,Triangles; TArray<int32> Elements; TArray<uint8> Mask,Mapped;
            Samples.SetNumUninitialized(W*H*16); Mask.SetNumZeroed(W*H); Mapped.SetNumZeroed(W*H);
            for(uint32 I=0;I<W*H;++I)
            {
                FMemory::Memcpy(Samples.GetData()+I*16,P+52+I*65,64);
                Mapped[I]=P[52+I*65+64]?1:0;
                Mask[I]=Mapped[I] && I%W>=Pad && I%W<W-Pad && I/W>=Pad && I/W<H-Pad;
                Valid+=Mask[I];
                for(int32 C=0;C<16;++C) if(Mapped[I])
                {
                    const float F=Samples[I*16+C];
                    if(!FMath::IsFinite(F)){Error=TEXT("Nonfinite mapped sample: ")+Stem;return false;}
                    Maximum=FMath::Max(Maximum,double(FMath::Abs(F)));
                }
            }
            Triangles.SetNumUninitialized(T*42);Elements.SetNumUninitialized(T);
            const uint8* G=P+52+W*H*65;
            for(uint32 I=0;I<T;++I)
            {
                FMemory::Memcpy(&Elements[I],G+I*172,4);
                FMemory::Memcpy(Triangles.GetData()+I*42,G+I*172+4,168);
            }
            for(float F:Triangles) if(!FMath::IsFinite(F)){Error=TEXT("Nonfinite geometry");return false;}
            const FString Name=Job+TEXT("_")+Id, Dir=Destination/Name;
            if(!IFileManager::Get().MakeDirectory(*Dir,true)||
                !SaveNpy(Dir/TEXT("samples.npy"),TEXT("<f4"),FString::Printf(TEXT("%u, %u, 16"),H,W),Samples.GetData(),Samples.Num()*4LL)||
                !SaveNpy(Dir/TEXT("mask.npy"),TEXT("|u1"),FString::Printf(TEXT("%u, %u"),H,W),Mask.GetData(),Mask.Num())||
                !SaveNpy(Dir/TEXT("mapped.npy"),TEXT("|u1"),FString::Printf(TEXT("%u, %u"),H,W),Mapped.GetData(),Mapped.Num())||
                !SaveNpy(Dir/TEXT("triangles.npy"),TEXT("<f4"),FString::Printf(TEXT("%u, 3, 14"),T),Triangles.GetData(),Triangles.Num()*4LL)||
                !SaveNpy(Dir/TEXT("elements.npy"),TEXT("<i4"),FString::Printf(TEXT("%u,"),T),Elements.GetData(),Elements.Num()*4LL))
            {Error=TEXT("Dataset write/readback failed");return false;}
            Meta->SetStringField(TEXT("directory"),Name);
            // Hash every array; playback refuses modified files.
            TSharedRef<FJsonObject> Hashes=MakeShared<FJsonObject>();
            for(const TCHAR* File:{TEXT("samples.npy"),TEXT("mask.npy"),TEXT("mapped.npy"),TEXT("triangles.npy"),TEXT("elements.npy")})
                Hashes->SetStringField(File,LexToString(FMD5Hash::HashFile(*(Dir/File))));
            Meta->SetObjectField(TEXT("array_md5"),Hashes);
            Entries.Add(MakeShared<FJsonValueObject>(Meta));
        }
    }
    Manifest->SetArrayField(TEXT("mappings"),Entries); Manifest->SetNumberField(TEXT("valid_texels"),double(Valid));
    Manifest->SetNumberField(TEXT("max_abs_mapped_channel"),Maximum);
    Manifest->SetBoolField(TEXT("all_arrays_bitwise_readback_verified"),true);
    Manifest->SetStringField(TEXT("status"),TEXT("complete"));
    if(!WriteJson(Destination/TEXT("dataset.json"),Manifest)){Error=TEXT("Cannot finish manifest");return false;}
    UE_LOG(LogPlayback,Display,TEXT("Converted %d mappings, %lld valid texels: %s"),Entries.Num(),Valid,*Destination);
    return true;
}
}
#endif
AGIRawPlayback::AGIRawPlayback()
{
    PrimaryActorTick.bCanEverTick=false;
    RootComponent=CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
#if WITH_EDITOR
    bIsEditorOnlyActor=true;
#endif
}
void AGIRawPlayback::ConvertArchive()
{
#if WITH_EDITOR
    FString Error;
    const bool Ok=GIRawPlayback::Convert(ArchiveDirectory,DatasetDirectory,Error);
    Status=Ok?TEXT("Converted and verified: ")+DatasetDirectory:TEXT("ERROR: ")+Error;
#endif
}
void AGIRawPlayback::ClearPlayback()
{
    for(UStaticMeshComponent* C:PlaybackComponents) if(C) C->DestroyComponent();
    PlaybackComponents.Empty();Resources.Empty();TextureResources.Empty();PlaybackMaterials.Empty();CachedGeometryKey.Empty();
}

void AGIRawPlayback::ApplyDisplaySettings()
{
#if WITH_EDITOR
    for(const auto& MID:PlaybackMaterials)if(MID)
    {MID->SetScalarParameterValue(TEXT("PreviewMode"),int32(PreviewMode));MID->SetScalarParameterValue(TEXT("DisplayGain"),FMath::Max(0.f,DisplayGain));MID->SetScalarParameterValue(TEXT("ErrorScale"),FMath::Max(1e-8f,ErrorScale));}
#endif
}

void AGIRawPlayback::BuildPlayback()
{
#if WITH_EDITOR
    using namespace GIRawPlayback;
    TSharedPtr<FJsonObject> Manifest;
    if(!ReadJson(DatasetDirectory/TEXT("dataset.json"),Manifest)||Manifest->GetStringField(TEXT("status"))!=TEXT("complete"))
    {Status=TEXT("ERROR: Convert a complete dataset first.");return;}
    const FString SourceMap=Manifest->GetObjectField(TEXT("capture_state"))->GetObjectField(TEXT("lighting_state"))->GetStringField(TEXT("sourceMap"));
    if(GetWorld()->GetOutermost()->GetName()==SourceMap)
    {Status=TEXT("ERROR: Use an empty diagnostic map, not the source map.");return;}
    FString GeometryKey;
    for(const auto& V:Manifest->GetArrayField(TEXT("mappings")))
    {
        auto M=V->AsObject();GeometryKey+=M->GetObjectField(TEXT("array_md5"))->GetStringField(TEXT("triangles.npy"))+FString::Printf(TEXT("|%d,%d,%d;"),M->GetIntegerField(TEXT("width")),M->GetIntegerField(TEXT("height")),M->GetIntegerField(TEXT("padded_border")));
    }
    const bool Reuse=GeometryKey==CachedGeometryKey&&PlaybackComponents.Num()==Manifest->GetArrayField(TEXT("mappings")).Num()&&PlaybackMaterials.Num()==PlaybackComponents.Num();
    if(!Reuse)ClearPlayback();
    TArray<TObjectPtr<UObject>> PreviousTextures=MoveTemp(TextureResources);
    SetActorTransform(FTransform::Identity);
    UMaterial* Master=nullptr;
    FScopedSlowTask Progress(Manifest->GetArrayField(TEXT("mappings")).Num(),FText::FromString(TEXT("Building raw directional light playback")));Progress.MakeDialog(true);
    int32 Count=0;
    for(const auto& V:Manifest->GetArrayField(TEXT("mappings")))
    {
        if(Progress.ShouldCancel()){ClearPlayback();Status=TEXT("Cancelled");return;}
        Progress.EnterProgressFrame();
        auto M=V->AsObject(); const FString Dir=DatasetDirectory/M->GetStringField(TEXT("directory"));
        const int32 W=M->GetIntegerField(TEXT("width")),H=M->GetIntegerField(TEXT("height")),T=M->GetIntegerField(TEXT("triangle_count")),Pad=M->GetIntegerField(TEXT("padded_border"));
        auto Hashes=M->GetObjectField(TEXT("array_md5"));
        for(const auto& Hash:Hashes->Values) if(LexToString(FMD5Hash::HashFile(*(Dir/Hash.Key)))!=Hash.Value->AsString())
        {ClearPlayback();Status=TEXT("ERROR: Corrupt converted array: ")+Dir/Hash.Key;return;}
        TArray<uint8> S,G,Mask,Prediction,HQ;
        if(!LoadNpy(Dir/TEXT("samples.npy"),int64(W)*H*64,S)||!LoadNpy(Dir/TEXT("triangles.npy"),int64(T)*168,G)||!LoadNpy(Dir/TEXT("mapped.npy"),int64(W)*H,Mask))
        {ClearPlayback();Status=TEXT("ERROR: Array layout mismatch");return;}
        const bool HasPrediction=Hashes->HasField(TEXT("prediction.npy")),HasHQ=Hashes->HasField(TEXT("hq.npy"));
        if((HasPrediction&&!LoadNpy(Dir/TEXT("prediction.npy"),int64(W)*H*24,Prediction))||(HasHQ&&!LoadNpy(Dir/TEXT("hq.npy"),int64(W)*H*28,HQ))||
            ((PreviewMode==EGIOfflinePlaybackMode::Prediction||PreviewMode==EGIOfflinePlaybackMode::Error)&&(!HasPrediction||!HasHQ))||
            ((PreviewMode==EGIOfflinePlaybackMode::NativeHQ||PreviewMode==EGIOfflinePlaybackMode::RawHQError)&&!HasHQ))
        {ClearPlayback();Status=TEXT("ERROR: Prediction/HQ arrays are missing or incompatible.");return;}
        const float* Samples=(const float*)S.GetData(); const float* Geo=(const float*)G.GetData();
        const float* Pred=(const float*)Prediction.GetData();const float* Native=(const float*)HQ.GetData();
        UTexture2D* Tex[6];
        for(int32 K=0;K<6;++K)
        {
            if(K>=2 && (K<4?!HasPrediction:!HasHQ)){Tex[K]=Tex[K%2];continue;}
            // A full prediction replay has six textures per mapping. Keep those
            // objects/bulk allocations across state changes instead of retaining
            // hundreds of MB of obsolete textures until the editor next runs GC.
            Tex[K]=Reuse&&HasPrediction&&HasHQ&&PreviousTextures.Num()==PlaybackComponents.Num()*6
                ?Cast<UTexture2D>(PreviousTextures[Count*6+K]):nullptr;
            if(Tex[K]&&Tex[K]->GetSizeX()==W&&Tex[K]->GetSizeY()==H)
            {
                // Wait for any pending upload before rewriting the same bulk data.
                Tex[K]->ReleaseResource();
            }
            else Tex[K]=UTexture2D::CreateTransient(W,H,PF_A32B32G32R32F);
            Tex[K]->SRGB=false;Tex[K]->Filter=TF_Nearest;Tex[K]->AddressX=TA_Clamp;Tex[K]->AddressY=TA_Clamp;
            auto& Bulk=Tex[K]->GetPlatformData()->Mips[0].BulkData;
            float* Pixels=(float*)Bulk.Lock(LOCK_READ_WRITE);
            for(int32 I=0;I<W*H;++I)
            {
                const int32 Pair=K%2,C=FMath::Clamp(CoefficientPair,0,1)*6+Pair*3;
                for(int32 J=0;J<3;++J)
                {
                    const float Value=K<2?Samples[I*16+C+J]:K<4&&HasPrediction?Pred[I*6+Pair*3+J]:K>=4&&HasHQ?Native[I*7+Pair*3+J]:Samples[I*16+C+J];
                    Pixels[I*4+J]=Mask[I]?Value:0;
                }
                Pixels[I*4+3]=Pair?(K>=4&&HasHQ?Native[I*7+6]:.282095f):Mask[I];
            }
            Bulk.Unlock();Tex[K]->UpdateResource();TextureResources.Add(Tex[K]);
        }
        if(!Master&&!Reuse)
        {
            Master=NewObject<UMaterial>(this,NAME_None,RF_Transient);
            Master->SetShadingModel(MSM_Unlit);Master->TwoSided=true;
            auto* A=NewObject<UMaterialExpressionTextureSampleParameter2D>(Master);
            A->ParameterName=TEXT("ColorCoefficients");A->Texture=Tex[0];A->SamplerType=SAMPLERTYPE_LinearColor;
            auto* B=NewObject<UMaterialExpressionTextureSampleParameter2D>(Master);
            B->ParameterName=TEXT("DirectionCoefficients");B->Texture=Tex[1];B->SamplerType=SAMPLERTYPE_LinearColor;
            auto* N=NewObject<UMaterialExpressionVertexNormalWS>(Master);
            auto* C=NewObject<UMaterialExpressionCustom>(Master);
            C->OutputType=CMOT_Float3;
            C->Code=TEXT("float3 rgb=max(Color,0); float l=dot(rgb,float3(.3,.59,.11)); if(l<1e-4) rgb=l.xxx; return rgb*max(dot(Direction,normalize(Normal).yzx)+0.282095,0);");
            for(auto* E:{(UMaterialExpression*)A,(UMaterialExpression*)B,(UMaterialExpression*)N,(UMaterialExpression*)C}) Master->GetExpressionCollection().AddExpression(E);
            FCustomInput IA;IA.InputName=TEXT("Color");IA.Input.Connect(0,A);C->Inputs.Add(IA);
            FCustomInput IB;IB.InputName=TEXT("Direction");IB.Input.Connect(0,B);C->Inputs.Add(IB);
            FCustomInput NormalInput;NormalInput.InputName=TEXT("Normal");NormalInput.Input.Connect(0,N);C->Inputs.Add(NormalInput);
            const TCHAR* ExtraNames[]={TEXT("PredColor"),TEXT("PredDirection"),TEXT("HQColor"),TEXT("HQDirection")};
            for(int32 K=0;K<4;++K)
            {
                auto* E=NewObject<UMaterialExpressionTextureSampleParameter2D>(Master);E->ParameterName=ExtraNames[K];E->Texture=Tex[K+2];E->SamplerType=SAMPLERTYPE_LinearColor;Master->GetExpressionCollection().AddExpression(E);
                FCustomInput Input;Input.InputName=ExtraNames[K];Input.Input.Connect(0,E);C->Inputs.Add(Input);
                if(K==3){FCustomInput Constant;Constant.InputName=TEXT("HQConstant");Constant.Input.Connect(4,E);C->Inputs.Add(Constant);}
            }
            for(const TCHAR* Name:{TEXT("PreviewMode"),TEXT("DisplayGain"),TEXT("ErrorScale")})
            {
                auto* E=NewObject<UMaterialExpressionScalarParameter>(Master);E->ParameterName=Name;E->DefaultValue=FString(Name)==TEXT("DisplayGain")?1.f:FString(Name)==TEXT("ErrorScale")?.02f:0.f;Master->GetExpressionCollection().AddExpression(E);
                FCustomInput Input;Input.InputName=Name;Input.Input.Connect(0,E);C->Inputs.Add(Input);
            }
            FCustomInput Coverage;Coverage.InputName=TEXT("Coverage");Coverage.Input.Connect(4,A);C->Inputs.Add(Coverage);
            C->Code=TEXT("if(Coverage<0.5)return float3(0,0,0); float3 n=Normal.yzx*rsqrt(max(dot(Normal,Normal),1e-12)); float3 r=max(Color,0); float l=dot(r,float3(.3,.59,.11)); if(l<1e-4)r=l.xxx; r*=max(dot(Direction,n)+.282095,0); float3 p=max(PredColor,0); l=dot(p,float3(.3,.59,.11)); if(l<1e-4)p=l.xxx; p*=max(dot(PredDirection,n)+.282095,0); float3 h=HQColor*max(dot(HQDirection,n)+HQConstant,0); if(PreviewMode>2.5){float3 d=abs((PreviewMode>3.5?h:p)-r);float t=sqrt(saturate(max(d.x,max(d.y,d.z))/max(ErrorScale,1e-8)));return float3(t,max(t-.4,0),0);} if(PreviewMode>1.5)return h*DisplayGain;return (PreviewMode>.5?p:r)*DisplayGain;");
            Master->GetEditorOnlyData()->EmissiveColor.Connect(0,C);Master->PostEditChange();
            Master->ForceRecompileForRendering();Resources.Add(Master);
        }
        UMaterialInstanceDynamic* MID=Reuse?PlaybackMaterials[Count].Get():UMaterialInstanceDynamic::Create(Master,this);
        const TCHAR* TextureNames[]={TEXT("ColorCoefficients"),TEXT("DirectionCoefficients"),TEXT("PredColor"),TEXT("PredDirection"),TEXT("HQColor"),TEXT("HQDirection")};
        for(int32 K=0;K<6;++K)MID->SetTextureParameterValue(TextureNames[K],Tex[K]);
        if(Reuse){++Count;continue;}
        Resources.Add(MID);PlaybackMaterials.Add(MID);
        FMeshDescription Desc; FStaticMeshAttributes Attr(Desc);Attr.Register();
        auto Pos=Attr.GetVertexPositions();auto Norm=Attr.GetVertexInstanceNormals();auto Tang=Attr.GetVertexInstanceTangents();
        auto Sign=Attr.GetVertexInstanceBinormalSigns();auto UV=Attr.GetVertexInstanceUVs();UV.SetNumChannels(1);
        auto Colors=Attr.GetVertexInstanceColors();
        const FPolygonGroupID Group=Desc.CreatePolygonGroup();
        Attr.GetPolygonGroupMaterialSlotNames()[Group]=TEXT("RawLighting");
        for(int32 I=0;I<T;++I)
        {
            TArray<FVertexInstanceID> Corners;
            for(int32 J=0;J<3;++J)
            {
                const float* P=Geo+(I*3+J)*14; FVertexID Vertex=Desc.CreateVertex();
                Pos[Vertex]=FVector3f(P[0],P[1],P[2]);
                const auto VI=Desc.CreateVertexInstance(Vertex);Corners.Add(VI);
                const FVector3f X(P[3],P[4],P[5]),Y(P[6],P[7],P[8]),Z(P[9],P[10],P[11]);
                Norm[VI]=Z;Tang[VI]=X;Sign[VI]=FVector3f::DotProduct(FVector3f::CrossProduct(Z,X),Y)<0?-1.f:1.f;
                UV.Set(VI,0,FVector2f((P[12]*(W-2*Pad)+Pad)/W,(P[13]*(H-2*Pad)+Pad)/H));Colors[VI]=FVector4f(1,1,1,1);
            }
            Desc.CreatePolygon(Group,Corners);
        }
        UStaticMesh* Mesh=NewObject<UStaticMesh>(this,NAME_None,RF_Transient);
        Mesh->GetStaticMaterials().Add(FStaticMaterial(MID,TEXT("RawLighting")));
        UStaticMesh::FBuildMeshDescriptionsParams Params;Params.bFastBuild=true;Params.bBuildSimpleCollision=false;
        if(!Mesh->BuildFromMeshDescriptions({&Desc},Params)){ClearPlayback();Status=TEXT("ERROR: Cannot build diagnostic geometry");return;}
        Resources.Add(Mesh);
        UStaticMeshComponent* Comp=NewObject<UStaticMeshComponent>(this,NAME_None,RF_Transient);
        Comp->SetMobility(EComponentMobility::Movable);Comp->SetStaticMesh(Mesh);Comp->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Comp->SetCastShadow(false);Comp->SetupAttachment(RootComponent);Comp->RegisterComponent();PlaybackComponents.Add(Comp);++Count;
    }
    CachedGeometryKey=GeometryKey;ApplyDisplaySettings();
    Status=FString::Printf(TEXT("Ready: %d mappings, pair %d, geometry %s. Light-only float playback; no albedo/normal maps/direct lights. Nearest sampling; use fixed exposure."),Count,CoefficientPair,Reuse?TEXT("reused"):TEXT("built"));
    UE_LOG(LogPlayback,Display,TEXT("%s"),*Status);
#endif
}
#if WITH_EDITOR && WITH_DEV_AUTOMATION_TESTS
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIRawPlaybackIntegration,"Hyl.GILighting.RawPlaybackIntegration",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIRawPlaybackIntegration::RunTest(const FString&)
{
    FString Input;
    if(!FParse::Value(FCommandLine::Get(),TEXT("GIRawReplayInput="),Input)){AddError(TEXT("Pass -GIRawReplayInput=<capture root>"));return false;}
    UWorld* World=FAutomationEditorCommonUtils::CreateNewMap();
    AGIRawPlayback* Actor=World->SpawnActor<AGIRawPlayback>();Actor->ArchiveDirectory=Input;
    Actor->bIsEditorOnlyActor=false; // Offscreen scene-capture test only.
    Actor->ConvertArchive();if(!TestTrue(TEXT("Lossless conversion"),Actor->Status.StartsWith(TEXT("Converted")))){AddError(Actor->Status);return false;}
    Actor->BuildPlayback();if(!TestTrue(TEXT("Directional geometry playback"),Actor->Status.StartsWith(TEXT("Ready")))){AddError(Actor->Status);return false;}
    TArray<UStaticMeshComponent*> Components;Actor->GetComponents(Components);
    TestTrue(TEXT("Playback meshes exist"),Components.Num()>0);
    GShaderCompilingManager->FinishAllCompilation();
    // Exclude huge sky domes from CAMERA framing only; their data remains intact.
    FBox Bounds(ForceInit); for(auto* Component:Components) if(Component->Bounds.BoxExtent.GetMax()<100000) Bounds+=Component->Bounds.GetBox();
    USceneCaptureComponent2D* Capture=NewObject<USceneCaptureComponent2D>(Actor);
    UTextureRenderTarget2D* Target=NewObject<UTextureRenderTarget2D>(Actor);
    Target->InitCustomFormat(1024,768,PF_FloatRGBA,false);
    Target->UpdateResourceImmediate(true);
    Capture->TextureTarget=Target;Capture->CaptureSource=SCS_SceneColorHDR;
    // Diagnostic actor is editor-only; game-view captures intentionally hide it.
    Capture->ShowFlags.SetGame(false);Capture->ShowFlags.SetEditor(true);
    Capture->bCaptureEveryFrame=false;Capture->bCaptureOnMovement=false;
    Capture->RegisterComponent();
    const FVector Center=Bounds.GetCenter(); const double Radius=Bounds.GetExtent().GetMax();
    UE_LOG(GIRawPlayback::LogPlayback,Display,TEXT("Camera bounds %s radius %f, first mesh bounds %s"),*Center.ToString(),Radius,*Components[0]->Bounds.Origin.ToString());
    Capture->SetWorldLocation(Center+FVector(-.3,-.3,0)*Radius);
    Capture->SetWorldRotation((Center-Capture->GetComponentLocation()).Rotation());
    Capture->CaptureScene();FlushRenderingCommands();
    FBufferArchive Hdr;TestTrue(TEXT("HDR render export"),FImageUtils::ExportRenderTarget2DAsHDR(Target,Hdr));
    FFileHelper::SaveArrayToFile(Hdr,*(Actor->DatasetDirectory/TEXT("playback.hdr")));
    TArray<FLinearColor> Pixels;Target->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Pixels);
    TArray<FColor> Display;int32 Lit=0;
    for(const auto& P:Pixels)
    {
        if(FMath::Max3(P.R,P.G,P.B)>1e-5) ++Lit;
        FLinearColor Color(P.R/(1+FMath::Max(0.f,P.R)),P.G/(1+FMath::Max(0.f,P.G)),P.B/(1+FMath::Max(0.f,P.B)),1);
        Display.Add(Color.ToFColorSRGB());
    }
    TestTrue(TEXT("Rendered nonzero light"),Lit>100);
    UE_LOG(GIRawPlayback::LogPlayback,Display,TEXT("Rendered RGB nonzero pixels %d"),Lit);
    TArray64<uint8> Png;FImageUtils::PNGCompressImageArray(1024,768,Display,Png);
    FFileHelper::SaveArrayToFile(Png,*(Actor->DatasetDirectory/TEXT("playback.png")));
    Capture->CaptureSource=SCS_SceneDepth;
    Capture->CaptureScene();FlushRenderingCommands();
    TArray<FLinearColor> Depth;Target->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Depth);
    float MinDepth=MAX_flt,MaxDepth=0;for(const auto& P:Depth){MinDepth=FMath::Min(MinDepth,P.R);MaxDepth=FMath::Max(MaxDepth,P.R);}
    UE_LOG(GIRawPlayback::LogPlayback,Display,TEXT("Capture depth range %f..%f"),MinDepth,MaxDepth);
    Capture->DestroyComponent();
    return true;
}
#endif
