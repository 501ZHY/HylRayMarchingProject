#include "GICPUHQComparison.h"
#include "GILightingStateManager.h"

#if WITH_EDITOR
#include "GIGPUHQComparison.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/ScopedSlowTask.h"
#include "Misc/SecureHash.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformProcess.h"
#include "Engine/Texture.h"
#include "ImageUtils.h"
#include "Lightmass/RawLightmapCapture.h"

namespace GICPUHQ
{
using J = TSharedPtr<FJsonObject>;
static bool Read(const FString& Path, J& Obj)
{
    FString S;
    return FFileHelper::LoadFileToString(S,*Path) && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(S),Obj) && Obj.IsValid();
}
static bool Write(const FString& Path, const J& Obj)
{
    FString S;
    return FJsonSerializer::Serialize(Obj.ToSharedRef(),TJsonWriterFactory<>::Create(&S)) &&
        FFileHelper::SaveStringToFile(S,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
static bool Vec4(const J& Obj,const TCHAR* Key,FVector4d& V)
{
    const TArray<TSharedPtr<FJsonValue>>* A;
    if(!Obj || !Obj->TryGetArrayField(Key,A) || A->Num()!=4) return false;
    for(int I=0;I<4;++I) if(!(*A)[I]->TryGetNumber(V[I]) || !FMath::IsFinite(V[I])) return false;
    return true;
}
static TArray<TSharedPtr<FJsonValue>> Vec(const FVector3d& V)
{
    return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};
}
static uint32 U32(const uint8* P) { uint32 V; FMemory::Memcpy(&V,P,4); return V; }
static float F32(const uint8* P) { float V; FMemory::Memcpy(&V,P,4); return V; }
static FVector3d V3(const uint8* P) { return FVector3d(F32(P),F32(P+4),F32(P+8)); }
static double Luma(const FVector3d& C) { return C.X*.3+C.Y*.59+C.Z*.11; }
static bool Finite(const FVector3d& V) {return FMath::IsFinite(V.X)&&FMath::IsFinite(V.Y)&&FMath::IsFinite(V.Z);}
static double MaxError(const FVector3d& A,const FVector3d& B)
{ const FVector3d D=(A-B).GetAbs(); return FMath::Max3(D.X,D.Y,D.Z); }

struct FDecoded
{
    FVector3d Gain,Direction;
    double Constant=.282095;
    FVector3d Evaluate(const FVector3d& N) const
    {return Gain*FMath::Max(0.,Direction.X*N.Y+Direction.Y*N.Z+Direction.Z*N.X+Constant);}
};
static FDecoded Raw(const uint8* Sample)
{
    FDecoded D;
    D.Gain=V3(Sample).ComponentMax(FVector3d::ZeroVector);
    const double L=Luma(D.Gain);
    if(L<1e-4) D.Gain=FVector3d(L);
    D.Direction=V3(Sample+12);
    return D;
}
static FDecoded HQ(const FVector4d& T0,const FVector4d& T1,const FVector4d& S0,const FVector4d& A0,const FVector4d& S1,const FVector4d& A1)
{
    const double LogL=(T0.W+(T1.W-.5)/255.)*S0.W+A0.W;
    const double L=FMath::Exp2(LogL)-.01858136;
    FDecoded D;
    for(int I=0;I<3;++I)
    {
        D.Gain[I]=(T0[I]*T0[I]*S0[I]+A0[I])*L;
        D.Direction[I]=T1[I]*S1[I]+A1[I];
    }
    D.Constant=T1.W*S1.W+A1.W;
    return D;
}
static FVector4d BGRA(const TArray<uint8>& B,int64 Pixel)
{
    const uint8* P=B.GetData()+Pixel*4;
    return FVector4d(P[2]/255.,P[1]/255.,P[0]/255.,P[3]/255.);
}

// Bounded memory, mergeable quantiles. Positive errors use logarithmic bins;
// JSON names explicitly report upper bounds rather than exact percentiles.
struct FStats
{
    static constexpr int Bins=2048;
    TArray<int64> Histogram;
    int64 Count=0,Zero=0;
    double Abs=0,Sq=0,YAbs=0,YSq=0,YRelative=0,Peak=0;
    int64 BandCount[3]={}; double BandAbs[3]={};
    FStats(){Histogram.SetNumZeroed(Bins);}
    void Add(const FVector3d& Ref,const FVector3d& Value)
    {
        const FVector3d D=(Value-Ref).GetAbs();
        const double E=FMath::Max3(D.X,D.Y,D.Z),Y=Luma(Ref),DY=FMath::Abs(Luma(Value)-Y);
        ++Count;Abs+=D.X+D.Y+D.Z;Sq+=D.SizeSquared();YAbs+=DY;YSq+=DY*DY;
        YRelative+=DY/FMath::Max(FMath::Abs(Y),1e-3);Peak=FMath::Max(Peak,E);
        if(E==0) ++Zero;
        else ++Histogram[FMath::Clamp(int(FMath::FloorToDouble((FMath::LogX(10.,E)+12.)/18.*Bins)),0,Bins-1)];
        const int Band=Y<.01?0:Y<1.?1:2; ++BandCount[Band];BandAbs[Band]+=D.X+D.Y+D.Z;
    }
    void Merge(const FStats& S)
    {
        Count+=S.Count;Zero+=S.Zero;Abs+=S.Abs;Sq+=S.Sq;YAbs+=S.YAbs;YSq+=S.YSq;YRelative+=S.YRelative;Peak=FMath::Max(Peak,S.Peak);
        for(int I=0;I<Bins;++I) Histogram[I]+=S.Histogram[I];
        for(int I=0;I<3;++I){BandCount[I]+=S.BandCount[I];BandAbs[I]+=S.BandAbs[I];}
    }
    double Quantile(double Q) const
    {
        const int64 Target=FMath::CeilToDouble(Count*Q);int64 N=Zero;
        if(N>=Target) return 0;
        for(int I=0;I<Bins;++I){N+=Histogram[I];if(N>=Target) return I==Bins-1?Peak:FMath::Min(Peak,FMath::Pow(10.,-12.+18.*(I+1)/Bins));}
        return Peak;
    }
    J Json() const
    {
        J O=MakeShared<FJsonObject>();O->SetNumberField(TEXT("sample_count"),double(Count));
        if(!Count) return O;
        O->SetNumberField(TEXT("rgb_mae"),Abs/(3*Count));O->SetNumberField(TEXT("rgb_rmse"),FMath::Sqrt(Sq/(3*Count)));
        O->SetNumberField(TEXT("max_channel_error"),Peak);
        O->SetNumberField(TEXT("max_channel_error_p95_upper"),Quantile(.95));O->SetNumberField(TEXT("max_channel_error_p99_upper"),Quantile(.99));
        O->SetNumberField(TEXT("luminance_mae"),YAbs/Count);O->SetNumberField(TEXT("luminance_rmse"),FMath::Sqrt(YSq/Count));
        O->SetNumberField(TEXT("luminance_mean_relative_error_floor_0.001"),YRelative/Count);
        TArray<TSharedPtr<FJsonValue>> Bands;
        for(int I=0;I<3;++I){J B=MakeShared<FJsonObject>();B->SetNumberField(TEXT("count"),double(BandCount[I]));if(BandCount[I]) B->SetNumberField(TEXT("rgb_mae"),BandAbs[I]/(3*BandCount[I]));Bands.Add(MakeShared<FJsonValueObject>(B));}
        O->SetArrayField(TEXT("reference_luminance_bands_lt0.01_lt1_ge1"),Bands);return O;
    }
};
static const TCHAR* PairNames[]={TEXT("raw_vs_source"),TEXT("source_vs_platform"),TEXT("raw_vs_platform")};
static const TCHAR* GPUPairNames[]={TEXT("cpu_raw_vs_gpu_raw"),TEXT("cpu_platform_vs_gpu_hq"),TEXT("gpu_raw_vs_gpu_hq")};
struct FComparisons
{
    FStats Surface[3],Directions[3];
    void Add(const FVector3d RGB[3],bool bSurface)
    {
        FStats* S=bSurface?Surface:Directions;
        S[0].Add(RGB[0],RGB[1]);S[1].Add(RGB[1],RGB[2]);S[2].Add(RGB[0],RGB[2]);
    }
    void Merge(const FComparisons& C){for(int I=0;I<3;++I){Surface[I].Merge(C.Surface[I]);Directions[I].Merge(C.Directions[I]);}}
    J Json(const TCHAR* const* Names=PairNames) const
    {
        J O=MakeShared<FJsonObject>();
        for(int I=0;I<3;++I){J P=MakeShared<FJsonObject>();P->SetObjectField(TEXT("surface"),Surface[I].Json());P->SetObjectField(TEXT("fixed_directions"),Directions[I].Json());O->SetObjectField(Names[I],P);}
        return O;
    }
};
static TArray<FVector3d> Directions()
{
    TArray<FVector3d> N={FVector3d(1,0,0),FVector3d(-1,0,0),FVector3d(0,1,0),FVector3d(0,-1,0),FVector3d(0,0,1),FVector3d(0,0,-1)};
    for(int I=0;I<26;++I){const double Z=1.-2.*(I+.5)/26.,R=FMath::Sqrt(1-Z*Z),Phi=I*2.399963229728653;N.Add(FVector3d(R*FMath::Cos(Phi),R*FMath::Sin(Phi),Z));}
    return N;
}

// Rasterize geometry in raw texel coordinates, not screen space. Shared-edge
// and overlapping hits are excluded from the surface test, never guessed.
static bool Normals(const uint8* G,int T,int W,int H,int Pad,TArray<FVector3f>& Out,TArray<uint8>& Hits)
{
    Out.SetNumZeroed(W*H);Hits.SetNumZeroed(W*H);
    for(int I=0;I<T;++I)
    {
        FVector2d P[3];FVector3d N[3];
        for(int K=0;K<3;++K)
        {
            const uint8* V=G+int64(I)*172+4+K*56;
            for(int C=0;C<14;++C) if(!FMath::IsFinite(F32(V+C*4))) return false;
            P[K]=FVector2d(F32(V+48)*(W-2*Pad)+Pad-.5,F32(V+52)*(H-2*Pad)+Pad-.5);
            N[K]=V3(V+36);
        }
        const FVector2d AB=P[1]-P[0],AC=P[2]-P[0];
        const double Det=AB.X*AC.Y-AB.Y*AC.X;
        if(FMath::Abs(Det)<1e-12) continue;
        const int X0=int(FMath::CeilToDouble(FMath::Clamp(FMath::Min3(P[0].X,P[1].X,P[2].X),double(Pad),double(W-Pad-1))));
        const int X1=int(FMath::FloorToDouble(FMath::Clamp(FMath::Max3(P[0].X,P[1].X,P[2].X),double(Pad),double(W-Pad-1))));
        const int Y0=int(FMath::CeilToDouble(FMath::Clamp(FMath::Min3(P[0].Y,P[1].Y,P[2].Y),double(Pad),double(H-Pad-1))));
        const int Y1=int(FMath::FloorToDouble(FMath::Clamp(FMath::Max3(P[0].Y,P[1].Y,P[2].Y),double(Pad),double(H-Pad-1))));
        for(int Y=Y0;Y<=Y1;++Y) for(int X=X0;X<=X1;++X)
        {
            const FVector2d AP=FVector2d(X,Y)-P[0];
            const double B=(AP.X*AC.Y-AP.Y*AC.X)/Det,C=(AB.X*AP.Y-AB.Y*AP.X)/Det,A=1.-B-C;
            if(FMath::Min3(A,B,C)<-1e-8) continue;
            const int Index=Y*W+X;
            if(Hits[Index] || FMath::Min3(A,B,C)<=1e-7){Hits[Index]=2;continue;}
            const FVector3d Normal=N[0]*A+N[1]*B+N[2]*C;
            if(Normal.SizeSquared()<1e-12){Hits[Index]=2;continue;}
            Hits[Index]=1;Out[Index]=FVector3f(Normal.GetSafeNormal());
        }
    }
    return true;
}
static bool Image(const FString& File,int W,int H,const TArray<float>& Values,const TArray<uint8>& Mask,double Scale,bool Heat)
{
    TArray<FColor> Pixels;Pixels.SetNumUninitialized(W*H);
    for(int I=0;I<Pixels.Num();++I)
    {
        if(!Mask[I]){Pixels[I]=FColor(0,0,0,0);continue;}
        const double V=FMath::Clamp(double(Values[I])/FMath::Max(Scale,1e-12),0.,1.);
        const uint8 C=uint8(FMath::RoundToInt(255*FMath::Sqrt(V)));
        Pixels[I]=Heat?FColor(C,uint8(C*.25),0,255):FColor(C,C,C,255);
    }
    TArray64<uint8> Bytes;FImageUtils::PNGCompressImageArray(W,H,TArrayView64<const FColor>(Pixels.GetData(),Pixels.Num()),Bytes);
    return Bytes.Num()>0 && FFileHelper::SaveArrayToFile(Bytes,*File);
}

struct FAtlas
{
    FString Id;int W=0,H=0;TArray<uint8> Source,Platform;
    bool Load(const FString& Root,const J& M,FString& Error)
    {
        Id.Empty();const FString Dir=Root/TEXT("NativeHQ");
        if(!M || M->GetBoolField(TEXT("srgb")) || M->GetStringField(TEXT("platform_format"))!=TEXT("B8G8R8A8") || M->GetIntegerField(TEXT("source_format"))!=int(TSF_BGRA8))
        {Error=TEXT("CPU comparison supports linear BGRA8 source/platform textures only; compressed or sRGB data requires another decoder.");return false;}
        W=M->GetIntegerField(TEXT("source_width"));H=M->GetIntegerField(TEXT("source_height"));
        const auto& Mips=M->GetArrayField(TEXT("platform_mips"));
        if(W<=0 || H<=0 || W>16384 || H>16384 || H%2 || Mips.IsEmpty()){Error=TEXT("Invalid HQ dimensions/mips.");return false;}
        const J P=Mips[0]->AsObject();
        if(!P || P->GetIntegerField(TEXT("mip"))!=0 || P->GetIntegerField(TEXT("width"))!=W || P->GetIntegerField(TEXT("height"))!=H)
        {Error=TEXT("Source/platform mip0 dimensions differ.");return false;}
        if(!FFileHelper::LoadFileToArray(Source,*(Dir/M->GetStringField(TEXT("source_mip0_file")))) ||
            !FFileHelper::LoadFileToArray(Platform,*(Dir/P->GetStringField(TEXT("file")))) || Source.Num()!=int64(W)*H*4 || Platform.Num()!=Source.Num() ||
            FMD5::HashBytes(Source.GetData(),Source.Num())!=M->GetStringField(TEXT("source_mip0_md5")) ||
            FMD5::HashBytes(Platform.GetData(),Platform.Num())!=P->GetStringField(TEXT("md5")))
        {Error=TEXT("HQ mip0 bytes/hash mismatch.");return false;}
        Id=M->GetStringField(TEXT("id"));return true;
    }
};

bool Run(const FString& Root,const FString& Output,FString& Summary,bool bGPU)
{
    if(bGPU && !GIGPUHQ::Available(Summary)) return false;
    J Manifest,State;
    if(!Read(Root/TEXT("NativeHQ/manifest.json"),Manifest) || !Read(Root/TEXT("state.json"),State))
    {Summary=TEXT("Requires native HQ manifest and state.json.");return false;}
    if(!IFileManager::Get().MakeDirectory(*Output,true)){Summary=TEXT("Cannot create comparison output.");return false;}
    J Report=MakeShared<FJsonObject>();
    Report->SetNumberField(TEXT("schema_version"),1);Report->SetStringField(TEXT("status"),TEXT("running"));
    Report->SetStringField(TEXT("capture_directory"),Root);Report->SetStringField(TEXT("capture_id"),Manifest->GetStringField(TEXT("capture_id")));
    Report->SetStringField(TEXT("native_manifest_md5"),LexToString(FMD5Hash::HashFile(*(Root/TEXT("NativeHQ/manifest.json")))));
    Report->SetStringField(TEXT("state_md5"),LexToString(FMD5Hash::HashFile(*(Root/TEXT("state.json")))));
    Report->SetStringField(TEXT("started_utc"),FDateTime::UtcNow().ToIso8601());
    Report->SetStringField(TEXT("comparison_cpp_md5"),LexToString(FMD5Hash::HashFile(UTF8_TO_TCHAR(__FILE__))));
    Report->SetStringField(TEXT("semantics"),TEXT("CPU float64 evaluation of current UE HQ equations; mip0 integer loads, USE_LM_DIRECTIONALITY=1, no albedo/exposure/direct light or pi conversion. Not a GPU shader equivalence test or physical E/pi certification."));
    Report->SetStringField(TEXT("surface_normals"),TEXT("Normalized barycentric archived world vertex normals at UV texel centers. Edge/overlap/invalid normals excluded. Not Lightmass's subsample-averaged or material normal."));
    Report->SetStringField(TEXT("percentiles"),TEXT("Upper bounds from 2048 log10 bins over [1e-12,1e6]; exact zero tracked separately; at most 2.05% bin width within range. Percentiles measure per-sample maximum absolute RGB channel error."));
    Report->SetStringField(TEXT("accuracy_verdict"),TEXT("unclassified: completion is not an accuracy pass; no arbitrary tolerance applied"));
    Report->SetStringField(TEXT("surface_rgb_file_layout"),TEXT("Little endian float32 [height,width,9]: raw RGB, source RGB, platform RGB. Use surface_mask.u8; invalid entries are zero."));
    Report->SetBoolField(TEXT("gpu_comparison"),bGPU);
    if(bGPU)
    {
        Report->SetStringField(TEXT("semantics"),TEXT("CPU float64 references plus real GPU raw reconstruction and shared native HQ decoding. No albedo/exposure/realtime direct light or pi conversion. Validates mip0 center sampling, not full material rendering, bilinear filtering or physical E/pi semantics."));
        Report->SetStringField(TEXT("gpu_device"),GIGPUHQ::DeviceDescription());
        Report->SetStringField(TEXT("gpu_method"),TEXT("Point-clamp SampleLevel mip0 on uploaded float32 raw textures and linear BGRA8 HQ atlas. Same float32 normal inputs on CPU/GPU. Shared DecodeLightMapHQSamples with native material shader; preserves half declarations, actual precision depends on shader platform. Not full material rendering or bilinear validation."));
        Report->SetStringField(TEXT("shared_hq_shader_md5"),LexToString(FMD5Hash::HashFile(*(FPaths::EngineDir()/TEXT("Shaders/Private/LightmapHQDecode.ush")))));
        Report->SetStringField(TEXT("comparison_shader_md5"),LexToString(FMD5Hash::HashFile(*(FPaths::ProjectDir()/TEXT("Shaders/GIValidation/GIHQComparison.usf")))));
        Report->SetStringField(TEXT("gpu_surface_rgb_layout"),TEXT("Little endian float32 [height,width,6]: GPU raw RGB then GPU HQ RGB; same surface_mask.u8."));
        Report->SetNumberField(TEXT("gpu_batch_max_texels"),2048);
    }
    TArray<TSharedPtr<FJsonValue>> Entries=Manifest->GetArrayField(TEXT("mappings"));
    Entries.Sort([](const auto& A,const auto& B){return A->AsObject()->GetStringField(TEXT("hq_texture"))<B->AsObject()->GetStringField(TEXT("hq_texture"));});
    TMap<FString,J> Textures;for(const auto& V:Manifest->GetArrayField(TEXT("textures"))){J T=V->AsObject();if(T) Textures.Add(T->GetStringField(TEXT("id")),T);}
    auto TestNormals=Directions();if(bGPU) for(auto& N:TestNormals) N=FVector3d(FVector3f(N));
    TArray<TSharedPtr<FJsonValue>> NormalJSON;for(const auto& N:TestNormals)NormalJSON.Add(MakeShared<FJsonValueArray>(Vec(N)));Report->SetArrayField(TEXT("fixed_unit_normals"),NormalJSON);
    TArray<TSharedPtr<FJsonValue>> MappingReports;
    FComparisons Total,GPUTotal;FAtlas Atlas;GIGPUHQ::FMapping GPU;
    int64 ValidTotal=0,SurfaceTotal=0,MissingTotal=0,AmbiguousTotal=0,AlignmentTotal=0;
    double AlignmentPeak=0;
    FString Csv=TEXT("raw_job,raw_mapping,width,height,valid_texels,surface_texels,no_surface_normal,ambiguous_or_edge,uv_alignment_failures,pair,domain,samples,rgb_mae,rgb_rmse,p95_upper,p99_upper,max_error,luminance_mae\n");
    auto Log=[&](const FString& S){return FFileHelper::SaveStringToFile(FDateTime::UtcNow().ToIso8601()+TEXT(" ")+S+TEXT("\n"),*(Output/TEXT("comparison.log")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,&IFileManager::Get(),FILEWRITE_Append);};
    auto Save=[&](const FString& Status)
    {
        Report->SetStringField(TEXT("status"),Status);Report->SetStringField(TEXT("updated_utc"),FDateTime::UtcNow().ToIso8601());
        Report->SetNumberField(TEXT("completed_mappings"),MappingReports.Num());Report->SetNumberField(TEXT("expected_mappings"),Entries.Num());
        Report->SetNumberField(TEXT("valid_texels"),double(ValidTotal));Report->SetNumberField(TEXT("surface_texels"),double(SurfaceTotal));
        Report->SetNumberField(TEXT("missing_surface_normal"),double(MissingTotal));Report->SetNumberField(TEXT("ambiguous_or_edge_normal"),double(AmbiguousTotal));
        Report->SetNumberField(TEXT("uv_alignment_failures"),double(AlignmentTotal));Report->SetNumberField(TEXT("uv_center_residual_max_pixels"),AlignmentPeak);
        Report->SetObjectField(TEXT("metrics"),Total.Json());Report->SetArrayField(TEXT("mappings"),MappingReports);
        if(bGPU) Report->SetObjectField(TEXT("gpu_metrics"),GPUTotal.Json(GPUPairNames));
        return Write(Output/TEXT("report.json"),Report) && FFileHelper::SaveStringToFile(Csv,*(Output/TEXT("mappings.csv")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
    };
    auto Fail=[&](const FString& E){Summary=E;Report->SetStringField(TEXT("error"),E);Save(E==TEXT("Cancelled")?TEXT("cancelled"):TEXT("failed"));Log(E);return false;};
    if(!Save(TEXT("running")) || !Log(bGPU?TEXT("Started GPU HQ comparison"):TEXT("Started CPU HQ comparison"))) return Fail(TEXT("Cannot write report/log."));
    FScopedSlowTask Progress(float(Entries.Num()),FText::FromString(bGPU?TEXT("GPU HQ comparison: bounded readback batches"):TEXT("CPU HQ comparison: mapping batches")));Progress.MakeDialog(true);
    for(const auto& Entry:Entries)
    {
        if(Progress.ShouldCancel()) return Fail(TEXT("Cancelled"));
        const J M=Entry->AsObject();if(!M) return Fail(TEXT("Invalid mapping entry."));
        const FString Job=M->GetStringField(TEXT("raw_job")),Id=M->GetStringField(TEXT("raw_mapping")),Name=Job+TEXT("_")+Id;
        Progress.EnterProgressFrame(1,FText::FromString(FString::Printf(TEXT("%d/%d: %s"),MappingReports.Num()+1,Entries.Num(),*Id)));
        const FString AtlasId=M->GetStringField(TEXT("hq_texture"));FString Error;
        if(Atlas.Id!=AtlasId && !Atlas.Load(Root,Textures.FindRef(AtlasId),Error)) return Fail(Error);
        FVector4d S0,A0,S1,A1,UV;
        if(!Vec4(M,TEXT("scale0"),S0)||!Vec4(M,TEXT("add0"),A0)||!Vec4(M,TEXT("scale1"),S1)||!Vec4(M,TEXT("add1"),A1)||!Vec4(M,TEXT("uv_scale_bias"),UV)) return Fail(TEXT("Missing/nonfinite decode parameters."));
        TArray<uint8> Bytes;
        if(!FFileHelper::LoadFileToArray(Bytes,*(Root/Job/(Id+TEXT(".giraw")))) || Bytes.Num()<52 || FMD5::HashBytes(Bytes.GetData(),Bytes.Num())!=M->GetStringField(TEXT("raw_md5"))) return Fail(TEXT("Raw mapping corrupt: ")+Id);
        const uint8* P=Bytes.GetData();const uint32 W=U32(P+24),H=U32(P+28),Pad=U32(P+40),T=U32(P+44);
        if(U32(P)!=0x57415247 || U32(P+4)!=1 || U32(P+32)!=4 || U32(P+36)!=65 || Pad>1 || W<=2*Pad || H<=2*Pad || W>16384 || H>16384 || 52+uint64(W)*H*65+uint64(T)*172!=uint64(Bytes.Num())) return Fail(TEXT("Invalid raw header: ")+Id);
        TArray<FVector3f> SurfaceNormals;TArray<uint8> Hits;
        if(!Normals(P+52+int64(W)*H*65,T,W,H,Pad,SurfaceNormals,Hits)) return Fail(TEXT("Nonfinite geometry: ")+Id);
        if(bGPU)
        {
            GPU.Scale0=FVector4f(S0);GPU.Add0=FVector4f(A0);GPU.Scale1=FVector4f(S1);GPU.Add1=FVector4f(A1);GPU.UVScaleBias=FVector4f(UV);GPU.FixedNormals=TestNormals;
            if(!GPU.Upload(P+52,W,H,Pad,SurfaceNormals,Atlas.Platform,Atlas.W,Atlas.H,AtlasId,Error)) return Fail(Error);
        }
        FComparisons Metrics;int64 Valid=0,Surface=0,Missing=0,Ambiguous=0,Alignment=0;
        FComparisons GPUMetrics;TArray<FVector4f> GPUReadback;int BatchStart=-1,BatchEnd=-1;
        TArray<float> GPUSurfaceRGB,GPUError[3];double GPUErrorScale[3]={};J GPUWorst[3];
        if(bGPU){GPUSurfaceRGB.SetNumZeroed(int64(W)*H*6);for(int K=0;K<3;++K){GPUError[K].SetNumZeroed(W*H);GPUWorst[K]=MakeShared<FJsonObject>();}}
        TArray<float> SurfaceRGB,RawY,HQY,SurfaceError,DirectionError;
        SurfaceRGB.SetNumZeroed(int64(W)*H*9);RawY.SetNumZeroed(W*H);HQY.SetNumZeroed(W*H);SurfaceError.SetNumZeroed(W*H);DirectionError.SetNumZeroed(W*H);
        TArray<uint8> Mask,DirectionMask;Mask.SetNumZeroed(W*H);DirectionMask.SetNumZeroed(W*H);
        double BrightnessScale=0,SurfaceErrorScale=0,DirectionErrorScale=0;
        double Worst=-1;J WorstRecord=MakeShared<FJsonObject>();
        for(uint32 Y=Pad;Y<H-Pad;++Y)
        {
            if((Y%32)==0 && Progress.ShouldCancel()) return Fail(TEXT("Cancelled"));
            for(uint32 X=Pad;X<W-Pad;++X)
            {
                const int I=Y*W+X;const uint8* Sample=P+52+int64(I)*65;if(!Sample[64]) continue;
                ++Valid;
                for(int K=0;K<16;++K) if(!FMath::IsFinite(F32(Sample+4*K))) return Fail(TEXT("Nonfinite raw sample: ")+Id);
                const double U=(X+.5-Pad)/(W-2.*Pad),V=(Y+.5-Pad)/(H-2.*Pad);
                const double PX=(U*UV.X+UV.Z)*Atlas.W-.5,PY=(V*UV.Y+UV.W)*(Atlas.H*.5)-.5;
                if(!FMath::IsFinite(PX)||!FMath::IsFinite(PY)) return Fail(TEXT("Nonfinite UV."));
                const double RX=FMath::RoundToDouble(PX),RY=FMath::RoundToDouble(PY);
                const double Residual=FMath::Max(FMath::Abs(PX-RX),FMath::Abs(PY-RY));AlignmentPeak=FMath::Max(AlignmentPeak,Residual);
                if(Residual>1e-3 || RX<0 || RY<0 || RX>=Atlas.W || RY>=Atlas.H/2){++Alignment;continue;}
                if(bGPU && I>=BatchEnd)
                {
                    BatchStart=(I/2048)*2048;BatchEnd=FMath::Min(BatchStart+2048,int(W*H));
                    if(!GPU.ReadBatch(BatchStart,BatchEnd-BatchStart,GPUReadback,Error)) return Fail(Error);
                }
                const int64 At=int64(RY)*Atlas.W+int64(RX),Below=At+int64(Atlas.W)*(Atlas.H/2);
                const FDecoded Decode[3]={Raw(Sample),HQ(BGRA(Atlas.Source,At),BGRA(Atlas.Source,Below),S0,A0,S1,A1),HQ(BGRA(Atlas.Platform,At),BGRA(Atlas.Platform,Below),S0,A0,S1,A1)};
                for(const auto& D:Decode) if(!Finite(D.Gain)||!Finite(D.Direction)||!FMath::IsFinite(D.Constant)) return Fail(TEXT("Nonfinite decoded value: ")+Id);
                DirectionMask[I]=1;
                bool GPUFinite=true;
                auto Evaluate=[&](const FVector3d& N,bool IsSurface,int NormalIndex)
                {
                    FVector3d RGB[3]={Decode[0].Evaluate(N),Decode[1].Evaluate(N),Decode[2].Evaluate(N)};
                    Metrics.Add(RGB,IsSurface);
                    if(bGPU)
                    {
                        const int Offset=((I-BatchStart)*33+NormalIndex)*2;
                        const FVector3d GR(GPUReadback[Offset].X,GPUReadback[Offset].Y,GPUReadback[Offset].Z),GH(GPUReadback[Offset+1].X,GPUReadback[Offset+1].Y,GPUReadback[Offset+1].Z);
                        if(!Finite(GR)||!Finite(GH)){GPUFinite=false;return;}
                        FStats* Stats=IsSurface?GPUMetrics.Surface:GPUMetrics.Directions;
                        Stats[0].Add(RGB[0],GR);Stats[1].Add(RGB[2],GH);Stats[2].Add(GR,GH);
                        const double EGPU[]={MaxError(RGB[0],GR),MaxError(RGB[2],GH),MaxError(GR,GH)};
                        for(int K=0;K<3;++K)
                        {
                            GPUError[K][I]=FMath::Max(GPUError[K][I],float(EGPU[K]));
                            if(EGPU[K]>GPUErrorScale[K] || !GPUWorst[K]->HasField(TEXT("x")))
                            {
                                GPUErrorScale[K]=FMath::Max(GPUErrorScale[K],EGPU[K]);J Q=GPUWorst[K];
                                Q->SetNumberField(TEXT("x"),X);Q->SetNumberField(TEXT("y"),Y);Q->SetNumberField(TEXT("normal_index"),NormalIndex);Q->SetBoolField(TEXT("surface_normal"),IsSurface);Q->SetArrayField(TEXT("normal"),Vec(N));
                                Q->SetArrayField(TEXT("cpu_raw_rgb"),Vec(RGB[0]));Q->SetArrayField(TEXT("cpu_hq_rgb"),Vec(RGB[2]));Q->SetArrayField(TEXT("gpu_raw_rgb"),Vec(GR));Q->SetArrayField(TEXT("gpu_hq_rgb"),Vec(GH));Q->SetNumberField(TEXT("max_channel_error"),EGPU[K]);
                            }
                        }
                        if(IsSurface) for(int C=0;C<3;++C){GPUSurfaceRGB[I*6+C]=float(GR[C]);GPUSurfaceRGB[I*6+3+C]=float(GH[C]);}
                    }
                    const double E=MaxError(RGB[0],RGB[2]);
                    if(E>Worst)
                    {
                        Worst=E;WorstRecord->SetNumberField(TEXT("x"),X);WorstRecord->SetNumberField(TEXT("y"),Y);WorstRecord->SetBoolField(TEXT("surface_normal"),IsSurface);
                        WorstRecord->SetArrayField(TEXT("normal"),Vec(N));WorstRecord->SetArrayField(TEXT("raw_rgb"),Vec(RGB[0]));WorstRecord->SetArrayField(TEXT("source_rgb"),Vec(RGB[1]));WorstRecord->SetArrayField(TEXT("platform_rgb"),Vec(RGB[2]));WorstRecord->SetNumberField(TEXT("max_channel_error"),E);
                    }
                    if(IsSurface)
                    {
                        for(int K=0;K<3;++K) for(int C=0;C<3;++C) SurfaceRGB[I*9+K*3+C]=float(RGB[K][C]);
                        RawY[I]=float(Luma(RGB[0]));HQY[I]=float(Luma(RGB[2]));SurfaceError[I]=float(E);
                        BrightnessScale=FMath::Max3(BrightnessScale,double(RawY[I]),double(HQY[I]));SurfaceErrorScale=FMath::Max(SurfaceErrorScale,E);
                    }
                    else DirectionError[I]=FMath::Max(DirectionError[I],float(E));
                };
                for(int NI=0;NI<TestNormals.Num();++NI) Evaluate(TestNormals[NI],false,NI);
                DirectionErrorScale=FMath::Max(DirectionErrorScale,double(DirectionError[I]));
                if(Hits[I]==1){Mask[I]=1;++Surface;const FVector3d N=FVector3d(SurfaceNormals[I]).GetSafeNormal();Evaluate(bGPU?FVector3d(FVector3f(N)):N,true,32);}
                else if(Hits[I]==2) ++Ambiguous;else ++Missing;
                if(!GPUFinite) return Fail(TEXT("Nonfinite GPU output: ")+Id);
            }
        }
        ValidTotal+=Valid;SurfaceTotal+=Surface;MissingTotal+=Missing;AmbiguousTotal+=Ambiguous;AlignmentTotal+=Alignment;Total.Merge(Metrics);
        if(bGPU) GPUTotal.Merge(GPUMetrics);
        const FString Dir=Output/Name;IFileManager::Get().MakeDirectory(*Dir,true);
        J R=MakeShared<FJsonObject>();R->SetStringField(TEXT("raw_job"),Job);R->SetStringField(TEXT("raw_mapping"),Id);R->SetStringField(TEXT("component_path"),M->GetStringField(TEXT("component_path")));R->SetStringField(TEXT("directory"),Name);
        R->SetNumberField(TEXT("width"),W);R->SetNumberField(TEXT("height"),H);R->SetNumberField(TEXT("valid_texels"),double(Valid));R->SetNumberField(TEXT("surface_texels"),double(Surface));R->SetNumberField(TEXT("no_surface_normal"),double(Missing));R->SetNumberField(TEXT("ambiguous_or_edge"),double(Ambiguous));R->SetNumberField(TEXT("uv_alignment_failures"),double(Alignment));
        R->SetObjectField(TEXT("metrics"),Metrics.Json());R->SetObjectField(TEXT("worst_raw_vs_platform"),WorstRecord);
        R->SetNumberField(TEXT("brightness_png_scale"),BrightnessScale);R->SetNumberField(TEXT("surface_error_png_scale"),SurfaceErrorScale);R->SetNumberField(TEXT("direction_error_png_scale"),DirectionErrorScale);
        R->SetStringField(TEXT("png_encoding"),TEXT("sqrt(max(value,0)/scale)*255; raw/hq brightness share a scale; error scales are per-mapping; alpha=0 means excluded. Display only, never used for metrics."));
        if(bGPU)
        {
            R->SetObjectField(TEXT("gpu_metrics"),GPUMetrics.Json(GPUPairNames));
            J WorstGPU=MakeShared<FJsonObject>(),Scales=MakeShared<FJsonObject>();
            for(int K=0;K<3;++K)
            {
                WorstGPU->SetObjectField(GPUPairNames[K],GPUWorst[K]);Scales->SetNumberField(GPUPairNames[K],GPUErrorScale[K]);
                if(!Image(Dir/(FString(GPUPairNames[K])+TEXT(".png")),W,H,GPUError[K],DirectionMask,GPUErrorScale[K],true)) return Fail(TEXT("Cannot save GPU error image."));
            }
            R->SetObjectField(TEXT("gpu_worst_samples"),WorstGPU);R->SetObjectField(TEXT("gpu_error_png_scales"),Scales);
            R->SetStringField(TEXT("gpu_error_png_domain"),TEXT("Maximum channel error over 32 fixed normals plus surface normal where available, per texel."));
            if(!FFileHelper::SaveArrayToFile(TArrayView64<const uint8>((const uint8*)GPUSurfaceRGB.GetData(),GPUSurfaceRGB.Num()*4LL),*(Dir/TEXT("gpu_surface_rgb.f32")))) return Fail(TEXT("Cannot save GPU surface floats."));
        }
        if(!FFileHelper::SaveArrayToFile(TArrayView64<const uint8>((const uint8*)SurfaceRGB.GetData(),SurfaceRGB.Num()*4LL),*(Dir/TEXT("surface_rgb.f32"))) ||
           !FFileHelper::SaveArrayToFile(Mask,*(Dir/TEXT("surface_mask.u8"))) || !FFileHelper::SaveArrayToFile(DirectionMask,*(Dir/TEXT("direction_mask.u8"))) ||
           !Image(Dir/TEXT("raw_luminance.png"),W,H,RawY,Mask,BrightnessScale,false) || !Image(Dir/TEXT("hq_luminance.png"),W,H,HQY,Mask,BrightnessScale,false) ||
           !Image(Dir/TEXT("surface_error.png"),W,H,SurfaceError,Mask,SurfaceErrorScale,true) || !Image(Dir/TEXT("direction_error.png"),W,H,DirectionError,DirectionMask,DirectionErrorScale,true) || !Write(Dir/TEXT("mapping.json"),R)) return Fail(TEXT("Cannot write mapping outputs: ")+Id);
        MappingReports.Add(MakeShared<FJsonValueObject>(R));
        for(int Mode=0;Mode<(bGPU?2:1);++Mode) for(int Pair=0;Pair<3;++Pair) for(int Domain=0;Domain<2;++Domain)
        {
            const FComparisons& Selected=Mode?GPUMetrics:Metrics;
            const FStats& S=Domain?Selected.Directions[Pair]:Selected.Surface[Pair];const double N=FMath::Max(1.,double(S.Count));
            Csv+=FString::Printf(TEXT("%s,%s,%u,%u,%lld,%lld,%lld,%lld,%lld,%s,%s,%lld,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n"),*Job,*Id,W,H,Valid,Surface,Missing,Ambiguous,Alignment,Mode?GPUPairNames[Pair]:PairNames[Pair],Domain?TEXT("fixed_directions"):TEXT("surface"),S.Count,S.Abs/(3*N),FMath::Sqrt(S.Sq/(3*N)),S.Quantile(.95),S.Quantile(.99),S.Peak,S.YAbs/N);
        }
        if(!Log(FString::Printf(TEXT("%d/%d %s: valid=%lld surface=%lld UV failures=%lld"),MappingReports.Num(),Entries.Num(),*Id,Valid,Surface,Alignment))) return Fail(TEXT("Cannot append progress log."));
        if((MappingReports.Num()%16)==0 && !Save(TEXT("running"))) return Fail(TEXT("Cannot save progress report."));
    }
    if(AlignmentTotal) return Fail(TEXT("UV alignment failures; mismatched texels were excluded. Inspect report before using numerical metrics."));
    if(!ValidTotal || !Total.Directions[2].Count) return Fail(TEXT("No valid aligned texels."));
    if(!Save(TEXT("complete"))) return Fail(TEXT("Cannot save final report."));
    Summary=FString::Printf(TEXT("Completed: %d mappings, %lld valid texels, %lld surface normals. Raw/platform surface RGB MAE %.6g, RMSE %.6g. Review metrics; completion is not an accuracy pass."),MappingReports.Num(),ValidTotal,SurfaceTotal,Total.Surface[2].Abs/FMath::Max(1.,3.*SurfaceTotal),FMath::Sqrt(Total.Surface[2].Sq/FMath::Max(1.,3.*SurfaceTotal)));
    if(bGPU) Summary+=FString::Printf(TEXT(" CPU/GPU raw MAE %.6g, CPU/GPU HQ MAE %.6g."),GPUTotal.Surface[0].Abs/FMath::Max(1.,3.*SurfaceTotal),GPUTotal.Surface[1].Abs/FMath::Max(1.,3.*SurfaceTotal));
    Log(Summary);return true;
}

bool TestMath(FString& Error)
{
    // Synthetic nonuniform channels, residual alpha and .yzx ordering make the
    // test sensitive to common decoder bugs, without using archived UE outputs.
    const FVector4d T0(.2,.4,.6,.7),T1(.1,.3,.8,.9),S0(2,3,4,5),A0(.01,.02,.03,-2),S1(2,3,4,0),A1(-1,-1,-1,.282095);
    const auto D=HQ(T0,T1,S0,A0,S1,A1);
    const double L=FMath::Pow(2.,(.7+.4/255.)*5-2)-.01858136;
    const FVector3d Gain(.09*L,.50*L,1.47*L);
    if(MaxError(D.Gain,Gain)>1e-12 || MaxError(D.Evaluate(FVector3d(1,0,0)),Gain*(2.2+.282095))>1e-12 || !D.Evaluate(FVector3d(0,1,0)).IsNearlyZero(1e-12))
    {Error=TEXT("HQ decode/residual/normal-order regression");return false;}
    FStats S;S.Add(FVector3d(1,2,3),FVector3d(2,4,6));S.Add(FVector3d(1),FVector3d(1));
    if(FMath::Abs(S.Abs-6)>1e-12 || FMath::Abs(S.Sq-14)>1e-12 || S.Quantile(.95)!=3){Error=TEXT("Metric reduction regression");return false;}
    return true;
}
}
#endif

void AGILightingStateManager::RunCPUHQComparison()
{
#if WITH_EDITOR
    FString Error;if(!CheckEditorWorld(Error) || RawLightmapCapture::IsActive())
    {CPUComparisonStatus=TEXT("Failed: ")+(Error.IsEmpty()?TEXT("Wait for capture to finish."):Error);Report(CPUComparisonStatus,false);return;}
    CPUComparisonStatus=TEXT("Checking paired archive");CPUComparisonReportDirectory.Empty();
    const FString Previous=LastRawExportDirectory;
    if(!CPUComparisonDirectory.IsEmpty()) LastRawExportDirectory=FPaths::ConvertRelativePathToFull(CPUComparisonDirectory);
    const FString Root=LastRawExportDirectory;
    if(Root.IsEmpty()){CPUComparisonStatus=TEXT("Failed: specify CPU Comparison Directory or validate latest capture first.");Report(CPUComparisonStatus,false);return;}
    ValidateLastRawExport();LastRawExportDirectory=Previous;
    if(PairingStatus!=TEXT("Verified")){CPUComparisonStatus=TEXT("Failed: ")+PairingDetails;return;}
    CPUComparisonReportDirectory=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GIHQComparisons")/(FPaths::GetCleanFilename(Root)+TEXT("_")+FGuid::NewGuid().ToString()));
    CPUComparisonStatus=TEXT("Comparing");FString Summary;
    const bool Success=GICPUHQ::Run(Root,CPUComparisonReportDirectory,Summary);
    CPUComparisonStatus=(Success?TEXT("Completed - review metrics: "):TEXT("Failed: "))+Summary;Report(CPUComparisonStatus,Success);
    if(Success&&bArchiveComparisonBaselines)
    {FString BaselineError;if(!PublishComparisonBaseline(CPUComparisonReportDirectory,BaselineError))Report(TEXT("Comparison completed, but baseline archive failed: ")+BaselineError,false);}
#endif
}
void AGILightingStateManager::OpenCPUHQReportFolder()
{
#if WITH_EDITOR
    if(IFileManager::Get().DirectoryExists(*CPUComparisonReportDirectory)) FPlatformProcess::ExploreFolder(*CPUComparisonReportDirectory);
#endif
}

void AGILightingStateManager::RunGPUHQComparison()
{
#if WITH_EDITOR
    FString Error;
    if(!CheckEditorWorld(Error) || RawLightmapCapture::IsActive() || !GIGPUHQ::Available(Error))
    {GPUComparisonStatus=TEXT("Failed: ")+(Error.IsEmpty()?TEXT("Wait for capture to finish."):Error);Report(GPUComparisonStatus,false);return;}
    GPUComparisonStatus=TEXT("Checking paired archive");GPUComparisonReportDirectory.Empty();
    const FString Previous=LastRawExportDirectory;
    const FString Input=!GPUComparisonDirectory.IsEmpty()?GPUComparisonDirectory:!CPUComparisonDirectory.IsEmpty()?CPUComparisonDirectory:Previous;
    if(Input.IsEmpty()){GPUComparisonStatus=TEXT("Failed: specify GPU Comparison Directory or validate latest capture first.");Report(GPUComparisonStatus,false);return;}
    LastRawExportDirectory=FPaths::ConvertRelativePathToFull(Input);const FString Root=LastRawExportDirectory;
    ValidateLastRawExport();LastRawExportDirectory=Previous;
    if(PairingStatus!=TEXT("Verified")){GPUComparisonStatus=TEXT("Failed: ")+PairingDetails;return;}
    GPUComparisonReportDirectory=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("GIGPUHQComparisons")/(FPaths::GetCleanFilename(Root)+TEXT("_")+FGuid::NewGuid().ToString()));
    GPUComparisonStatus=TEXT("Comparing");FString Summary;
    const bool Success=GICPUHQ::Run(Root,GPUComparisonReportDirectory,Summary,true);
    GPUComparisonStatus=(Success?TEXT("Completed - review metrics: "):TEXT("Failed: "))+Summary;Report(GPUComparisonStatus,Success);
    if(Success&&bArchiveComparisonBaselines)
    {FString BaselineError;if(!PublishComparisonBaseline(GPUComparisonReportDirectory,BaselineError))Report(TEXT("Comparison completed, but baseline archive failed: ")+BaselineError,false);}
#endif
}
void AGILightingStateManager::OpenGPUHQReportFolder()
{
#if WITH_EDITOR
    if(IFileManager::Get().DirectoryExists(*GPUComparisonReportDirectory)) FPlatformProcess::ExploreFolder(*GPUComparisonReportDirectory);
#endif
}
