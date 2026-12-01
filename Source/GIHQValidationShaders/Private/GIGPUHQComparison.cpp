#include "GIGPUHQComparison.h"
#if WITH_EDITOR
#include "GlobalShader.h"
#include "ShaderParameterStruct.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "RHIGPUReadback.h"
#include "RHIStaticStates.h"
#include "RenderingThread.h"
#include "DynamicRHI.h"

class FGIHQComparisonCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FGIHQComparisonCS);
    SHADER_USE_PARAMETER_STRUCT(FGIHQComparisonCS,FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters,)
        SHADER_PARAMETER_TEXTURE(Texture2D,RawColor)
        SHADER_PARAMETER_TEXTURE(Texture2D,RawDirection)
        SHADER_PARAMETER_TEXTURE(Texture2D,SurfaceNormals)
        SHADER_PARAMETER_TEXTURE(Texture2D,NativeHQ)
        SHADER_PARAMETER_SAMPLER(SamplerState,PointClamp)
        SHADER_PARAMETER(FVector4f,Scale0)
        SHADER_PARAMETER(FVector4f,Add0)
        SHADER_PARAMETER(FVector4f,Scale1)
        SHADER_PARAMETER(FVector4f,Add1)
        SHADER_PARAMETER(FVector4f,UVScaleBias)
        SHADER_PARAMETER_ARRAY(FVector4f,FixedNormals,[32])
        SHADER_PARAMETER(uint32,Width)
        SHADER_PARAMETER(uint32,Height)
        SHADER_PARAMETER(uint32,RawPadding)
        SHADER_PARAMETER(uint32,StartTexel)
        SHADER_PARAMETER(uint32,TexelCount)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>,OutputRGB)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& P)
    {return IsFeatureLevelSupported(P.Platform,ERHIFeatureLevel::SM5);}
    static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& P,FShaderCompilerEnvironment& E)
    {
        FGlobalShader::ModifyCompilationEnvironment(P,E);
        E.SetDefine(TEXT("USE_LM_DIRECTIONALITY"),1);
        E.SetDefine(TEXT("SHADINGMODEL_REQUIRES_BACKFACE_LIGHTING"),0);
    }
};
IMPLEMENT_GLOBAL_SHADER(FGIHQComparisonCS,"/HylGIValidation/GIHQComparison.usf","MainCS",SF_Compute);

namespace GIGPUHQ
{
bool Available(FString& Error)
{
    if(!GDynamicRHI || GUsingNullRHI || GMaxRHIFeatureLevel<ERHIFeatureLevel::SM5)
    {Error=TEXT("GPU comparison requires a real SM5+ RHI (not NullRHI).");return false;}
    if(!GetGlobalShaderMap(GMaxRHIFeatureLevel)->HasShader(&FGIHQComparisonCS::GetStaticType(),0))
    {Error=TEXT("GPU validation shader unavailable; restart after compiling the module/shaders.");return false;}
    return true;
}
FString DeviceDescription()
{return FString::Printf(TEXT("%s | %s | %s | feature level %d"),GDynamicRHI?GDynamicRHI->GetName():TEXT("None"),*GRHIAdapterName,*GRHIAdapterUserDriverVersion,int(GMaxRHIFeatureLevel));}

bool FMapping::Upload(const uint8* Samples,int W,int H,int Pad,const TArray<FVector3f>& SurfaceNormals,
    const TArray<uint8>& Platform,int AtlasW,int AtlasH,const FString& NewAtlasId,FString& Error)
{
    if(!Available(Error)) return false;
    Width=W;Height=H;Padding=Pad;
    TArray<FVector4f> C,D,N;C.SetNumUninitialized(W*H);D.SetNumUninitialized(W*H);N.SetNumUninitialized(W*H);
    for(int I=0;I<W*H;++I)
    {
        float F[6];FMemory::Memcpy(F,Samples+int64(I)*65,24);
        C[I]=FVector4f(F[0],F[1],F[2],1);D[I]=FVector4f(F[3],F[4],F[5],1);
        const FVector3f Unit(FVector3d(SurfaceNormals[I]).GetSafeNormal());N[I]=FVector4f(Unit,0);
    }
    ENQUEUE_RENDER_COMMAND(GIHQUpload)([&,this](FRHICommandListImmediate& RHICmdList)
    {
        auto UploadTexture=[&](const TCHAR* Name,int X,int Y,EPixelFormat Format,uint32 Stride,const uint8* Data)
        {
            const auto Desc=FRHITextureCreateDesc::Create2D(Name,X,Y,Format).SetFlags(ETextureCreateFlags::ShaderResource).SetInitialState(ERHIAccess::SRVMask);
            FTextureRHIRef Texture=RHICmdList.CreateTexture(Desc);
            RHICmdList.UpdateTexture2D(Texture,0,FUpdateTextureRegion2D(0,0,0,0,X,Y),Stride,Data);
            return Texture;
        };
        Color=UploadTexture(TEXT("GI.RawColor"),W,H,PF_A32B32G32R32F,W*16,(const uint8*)C.GetData());
        Direction=UploadTexture(TEXT("GI.RawDirection"),W,H,PF_A32B32G32R32F,W*16,(const uint8*)D.GetData());
        Normals=UploadTexture(TEXT("GI.SurfaceNormals"),W,H,PF_A32B32G32R32F,W*16,(const uint8*)N.GetData());
        if(AtlasId!=NewAtlasId){Atlas=UploadTexture(TEXT("GI.NativeHQ"),AtlasW,AtlasH,PF_B8G8R8A8,AtlasW*4,Platform.GetData());AtlasId=NewAtlasId;}
    });
    FlushRenderingCommands();
    if(!Color || !Direction || !Normals || !Atlas){Error=TEXT("GPU texture upload failed.");return false;}
    return true;
}
bool FMapping::ReadBatch(uint32 Start,uint32 Count,TArray<FVector4f>& Output,FString& Error)
{
    if(!Count || Count>2048 || Start+Count>Width*Height || FixedNormals.Num()!=32){Error=TEXT("Invalid GPU batch dimensions/normals.");return false;}
    bool OK=false;
    ENQUEUE_RENDER_COMMAND(GIHQCompare)([&,this](FRHICommandListImmediate& RHICmdList)
    {
        FRDGBuilder Graph(RHICmdList);
        const uint32 Elements=Count*33*2,Bytes=Elements*sizeof(FVector4f);
        FRDGBufferRef Buffer=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(sizeof(FVector4f),Elements),TEXT("GI.CompareRGB"));
        auto* P=Graph.AllocParameters<FGIHQComparisonCS::FParameters>();
        P->RawColor=Color;P->RawDirection=Direction;P->SurfaceNormals=Normals;P->NativeHQ=Atlas;
        P->PointClamp=TStaticSamplerState<SF_Point,AM_Clamp,AM_Clamp,AM_Clamp>::GetRHI();
        P->Scale0=Scale0;P->Add0=Add0;P->Scale1=Scale1;P->Add1=Add1;P->UVScaleBias=UVScaleBias;
        for(int I=0;I<32;++I) P->FixedNormals[I]=FVector4f(FVector3f(FixedNormals[I]),0);
        P->Width=Width;P->Height=Height;P->RawPadding=Padding;P->StartTexel=Start;P->TexelCount=Count;P->OutputRGB=Graph.CreateUAV(Buffer);
        TShaderMapRef<FGIHQComparisonCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel));
        FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("GI HQ validation"),Shader,P,FIntVector(FMath::DivideAndRoundUp(Count*33,128u),1,1));
        FRHIGPUBufferReadback Readback(TEXT("GI.CompareReadback"));AddEnqueueCopyPass(Graph,&Readback,Buffer,Bytes);
        Graph.Execute();
        // Offline validation intentionally waits for each bounded batch; never a runtime renderer path.
        RHICmdList.SubmitAndBlockUntilGPUIdle();
        // DX11's generic IsReady fence is based on advancing render frames,
        // which cannot happen inside this synchronous offline command. The
        // explicit RHI-thread flush and GPU-idle wait above prove completion.
        const void* Data=Readback.Lock(Bytes);
        if(Data){Output.SetNumUninitialized(Elements);FMemory::Memcpy(Output.GetData(),Data,Bytes);OK=true;}
        Readback.Unlock();
    });
    FlushRenderingCommands();
    if(!OK) Error=TEXT("GPU readback did not complete.");
    return OK;
}
}
#endif
