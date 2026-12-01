#pragma once
#include "CoreMinimal.h"
#if WITH_EDITOR
#include "RHI.h"

namespace GIGPUHQ
{
GIHQVALIDATIONSHADERS_API bool Available(FString& Error);
GIHQVALIDATIONSHADERS_API FString DeviceDescription();
struct GIHQVALIDATIONSHADERS_API FMapping
{
    FTextureRHIRef Color,Direction,Normals,Atlas;
    FString AtlasId;
    uint32 Width=0,Height=0,Padding=0;
    FVector4f Scale0,Add0,Scale1,Add1,UVScaleBias;
    TArray<FVector3d> FixedNormals;
    bool Upload(const uint8* Samples,int W,int H,int Pad,const TArray<FVector3f>& SurfaceNormals,
        const TArray<uint8>& Platform,int AtlasW,int AtlasH,const FString& NewAtlasId,FString& Error);
    // 33 directions per texel: 32 fixed normals then surface normal; raw/HQ float4 pairs.
    bool ReadBatch(uint32 Start,uint32 Count,TArray<FVector4f>& Output,FString& Error);
};
}
#endif
