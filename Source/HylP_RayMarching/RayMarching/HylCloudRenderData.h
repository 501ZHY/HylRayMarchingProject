#pragma once
#include "CoreMinimal.h"
#include "HylCloudRenderData.generated.h"

USTRUCT(BlueprintType)

struct FHylCloudRenderData
{
	GENERATED_BODY()
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float CloudNoiseTilling = 0.0f;
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float CloudNoiseStrength = 0.0f;
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float CloudNoisePower = 0.0f;
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	UTexture* CloudNoiseTexture = nullptr;
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FLinearColor CloudColor = FLinearColor(1.0f, 1.0f, 1.0f, 1.0f);
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float Steps = 0.0f;
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FVector BoundsMin = FVector(-200.0f);
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FVector BoundsMax = FVector(200.0f);
	
	
};
