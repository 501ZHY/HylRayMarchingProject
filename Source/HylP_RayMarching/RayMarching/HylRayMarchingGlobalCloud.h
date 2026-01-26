// Fill out your copyright notice in the Description page of Project Settings.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "HylRayMarchingGlobalCloud.generated.h"

UCLASS()
class HYLP_RAYMARCHING_API AHylRayMarchingGlobalCloud : public AActor
{
	GENERATED_BODY()

public:
	// Sets default values for this actor's properties
	AHylRayMarchingGlobalCloud();
	
	UPROPERTY(EditAnywhere, Category = "HylCloud")
	UVolumeTexture* NoiseTexture;
	
	UPROPERTY(EditAnywhere, Category = "HylCloud")
	float CloudNoiseTilling;
	
	UPROPERTY(EditAnywhere, Category = "HylCloud")
	float CloudNoiseStrength;
	
	UPROPERTY(EditAnywhere, Category = "HylCloud")
	float CloudNoisePower;
	
	UPROPERTY(EditAnywhere, Category = "HylCloud")
	FLinearColor CloudColor = FLinearColor::White;
    
	UPROPERTY(EditAnywhere, Category = "HylCloud")
	float Steps = 64.0f;
    
	UPROPERTY(EditAnywhere, Category = "HylCloud")
	FVector BoundsMin = FVector(-1000);

	UPROPERTY(EditAnywhere, Category = "HylCloud")
	FVector BoundsMax = FVector(1000);
protected:
	// Called when the game starts or when spawned
	virtual void BeginPlay() override;
	//
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
	virtual bool ShouldTickIfViewportsOnly() const override;
	
#if WITH_EDITOR
	virtual void PostEditChangeProperty(FPropertyChangedEvent& PropertyChangedEvent) override;
#endif
	
	virtual void BeginDestroy() override;

public:
	// Called every frame
	virtual void Tick(float DeltaTime) override;
	
private:
	void PushDataToSubSystem();
};


