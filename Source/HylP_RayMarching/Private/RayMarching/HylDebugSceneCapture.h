// Fill out your copyright notice in the Description page of Project Settings.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "HylDebugSceneCapture.generated.h"

UCLASS()
class HYLP_RAYMARCHING_API AHylDebugSceneCapture : public AActor
{
	GENERATED_BODY()

public:
	// Sets default values for this actor's properties
	AHylDebugSceneCapture();
	
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	TObjectPtr<USceneCaptureComponent2D> SceneCaptureComponent;
	
	UFUNCTION(BlueprintCallable, Category = "HylCloud Debug")
	void SetupShadowDebugCamera( FVector PlayerWorldPos, FVector LightDir, float ShadowExtentInput, float ShadowDepthInput);
	
	UFUNCTION(BlueprintCallable, Category = "HylCloud Debug")
	void SetupShadowDebugCameraTest( FVector LightDir);


protected:
	// Called when the game starts or when spawned
	virtual void BeginPlay() override;

public:
	// Called every frame
	virtual void Tick(float DeltaTime) override;
};
