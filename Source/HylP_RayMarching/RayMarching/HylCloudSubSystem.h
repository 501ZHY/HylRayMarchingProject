// Fill out your copyright notice in the Description page of Project Settings.

#pragma once

#include "CoreMinimal.h"
#include "Subsystems/WorldSubsystem.h"
#include "HylCloudSubSystem.generated.h"

class FHylCloudViewExtension;
struct FHylCloudRenderData;
/**
 * 
 */
UCLASS()
class HYLP_RAYMARCHING_API UHylCloudSubSystem : public UWorldSubsystem
{
	GENERATED_BODY()
	
public:
	virtual void Initialize(FSubsystemCollectionBase& Collection) override;
	virtual void Deinitialize() override;
	
	void SetCloudData(const FHylCloudRenderData& InData);

	void DisableCloud();
	
private:
	TSharedPtr<FHylCloudViewExtension, ESPMode::ThreadSafe> CloudExtension;
	
};
