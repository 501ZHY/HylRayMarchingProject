// Fill out your copyright notice in the Description page of Project Settings.


#include "HylCloudSubSystem.h"
#include "HylCloudRenderData.h"
#include "SceneViewExtension.h"
#include "Runtime/Renderer/FHylCloudViewExtension.h"

void UHylCloudSubSystem::Initialize(FSubsystemCollectionBase& Collection)
{
	Super::Initialize(Collection);
	
	CloudExtension = FSceneViewExtensions::NewExtension<FHylCloudViewExtension>();
}

void UHylCloudSubSystem::Deinitialize()
{
	if (CloudExtension.IsValid())
	{
		CloudExtension.Reset();
		CloudExtension = nullptr;
	}
	Super::Deinitialize();
}

void UHylCloudSubSystem::SetCloudData(const FHylCloudRenderData& InData)
{
	if (CloudExtension.IsValid())
	{
		
		FCloudRenderThreadData RenderThreadData;
        
		if (InData.CloudNoiseTexture && InData.CloudNoiseTexture->GetResource())
		{
			RenderThreadData.CloudNoiseTexture = InData.CloudNoiseTexture->GetResource()->GetTextureRHI();
		
		}
		else
		{
			RenderThreadData.CloudNoiseTexture = nullptr;
		}

		RenderThreadData.CloudColor = (FVector3f)InData.CloudColor;
		RenderThreadData.Steps = InData.Steps;
		RenderThreadData.BoundsMin = (FVector3f)InData.BoundsMin;
		RenderThreadData.BoundsMax = (FVector3f)InData.BoundsMax;
		
		RenderThreadData.CloudNoiseTilling = InData.CloudNoiseTilling;
		RenderThreadData.CloudNoisePower = InData.CloudNoisePower;
		RenderThreadData.CloudNoiseStrength = InData.CloudNoiseStrength;
		
		CloudExtension->UpdateData_GameThread(RenderThreadData);
	}
}

void UHylCloudSubSystem::DisableCloud()
{
	if (CloudExtension.IsValid())
	{
		FCloudRenderThreadData RenderThreadData;
		RenderThreadData.Steps = 0.0f;
		CloudExtension->UpdateData_GameThread(RenderThreadData);
	}
}
