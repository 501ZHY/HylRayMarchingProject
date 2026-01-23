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
        
		if (InData.CloudNoiseTexture && InData.CloudNoiseTexture->GetResource())
		{
			CloudExtension->CloudData.CloudNoiseTexture = InData.CloudNoiseTexture->GetResource()->GetTextureRHI();
		
		}
		else
		{
			CloudExtension->CloudData.CloudNoiseTexture = nullptr;
		}

		CloudExtension->CloudData.CloudColor = (FVector3f)InData.CloudColor;
		CloudExtension->CloudData.Steps = InData.Steps;
		CloudExtension->CloudData.BoundsMin = (FVector3f)InData.BoundsMin;
		CloudExtension->CloudData.BoundsMax = (FVector3f)InData.BoundsMax;
	}
}

void UHylCloudSubSystem::DisableCloud()
{
	if (CloudExtension.IsValid())
	{
		CloudExtension->CloudData.Steps = 0.0f;
	}
}
