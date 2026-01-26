#include "HylRayMarchingGlobalCloud.h"
#include "Engine/VolumeTexture.h"
#include "HylCloudRenderData.h"
#include "HylCloudSubSystem.h"


AHylRayMarchingGlobalCloud::AHylRayMarchingGlobalCloud()
{
	PrimaryActorTick.bCanEverTick = true;

	Steps = 64.0f;
	CloudColor = FLinearColor::White;
	BoundsMin = FVector(-1000, -1000, -1000);
	BoundsMax = FVector(1000, 1000, 1000);
	CloudNoiseTilling = 1.0f;
	CloudNoisePower = 1.0f;
}
void AHylRayMarchingGlobalCloud::BeginPlay()
{
	Super::BeginPlay();
    
	PushDataToSubSystem();
}

void AHylRayMarchingGlobalCloud::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	Super::EndPlay(EndPlayReason);
	
	if (IsEngineExitRequested() || EndPlayReason == EEndPlayReason::Quit)
	{
		return;
	}

	// 正常销毁时，通知 Subsystem 关闭渲染
	if (UWorld* World = GetWorld())
	{
		if (UHylCloudSubSystem* MySubsystem = World->GetSubsystem<UHylCloudSubSystem>())
		{
			MySubsystem->DisableCloud();
		}
	}
}


bool AHylRayMarchingGlobalCloud::ShouldTickIfViewportsOnly() const
{
	return true;
}


#if WITH_EDITOR
void AHylRayMarchingGlobalCloud::PostEditChangeProperty(FPropertyChangedEvent& PropertyChangedEvent)
{
	Super::PostEditChangeProperty(PropertyChangedEvent);
	
	PushDataToSubSystem();
}

void AHylRayMarchingGlobalCloud::BeginDestroy()
{
	Steps = 0.0f;
	PushDataToSubSystem();
	Super::BeginDestroy();
}
#endif


void AHylRayMarchingGlobalCloud::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
	
	PushDataToSubSystem();
}

void AHylRayMarchingGlobalCloud::PushDataToSubSystem()
{
	UWorld* World = GetWorld();
	if (!World) return;

	// 获取 Subsystem 单例
	UHylCloudSubSystem* MySubsystem = World->GetSubsystem<UHylCloudSubSystem>();
	if (!MySubsystem) return;

	// 准备数据包
	FHylCloudRenderData Data;
	
	Data.CloudNoiseTexture = NoiseTexture;
	
	Data.Steps = Steps;
	Data.CloudColor = CloudColor;

	Data.BoundsMin = BoundsMin;
	Data.BoundsMax = BoundsMax;

	Data.CloudNoiseTilling = CloudNoiseTilling;
	Data.CloudNoisePower = CloudNoisePower;
	Data.CloudNoiseStrength = CloudNoiseStrength;

	MySubsystem->SetCloudData(Data);
}
