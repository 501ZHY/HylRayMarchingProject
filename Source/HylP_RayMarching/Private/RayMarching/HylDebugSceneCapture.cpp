// Fill out your copyright notice in the Description page of Project Settings.


#include "HylDebugSceneCapture.h"

#include "Components/HylCloudComponent.h"
#include "Components/SceneCaptureComponent2D.h"


// Sets default values
AHylDebugSceneCapture::AHylDebugSceneCapture()
{
	// Set this actor to call Tick() every frame.  You can turn this off to improve performance if you don't need it.
	PrimaryActorTick.bCanEverTick = true;
	
	SceneCaptureComponent = CreateDefaultSubobject<USceneCaptureComponent2D>("SceneCaptureComponent");



}

// Called when the game starts or when spawned
void AHylDebugSceneCapture::BeginPlay()
{
	Super::BeginPlay();
	
}

// Called every frame
void AHylDebugSceneCapture::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
}


void AHylDebugSceneCapture::SetupShadowDebugCamera( FVector PlayerWorldPos, FVector LightDir, float ShadowExtentInput, float ShadowDepthInput)
{
	if (!SceneCaptureComponent) return;

	// 跟你 C++ 里矩阵保持完全一致的参数
	float ShadowExtent = ShadowExtentInput; 
	float ShadowDepth  = ShadowDepthInput; 

	FVector CameraPos = PlayerWorldPos - LightDir * (ShadowDepth / 2.0f);
	SceneCaptureComponent->SetWorldLocation(CameraPos);

	// 2. 旋转 (注意引擎组件与矩阵的差异)
	// 我们的 FLookAtMatrix 是看向 Z 轴，但 UE 的 Camera 组件默认看向 X 轴！
	// 所以我们需要构造一个旋转，让 X 轴对准太阳光方向
	FVector UpVector = (FMath::Abs(LightDir.Z) < 0.999f) ? FVector(0, 0, 1) : FVector(1, 0, 0);
	FRotator CameraRot = FRotationMatrix::MakeFromXZ(LightDir, UpVector).Rotator();
	SceneCaptureComponent->SetWorldRotation(CameraRot);

	// 3. 投影设置：正交投影
	SceneCaptureComponent->ProjectionType = ECameraProjectionMode::Orthographic;
	SceneCaptureComponent->OrthoWidth = ShadowExtent; // 视口宽度 20 公里

	// 4. 视距与裁切设置 (极其重要)
	SceneCaptureComponent->bUseCustomProjectionMatrix = false;
	SceneCaptureComponent->MaxViewDistanceOverride = ShadowDepth; // 视野深度 10 公里
    
	// 关闭不需要的功能以看清纯粹的画面
	SceneCaptureComponent->ShowFlags.SetPostProcessing(false);
	SceneCaptureComponent->ShowFlags.SetAtmosphere(false);
	SceneCaptureComponent->ShowFlags.SetFog(false);
}

void AHylDebugSceneCapture::SetupShadowDebugCameraTest( FVector LightDir)
{
	
	if (!SceneCaptureComponent || !SceneCaptureComponent->GetWorld())
	{
		return;
	}

	// 1. 如果光照方向无效，给一个默认垂直向下
	if (LightDir.IsNearlyZero())
	{
		LightDir = FVector(0.0f, 0.0f, -1.0f);
	}
	LightDir.Normalize();

	// 2. 在游戏线程收集所有云组件的包围盒
	FBox CloudBounds(EForceInit::ForceInit);
	for (TObjectIterator<UHylCloudComponent> It; It; ++It)
	{
		// 确保是我们当前世界里的云，并且没有被销毁
		if (It->GetWorld() == SceneCaptureComponent->GetWorld() && !It->IsBeingDestroyed())
		{
			// 【核心修改点】：利用你重写的 CalcBounds，配合 GetComponentTransform() 实时算出正确的物理 Box
			FBoxSphereBounds ComponentBounds = It->CalcBounds(It->GetComponentTransform());
			CloudBounds += ComponentBounds.GetBox(); 
		}
	}

	// 如果场景里没有云，直接跳过
	if (!CloudBounds.IsValid || CloudBounds.GetExtent().IsNearlyZero())
	{
		return;
	}

	// 3. 计算虚拟相机位置和半径（与渲染线程的 FLookAtMatrix 逻辑 100% 一致）
	FVector Center = CloudBounds.GetCenter();
	float Radius = CloudBounds.GetExtent().Size();
	FVector LightPos = Center - LightDir * Radius;

	// 4. 计算相机的 UpVector 防止万向节死锁
	FVector UpVector = FVector::UpVector;
	if (FMath::Abs(FVector::DotProduct(LightDir, UpVector)) > 0.99f)
	{
		UpVector = FVector::ForwardVector;
	}

	// 5. 计算相机旋转
	FRotator CameraRot = FRotationMatrix::MakeFromXZ(LightDir, UpVector).Rotator();

	// 6. 应用参数到 SceneCaptureComponent2D
	SceneCaptureComponent->SetWorldLocationAndRotation(LightPos, CameraRot);
	SceneCaptureComponent->ProjectionType = ECameraProjectionMode::Orthographic;
	SceneCaptureComponent->OrthoWidth = Radius * 2.0f; // 正交宽度即为整个包围盒对角线的长度
}
