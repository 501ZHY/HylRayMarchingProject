// Fill out your copyright notice in the Description page of Project Settings.


#include "HylDebugSceneCapture.h"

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


void AHylDebugSceneCapture::SetupShadowDebugCamera( FVector PlayerWorldPos, FVector LightDir)
{
	if (!SceneCaptureComponent) return;

	// 跟你 C++ 里矩阵保持完全一致的参数
	float ShadowExtent = 2000.0f; // 20公里 (对应矩阵的 Width/Height)
	float ShadowDepth  = 1000.0f; // 10公里 (对应矩阵的 ZScale/Offset)

	// 1. 位置：从玩家位置，逆着阳光方向往天上退 5 公里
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