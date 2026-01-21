// Copyright Epic Games, Inc. All Rights Reserved.

#include "HylP_RayMarchingGameMode.h"
#include "HylP_RayMarchingCharacter.h"
#include "UObject/ConstructorHelpers.h"

AHylP_RayMarchingGameMode::AHylP_RayMarchingGameMode()
{
	// set default pawn class to our Blueprinted character
	static ConstructorHelpers::FClassFinder<APawn> PlayerPawnBPClass(TEXT("/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter"));
	if (PlayerPawnBPClass.Class != NULL)
	{
		DefaultPawnClass = PlayerPawnBPClass.Class;
	}
}
