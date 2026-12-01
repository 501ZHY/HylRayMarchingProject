// Copyright Epic Games, Inc. All Rights Reserved.

using UnrealBuildTool;

public class HylP_RayMarching : ModuleRules
{
	public HylP_RayMarching(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", 
			"InputCore", "EnhancedInput", "RenderCore", "Renderer", "RHI" });

		if (Target.bBuildEditor)
		{
			PrivateDependencyModuleNames.AddRange(new string[] { "UnrealEd", "AssetTools", "Json", "JsonUtilities", "MeshDescription", "StaticMeshDescription", "GIHQValidationShaders" });
		}
	}
}
