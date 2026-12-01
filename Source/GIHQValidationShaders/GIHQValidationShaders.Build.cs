using UnrealBuildTool;
public class GIHQValidationShaders : ModuleRules
{
    public GIHQValidationShaders(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "RHI" });
        PrivateDependencyModuleNames.AddRange(new string[] { "CoreUObject", "Engine", "RenderCore" });
    }
}
