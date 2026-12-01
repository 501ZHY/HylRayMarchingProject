using UnrealBuildTool;

public class GILightingEditor : ModuleRules
{
    public GILightingEditor(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateIncludePaths.Add(System.IO.Path.Combine(ModuleDirectory, "../HylP_RayMarching"));
        PrivateDependencyModuleNames.AddRange(new[] {
            "Core", "CoreUObject", "Engine", "UnrealEd", "Slate", "SlateCore", "InputCore",
            "PropertyEditor", "ToolMenus", "HylP_RayMarching", "Json", "RenderCore", "DesktopPlatform", "WebBrowser"
        });
    }
}
