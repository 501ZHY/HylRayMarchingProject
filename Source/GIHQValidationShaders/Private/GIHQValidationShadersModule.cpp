#include "Modules/ModuleManager.h"
#include "Misc/Paths.h"
#include "ShaderCore.h"

// Only the shader registration loads early. Game classes keep their normal
// Default loading phase, avoiding premature Blueprint/CDO initialization.
class FGIHQValidationShadersModule : public IModuleInterface
{
    virtual void StartupModule() override
    {
        AddShaderSourceDirectoryMapping(TEXT("/HylGIValidation"),FPaths::Combine(FPaths::ProjectDir(),TEXT("Shaders/GIValidation")));
    }
};
IMPLEMENT_MODULE(FGIHQValidationShadersModule,GIHQValidationShaders);
