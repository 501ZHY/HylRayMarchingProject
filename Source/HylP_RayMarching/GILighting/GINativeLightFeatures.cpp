#include "GINativeLightFeatures.h"
#if WITH_EDITOR
#include "GILightingStateDataAsset.h"
#include "GITrainingArchive.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/PointLightComponent.h"
#include "Components/SpotLightComponent.h"
#include "Components/RectLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "JsonObjectConverter.h"
#include "Misc/EngineVersion.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
namespace GINativeLightFeatures
{
bool FromState(const FGILightingState& State,TSharedPtr<FJsonObject>& Out,FString& Error)
{
    Out=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Rows;
    for(const auto& E:State.Lights)
    {
        ULightComponentBase* Base=nullptr;
        switch(E.Kind)
        {
        case EGILightKind::Directional:Base=NewObject<UDirectionalLightComponent>();break;
        case EGILightKind::Point:Base=NewObject<UPointLightComponent>();break;
        case EGILightKind::Spot:Base=NewObject<USpotLightComponent>();break;
        case EGILightKind::Rect:Base=NewObject<URectLightComponent>();break;
        case EGILightKind::Sky:Base=NewObject<USkyLightComponent>();break;
        default:Error=TEXT("Unsupported light kind");return false;
        }
        // Unregistered transient components: no map, live actor or bake is modified.
        Base->Intensity=E.Common.Intensity;Base->LightColor=E.Common.LightColor;
        if(auto* L=Cast<ULightComponent>(Base))
        {L->Temperature=E.Light.Temperature;L->bUseTemperature=E.Light.bUseTemperature;L->IESTexture=E.Light.IESTexture;L->bUseIESBrightness=E.Light.bUseIESBrightness;L->IESBrightnessScale=E.Light.IESBrightnessScale;}
        if(auto* L=Cast<ULocalLightComponent>(Base)){L->IntensityUnits=E.Local.IntensityUnits;L->AttenuationRadius=E.Local.AttenuationRadius;}
        if(auto* L=Cast<UPointLightComponent>(Base))L->bUseInverseSquaredFalloff=E.Point.bUseInverseSquaredFalloff;
        if(auto* L=Cast<USpotLightComponent>(Base)){L->InnerConeAngle=E.Spot.InnerConeAngle;L->OuterConeAngle=E.Spot.OuterConeAngle;}
        if(auto* L=Cast<URectLightComponent>(Base)){L->SourceWidth=E.Rect.SourceWidth;L->SourceHeight=E.Rect.SourceHeight;}
        FLinearColor Energy=FLinearColor(Base->LightColor)*Base->Intensity;
        if(auto* L=Cast<ULightComponent>(Base))Energy=L->GetColoredLightBrightness();
        Energy*=E.Common.IndirectLightingIntensity*(E.Common.bAffectsWorld?1.f:0.f);
        if(!FMath::IsFinite(Energy.R)||!FMath::IsFinite(Energy.G)||!FMath::IsFinite(Energy.B)||Energy.R<0||Energy.G<0||Energy.B<0)
        {Error=TEXT("Invalid native emitted RGB for ")+E.LightId.ToString();return false;}
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("light_id"),E.LightId.ToString());
        Row->SetArrayField(TEXT("indirect_emission_rgb"),{MakeShared<FJsonValueNumber>(Energy.R),MakeShared<FJsonValueNumber>(Energy.G),MakeShared<FJsonValueNumber>(Energy.B)});
        Rows.Add(MakeShared<FJsonValueObject>(Row));
    }
    Out->SetNumberField(TEXT("schema_version"),1);Out->SetArrayField(TEXT("lights"),Rows);
    Out->SetStringField(TEXT("engine_version"),FEngineVersion::Current().ToString());
    Out->SetStringField(TEXT("semantics"),TEXT("ComputeLightBrightness * linear LightColor * UE temperature * IndirectLightingIntensity * bAffectsWorld. Sky: color/intensity multiplier, not its environment distribution. Emitter-type units retained, NOT irradiance at the receiver."));
    return true;
}
bool ExportBatch(const FString& Batch,const FString& Output,FString& Error)
{
    using namespace GITrainingArchive;FJson Manifest;if(!Read(Batch/TEXT("batch.json"),Manifest)){Error=TEXT("Missing batch.json");return false;}
    TArray<TSharedPtr<FJsonValue>> Rows;
    for(const auto& V:Manifest->GetArrayField(TEXT("states")))
    {
        const auto Record=V->AsObject();const FString Capture=Record->GetStringField(TEXT("capture_directory")),Path=Capture/TEXT("state.json");
        FJson Snapshot;if(!Read(Path,Snapshot)){Error=TEXT("Missing captured state: ")+Path;return false;}
        const TSharedPtr<FJsonObject>* CapturedNative=nullptr;FJson Native;
        if(Snapshot->TryGetObjectField(TEXT("native_light_features"),CapturedNative))Native=*CapturedNative;
        else
        {
            auto Lighting=Snapshot->GetObjectField(TEXT("lighting_state"));
            // Old IES assets were not frozen. Refuse to silently describe today's
            // asset as the historical bake's exact brightness.
            for(const auto& LV:Lighting->GetArrayField(TEXT("lights")))
            {FString IES;LV->AsObject()->GetObjectField(TEXT("light"))->TryGetStringField(TEXT("iESTexture"),IES);if(!IES.IsEmpty()&&IES!=TEXT("None")){Error=TEXT("Historical IES input is not frozen; recapture native inputs with the bake: ")+Path;return false;}}
            FGILightingState State;
            if(!FJsonObjectConverter::JsonObjectToUStruct(Lighting.ToSharedRef(),FGILightingState::StaticStruct(),&State,0,0)||!FromState(State,Native,Error))return false;
        }
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("state_id"),Record->GetStringField(TEXT("state_id")));
        Row->SetStringField(TEXT("capture_id"),Record->GetStringField(TEXT("capture_id")));Row->SetStringField(TEXT("state_md5"),HashFile(Path));
        Row->SetObjectField(TEXT("features"),Native);Rows.Add(MakeShared<FJsonValueObject>(Row));
    }
    auto Result=MakeShared<FJsonObject>();Result->SetNumberField(TEXT("schema_version"),1);Result->SetStringField(TEXT("status"),TEXT("complete"));
    Result->SetStringField(TEXT("batch_md5"),HashFile(Batch/TEXT("batch.json")));Result->SetArrayField(TEXT("states"),Rows);
    IFileManager::Get().MakeDirectory(*FPaths::GetPath(Output),true);
    if(!Write(Output,Result)){Error=TEXT("Cannot write native light features");return false;}return true;
}
}
#endif
