#if WITH_EDITOR && WITH_DEV_AUTOMATION_TESTS
#include "GILightingStateManager.h"
#include "GINativeLightFeatures.h"
#include "Dom/JsonObject.h"
#include "Misc/AutomationTest.h"
#include "Tests/AutomationEditorCommon.h"
#include "Engine/World.h"
#include "Engine/PointLight.h"
#include "Engine/SkyLight.h"
#include "Components/LightComponent.h"
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGIFunctionalStateTest,"Hyl.GILighting.FunctionalStates",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FGIFunctionalStateTest::RunTest(const FString&)
{
    UWorld* W=FAutomationEditorCommonUtils::CreateNewMap();
    auto* A=W->SpawnActor<APointLight>();auto* B=W->SpawnActor<APointLight>();W->SpawnActor<ASkyLight>();
    A->GetLightComponent()->SetMobility(EComponentMobility::Stationary);B->GetLightComponent()->SetMobility(EComponentMobility::Stationary);
    A->GetLightComponent()->Intensity=100;B->GetLightComponent()->Intensity=200;
    auto* M=W->SpawnActor<AGILightingStateManager>();M->AddAllLoadedLights();M->TrainingStateCount=64;M->ValidationStateCount=8;M->RandomLights.bLocalLights=true;
    M->GenerateRandomTrainingStates();if(!TestEqual(TEXT("64 random plus dark and 3 isolated"),M->TrainingStates.Num(),68))return false;
    const auto Saved=M->TrainingStates;int32 Validation=0;
    for(int32 I=0;I<68;++I){Validation+=M->TrainingStates[I].bValidation?1:0;if(I>=64)TestFalse(TEXT("Functional always train"),M->TrainingStates[I].bValidation);}
    TestEqual(TEXT("Eight held-out random states remain"),Validation,8);
    for(const auto& L:M->TrainingStates[64].State.Lights){TestEqual(TEXT("Dark emission color"),L.Common.LightColor,FColor::Black);TestTrue(TEXT("Binding remains enabled"),L.Common.bAffectsWorld);}
    for(int32 I=65;I<68;++I){int32 Lit=0;for(const auto& L:M->TrainingStates[I].State.Lights)Lit+=L.Common.LightColor!=FColor::Black?1:0;TestEqual(TEXT("Only one emitter per isolated state"),Lit,1);}
    M->AppendFunctionalTrainingStates();TestEqual(TEXT("Appending twice is idempotent"),M->TrainingStates.Num(),68);
    M->FunctionalStates.bLocalWithEnvironment=true;M->AppendFunctionalTrainingStates();
    TestEqual(TEXT("Two local-in-environment states; environment-only deduplicates sky-only"),M->TrainingStates.Num(),70);
    for(int32 I=68;I<70;++I)
    {
        int32 Lit=0;for(const auto& L:M->TrainingStates[I].State.Lights)Lit+=L.Common.LightColor!=FColor::Black?1:0;
        TestEqual(TEXT("Context retains sky plus one local lamp"),Lit,2);
    }
    TSharedPtr<FJsonObject> Native;FString Error;
    auto Dark=M->TrainingStates[64].State;
    for(auto& L:Dark.Lights)if(L.Kind==EGILightKind::Point)L.Local.IntensityUnits=ELightUnits::EV;
    if(TestTrue(TEXT("Dark EV emitters have native features"),GINativeLightFeatures::FromState(Dark,Native,Error)))
        for(const auto& L:Native->GetArrayField(TEXT("lights")))for(const auto& C:L->AsObject()->GetArrayField(TEXT("indirect_emission_rgb")))TestEqual(TEXT("EV zero alone is not used as off; black emission remains exactly zero"),C->AsNumber(),0.0);
    M->FunctionalStates.bHalfIntensity=true;M->FunctionalStates.bRGBPrimaries=true;M->FunctionalStates.bLeaveOneOut=true;M->FunctionalStates.bReference=true;
    M->AppendFunctionalTrainingStates();TestEqual(TEXT("Optional states added once"),M->TrainingStates.Num(),84);
    for(int32 I=0;I<64;++I){TestEqual(TEXT("Original split preserved"),M->TrainingStates[I].bValidation,Saved[I].bValidation);TestEqual(TEXT("Original state ID preserved"),M->TrainingStates[I].State.StateId,Saved[I].State.StateId);}
    TestEqual(TEXT("Live scene untouched"),A->GetLightComponent()->Intensity,100.f);
    return true;
}
#endif
