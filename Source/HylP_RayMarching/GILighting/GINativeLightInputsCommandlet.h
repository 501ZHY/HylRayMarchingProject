#pragma once
#include "Commandlets/Commandlet.h"
#include "GINativeLightInputsCommandlet.generated.h"
UCLASS()
class UGINativeLightInputsCommandlet : public UCommandlet
{
    GENERATED_BODY()
public:
    UGINativeLightInputsCommandlet();
    virtual int32 Main(const FString& Params)override;
};
