#include "GINativeLightInputsCommandlet.h"
#include "GINativeLightFeatures.h"
#include "Misc/Parse.h"
UGINativeLightInputsCommandlet::UGINativeLightInputsCommandlet(){IsClient=false;IsServer=false;IsEditor=true;LogToConsole=true;}
int32 UGINativeLightInputsCommandlet::Main(const FString& Params)
{
#if WITH_EDITOR
    FString Batch,Output,Error;
    if(!FParse::Value(*Params,TEXT("Batch="),Batch)||!FParse::Value(*Params,TEXT("Output="),Output)||!GINativeLightFeatures::ExportBatch(Batch,Output,Error))
    {UE_LOG(LogTemp,Error,TEXT("Native light input export failed: %s"),*Error);return 1;}
    UE_LOG(LogTemp,Display,TEXT("Native light inputs exported: %s"),*Output);return 0;
#else
    return 1;
#endif
}
