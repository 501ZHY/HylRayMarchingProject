#pragma once
#include "CoreMinimal.h"
#if WITH_EDITOR
#include "Dom/JsonObject.h"
namespace GITrainingArchive
{
using FJson = TSharedPtr<FJsonObject>;
bool Read(const FString& Path,FJson& Object);
bool Write(const FString& Path,const FJson& Object);
FString HashFile(const FString& Path);
// Creates an immutable new baseline version; pins its original capture before copying.
bool PublishBaseline(const FString& ReportDirectory,const FString& BaselineRoot,FString& VersionDirectory,FString& Error);
bool VerifyBaseline(const FString& VersionDirectory,FString& Error);
bool BuildCorrespondence(const FString& Capture,FJson& Index,FString& Error);
bool CompareCorrespondence(const FJson& Reference,const FJson& Candidate,FJson& Differences);
// Checks masks against the immutable raw files and reports exact changed/intersection counts.
bool DescribeValidityChanges(const FString& ReferenceRoot,const FString& CurrentRoot,const FJson& Reference,const FJson& Candidate,const FJson& Differences,FString& Error);
}
#endif
