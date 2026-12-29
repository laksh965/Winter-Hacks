# Publish web/ (plus the open dataset zip, if present) to the SlipSense Amplify app.
#   .\tools\deploy_site.ps1 -AppId d4moe9fslfe46 -Region ap-southeast-2 -Dataset C:\path\slipsense-dataset.zip
param(
    [Parameter(Mandatory)] [string] $AppId,
    [string] $Region = "ap-southeast-2",
    [string] $Branch = "main",
    [string] $Dataset = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$stage = Join-Path ([IO.Path]::GetTempPath()) "slipsense-site"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory $stage | Out-Null
Copy-Item (Join-Path $root "web\*") $stage -Recurse
if ($Dataset -and (Test-Path $Dataset)) { Copy-Item $Dataset (Join-Path $stage "slipsense-dataset.zip") }
$zip = "$stage.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path "$stage\*" -DestinationPath $zip
$dep = aws amplify create-deployment --app-id $AppId --branch-name $Branch --region $Region --output json | ConvertFrom-Json
curl.exe -s -X PUT -T $zip -H "Content-Type: application/zip" $dep.zipUploadUrl -w "upload %{http_code}`n"
aws amplify start-deployment --app-id $AppId --branch-name $Branch --job-id $dep.jobId --region $Region --query jobSummary.status --output text
Write-Host "https://$Branch.$AppId.amplifyapp.com"
