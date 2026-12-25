$ErrorActionPreference="Stop"
$out=Join-Path $PSScriptRoot 'bin'
New-Item -ItemType Directory -Force $out | Out-Null
New-Item -ItemType Directory -Force $out | Out-Null
foreach($app in "AirControl","AirWindow"){
 $symbol=if($app -eq "AirWindow"){"WINDOW"}else{"CONTROL"}
 & "$env:windir\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /platform:x64 /codepage:65001 "/define:$symbol" "/out:$out\$app.exe" "$PSScriptRoot\AirPanel.cs" "$PSScriptRoot\..\air_tools\ExitGuard.cs"
 if($LASTEXITCODE){throw 'compile failed'}
}
