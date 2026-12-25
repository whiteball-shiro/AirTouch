$ErrorActionPreference='Stop'
$out=Join-Path $PSScriptRoot 'bin'
New-Item -ItemType Directory -Force $out | Out-Null
& "$env:windir\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /platform:x64 /codepage:65001 "/out:$out\AirDemo.exe" "$PSScriptRoot\AirDemo.cs" "$PSScriptRoot\..\air_tools\ExitGuard.cs"
if($LASTEXITCODE){throw 'compile failed'}
