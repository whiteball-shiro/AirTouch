$ErrorActionPreference='Stop'
$out=Join-Path $PSScriptRoot 'bin'
New-Item -ItemType Directory -Force $out | Out-Null
& "$env:windir\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /platform:x64 /codepage:65001 "/out:$out\AirLive.exe" "/r:$out\Microsoft.Web.WebView2.Core.dll" "/r:$out\Microsoft.Web.WebView2.WinForms.dll" "$PSScriptRoot\AirLive.cs" "$PSScriptRoot\Comments.cs" "$PSScriptRoot\Douyu.cs" "$PSScriptRoot\..\air_tools\ExitGuard.cs"
if($LASTEXITCODE){throw 'compile failed'}

