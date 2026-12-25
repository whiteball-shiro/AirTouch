$ErrorActionPreference='Stop'
$d=Join-Path $PSScriptRoot 'bin'
New-Item -ItemType Directory -Force $d | Out-Null
New-Item -ItemType Directory -Force $d | Out-Null
foreach($file in 'Microsoft.Web.WebView2.Core.dll','Microsoft.Web.WebView2.WinForms.dll','WebView2Loader.dll'){
 if(!(Test-Path "$d\$file")){Copy-Item "$PSScriptRoot\..\air_live\bin\$file" $d}
}
& "$env:windir\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /r:System.Web.Extensions.dll /target:winexe /platform:x64 /codepage:65001 "/out:$d\AirBili.exe" "/r:$d\Microsoft.Web.WebView2.Core.dll" "/r:$d\Microsoft.Web.WebView2.WinForms.dll" "$PSScriptRoot\Related.cs" "$PSScriptRoot\Browse.cs" "$PSScriptRoot\AirBili.cs" "$PSScriptRoot\..\air_tools\ExitGuard.cs"
if($LASTEXITCODE){throw 'build failed'}
