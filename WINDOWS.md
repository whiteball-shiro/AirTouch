# Windows setup · 运行说明

Windows 11 x64, Python 3.11. Start in the repository root with PowerShell. Use a fresh checkout. The full suite imports Windows APIs. Qt tests run separately to isolate GUI initialization.

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r desktop.txt
& $py replay.py
& $py -m pytest -q
& $py -m pytest -q tests_qt/test_nav_tree.py
~~~

## Desktop · 桌面版

Download the verified hand model using the [preview instructions](README.md#optional-webcam-preview) before assembling. Choose one camera index.

~~~powershell
& $py prepare.py --camera 0
& $py build/desktop/desktop.py --check
~~~

The check loads dependencies and configuration only. To intentionally start webcam capture, keyboard/mouse hooks and real input, run the following command. Close any existing AirTouch instance first.

~~~powershell
& $py build/desktop/desktop.py --enable-input
~~~

Start in pure gesture mode. Select 手势光标 in the tray for pointer control and 启用双击 for double-click. Esc yields the pointer. Use the tray to pause or quit. A recognized menu swipe may send Alt+S when SAO Utils is running. Avoid sensitive windows during trials. Desktop input is live even if you change a dry-run setting in another config.

先按首页下载模型。prepare.py 将基础代码与日常版差异合并到独立的 build/desktop，拒绝覆盖现有目录。摄像头编号和惯用手可在生成的 config.json 中调整。默认纯手势，托盘选择手势光标后可实际移动鼠标和点击。Esc 停止光标接管，托盘可暂停和退出。请先在空白测试窗口使用。此版本禁用登录自启入口，保留原适配源码。退出后可移除独立构建目录。不要与原安装同时运行。

## Optional menu bridge · 菜单适配

For a fresh build use prepare.py --bridge --camera 0 instead of the plain prepare command. It stages a private loopback endpoint in build/desktop/link.json and a matching QML adapter in build/desktop/qml. Keep both private. Without the flag no listener is configured. Foreground companion apps use local Windows messages.

The adapter expects a compatible SAO Utils 2 host with the original com.gpbeta.theme.sao package, Qt WebSockets and NERvGear. It is provided for developers integrating a separate custom theme. No host installation, original theme replacement or automatic deployment is performed. The Qt test uses a simulated tree only.

正常桌面与配套工具不需要安装 SAO Utils。可选桥接只生成供独立主题集成的适配文件，需要自行准备兼容宿主。不要上传生成的私有配置和 QML。没有测试自动安装或更改原主题。

## Companion apps · 配套程序

Build from PowerShell using the x64 .NET Framework compiler included with the tested Windows system. Outputs go to each source folder’s bin directory.

~~~powershell
./air_demo/build.ps1
./air_tools/build.ps1
~~~

Try air_demo/bin/AirDemo.exe in the foreground with the desktop app in pure gesture mode. Swipe down to cycle, pinch to select and swipe left to go back. AirControl can change volume, control playback and request sleep. AirWindow can focus or close windows. Save work before testing.

AirDemo 适合先测试下挥、捏合、左拨。AirControl 与 AirWindow 会控制真实系统和窗口。请先保存工作。所有工具均可单独编译，媒体工具另需下列依赖。

### AirLive and AirBili

Supply Microsoft.Web.WebView2.Core.dll and Microsoft.Web.WebView2.WinForms.dll for .NET Framework plus x64 WebView2Loader.dll from the [WebView2 SDK](https://www.nuget.org/packages/Microsoft.Web.WebView2) in air_live/bin. Install the matching WebView2 Runtime. Then run ./air_live/build.ps1 and ./air_bili/build.ps1. AirBili can copy those DLLs from air_live/bin.

AirLive also needs compatible x64 libvlc.dll, libvlccore.dll and plugins beside its executable. Its external resolver expects env/Scripts/streamlink.exe under air_live/bin. Put your own HTTPS Bilibili Live or Douyu room shortcuts in air_live/bin/Pages as .url files. Online access depends on third-party page structure, access rules and available streams. No credentials, profiles or subscriptions are provided.

两款媒体工具会联网并可能在本机用户目录的 AirLive 下保存浏览器会话。请勿分享该目录。AirLive 的 Pages 默认留空，需自行添加直播间快捷方式。第三方运行库与个人收藏不随源码发布。五个程序均已在本机编译，未对公开版进行登录、直播播放或完整手势联调。

## Scope of verification

Historical utilities in the root include calibration pads, camera benchmarks, gesture experiments and replay scripts. Some need locally recorded CSV files or a dedicated camera. They are not startup steps. Local test data, login sessions and the original deployment scripts are deliberately absent. The two documented test commands exercise the offline suite. No claim of universal camera support or measured real-world accuracy is made.
