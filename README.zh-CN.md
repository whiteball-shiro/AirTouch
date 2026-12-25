# AirTouch · Windows 隔空桌面交互

[English](README.md) · [安装与运行](WINDOWS.md) · [AI 开发复盘](CASE-STUDY.md) · [自动化测试](../../actions)

**这个项目主要依靠 AI 编程智能体完成。** 包括 OpenAI Codex 在内的 AI 工具承担了大部分代码实现、调试和测试编写。我提出交互需求，在实际使用中找出误触、跟踪丢失和控制冲突，比较方案并决定如何修改。公开版本的整理也使用了 AI。

我最初只想用两根手指下划，呼出《刀剑神域》风格的菜单。后来出现了更实际的问题。捏合时手指带着光标偏移怎么办？第二次点击前窗口焦点变了怎么办？伸手拿起实体鼠标时，摄像头什么时候应该让出控制权？

## 从真实问题读代码

| 场景 | 对应实现 |
|---|---|
| 隔空移动、捏合和双击 | [坐标映射](src/airtouch/mapper.py) · [捏合状态机](src/airtouch/pinch.py) · [桌面派发](integrated/desktop.py) |
| 实体鼠标接管、Esc 退出光标、Photon 反馈 | [鼠标控制](integrated/overrides/src/airtouch/mouse_action.py) · [反馈光标](integrated/overrides/src/photon.py) |
| 托盘切换、菜单内三指切换、丢失后恢复 | [三指动作](route_c/three_swipe.py) · [恢复保护](route_c/recovery_guard.py) · [手势路由](integrated/menu_nav.py) |
| 手势演示与应用控制 | [AirDemo](air_demo) · [AirControl 和 AirWindow](air_tools) |
| 直播选台、弹幕、视频浏览 | [AirLive](air_live) · [AirBili](air_bili) |
| 排查误触和丢帧 | [丢失诊断](airtouch_loss_diag.py) · [滚动实验](scroll_preview.py) · [双击回放](compare_dclick_rebound.py) |

**归属说明**　多级菜单、原始界面和主题由 SAO Utils 2 提供。AirTouch 实现手势识别、输入仲裁，以及把动作送到已有菜单的适配代码。仓库不包含宿主和第三方主题资源。

项目目前冻结。桌面程序和五个配套工具以源码发布，安装与依赖见[运行说明](WINDOWS.md)。滚动仍是独立实验。321 项 Python 测试与 11 项 Qt 离屏测试验证逻辑和模拟场景，不能代替真人长期使用验证。

## 先试一个容易误判的例子

第一只手在画面上方消失，另一只手从下方出现。两帧相减产生了足够大的向下位移，但没有一只手真正完成下划。运行以下命令，观察切换身份前后状态机的变化。需要 Windows 和 Python 3.11。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe replay.py
.\.venv\Scripts\python.exe -m pytest -q
~~~

每组输入共 12 帧，相邻帧间隔 40 毫秒。正常下划在模拟时间 280 毫秒触发一次。将纵向运动反转，或在 240 毫秒处更换手的身份，结果均为零次。这里的时间表示轨迹中的位置，不代表响应延迟。

双指子集通过 15 项离线测试，包含手型、动作方向、丢帧、换手、连续触发和模拟派发。没有据此推算真人识别率。试用摄像头可按[英文首页](README.md#optional-webcam-preview)中的命令下载官方模型并启动 preview.py。画面仅显示手部骨架，按 Q 或 Esc 退出。已测试加载模型和空画面，未实测独立预览版的真人识别效果。

## 阅读代码

从 [replay.py](replay.py) 开始，把换手时间改到更早的位置，观察状态变化。接着查看 [手型几何](src/gesture.py)、[状态机](src/state_machine.py) 和 [测试](tests/test_state_machine.py)。预览使用 config.json，离线回放使用固定的默认参数。回放与骨架预览不发送热键，桌面程序会发送实际输入。

本项目保留为个人工程快照，暂不主动维护。
