# AirTouch · 双指下划识别

[English](README.md) · [开发复盘](CASE-STUDY.md) · [测试用例](tests/test_state_machine.py)

用普通摄像头还原《刀剑神域》中双指下划呼出菜单的动作。这个版本抽出了决定菜单是否应该打开的识别代码。原个人工程接入了 SAO Utils 2，本仓库只显示事件，不控制桌面，也不包含第三方主题、游戏素材或真人录像。

![三条合成手部轨迹的判定结果](trace.svg)

## 先试一个容易误判的例子

第一只手在画面上方消失，另一只手从下方出现。两帧相减产生了足够大的向下位移，但没有一只手真正完成下划。运行以下命令，观察切换身份前后状态机的变化。需要 Windows 和 Python 3.11。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe replay.py
.\.venv\Scripts\python.exe -m pytest -q
~~~

每组输入共 12 帧，相邻帧间隔 40 毫秒。正常下划在模拟时间 280 毫秒触发一次。将纵向运动反转，或在 240 毫秒处更换手的身份，结果均为零次。这里的时间表示轨迹中的位置，不代表响应延迟。

本地通过 15 项离线测试，包含手型、动作方向、丢帧、换手、连续触发和模拟派发。没有据此推算真人识别率。试用摄像头可按[英文首页](README.md#optional-webcam-preview)中的命令下载官方模型并启动 preview.py。画面仅显示手部骨架，按 Q 或 Esc 退出。已测试加载模型和空画面，未实测独立预览版的真人识别效果。

## 阅读代码

从 [replay.py](replay.py) 开始，把换手时间改到更早的位置，观察状态变化。接着查看 [手型几何](src/gesture.py)、[状态机](src/state_machine.py) 和 [测试](tests/test_state_machine.py)。预览使用 config.json，离线回放使用固定的默认参数。Windows 动作适配器仅用于验证 dry-run，示例不发送热键。

本项目保留为个人工程快照，暂不主动维护。
