# From an anime gesture to a testable input rule

**AI disclosure** — Most implementation and test code was generated with AI coding agents, including Codex. I set the design constraints, exercised the system in real use and guided revisions. The public snapshot was also assembled with AI.

## When physical input takes over

A hand can remain in view while I reach for a physical mouse. The desktop path checks for interruption before sending motion or clicks. A second click also depends on the foreground window and the time elapsed since the first successful dispatch. See [the desktop loop](integrated/desktop.py) and [offline mode tests](tests/test_mode_a.py).

The source tree contains two generations of some detectors. The development tests exercise the base modules. The assembled desktop uses [six overrides](integrated/overrides/src) from the daily build, including separate pinch logic for the menu. A successful import check does not establish that every desktop interaction has been reproduced.

## What I owned

I wanted a natural two-finger swipe to open a desktop menu. I defined the gesture, tried candidate behaviors on my own setup and decided which compromises were acceptable. One example was the ring finger. Requiring it to curl tightly can make the classifier easier to satisfy during a staged demo, but it changes how I actually move. I treated natural hand posture as a requirement and kept it separate from a synthetic test pass.

## Where Codex helped

I used Codex to inspect the recognition path, implement and revise Python code, and turn failure cases into repeatable tests. I supplied the expected behavior and checked the result against what happened on screen. A script can verify a state transition. It cannot tell me whether I had to tense my hand or whether a menu highlight matched my intent.

| Question I asked | Evidence in this extract | What still requires a person |
|---|---|---|
| Can a quick flick start before the ready state? | [Pre-buffer test](tests/test_state_machine.py) replays early movement. | Whether the gesture feels natural at different speeds. |
| Can two hands accidentally form one swipe? | [Replay](replay.py) changes track ID while retaining the path. | Whether the tracker detects real hand changes under occlusion. |
| Can one motion open the menu twice? | The hold and focus-reset tests check the release gate. | Whether cooldown interferes with an intentional second command. |

## A small falsification test

Keep the timestamps, motion and hand shape fixed. Mark a hand swap at frame index 6. At 240 ms both trajectories have moved down by 45 pixels. The uninterrupted one fires at 280 ms. The swapped one enters WAIT_RELEASE at 240 ms without firing. Both eventually show WAIT_RELEASE, so checking the final state alone would miss the difference. Count emitted events as well.

## 下一轮怎样验证

固定机位和光线，分别记录自然下划、伸手拿东西、换手、遮挡后恢复。为每轮动作标注预期事件和实际事件，分开统计漏触发、重复触发和无意触发。比较候选参数时保持测试轨迹不变。最终回到真实桌面核对菜单响应与手感。公开示例没有收集这组真人数据。
