"""4-Arm Ring-Finger Ablation Study Engine (Shadow Mode: A / B / C / D).

Runs four completely independent SwipeStateMachines on the EXACT same MediaPipe landmarks
and identical trajectory/motion rules (60-700 ms, 0.70L, <=60% lateral, 150ms Input Buffer):
  - Arm A ('strict'):           Current full dynamic rule (ring 0.70/0.82, aux <= 1.25)
  - Arm B ('relaxed'):          Relaxed ring rule (ring 0.85/0.95, aux <= 1.35), pinky unchanged
  - Arm C ('ignore'):           Ring completely ignored, pinky & spread unchanged
  - Arm D ('veto_straight_3f'): Ring vetoes ONLY clearly straight 3-finger extension, allows semi-bent

Only ONE designated primary arm may dispatch real hotkeys when Live mode is enabled.
Automatically segments physical downward swipe episodes per tagged scenario and aggregates:
  - Action-level pass rate (triggers / episodes)
  - First rejection reason per failed episode
  - Ring-only failure count per arm & scenario
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable
import numpy as np

from .config import GestureConfig, StateMachineConfig
from .state_machine import FrameObservation, StepResult, SwipeStateMachine, TriggerEvent


ABLATION_ARMS: tuple[tuple[str, str, str], ...] = (
    ("A", "strict", "A: 当前完整判定"),
    ("B", "relaxed", "B: 放宽无名指"),
    ("C", "ignore", "C: 完全忽略无名指"),
    ("D", "veto_straight_3f", "D: 仅否决明确三指伸直"),
)

ABLATION_SCENARIOS: tuple[tuple[str, str, str], ...] = (
    ("1", "自然双指下划", "positive"),
    ("2", "快速下划", "positive"),
    ("3", "三指下划", "negative"),
    ("4", "张手下划", "negative"),
    ("5", "剪刀手下划", "negative"),
)


@dataclass
class ArmEpisodeOutcome:
    triggered: bool = False
    first_rejection_reason: str = ""
    ring_only_fail: bool = False
    saw_ring_only_fail: bool = False
    saw_other_fail: bool = False


@dataclass
class ActionEpisodeRecord:
    episode_id: int
    scenario: str
    timestamp_ms: int
    outcomes: dict[str, ArmEpisodeOutcome]


@dataclass
class ScenarioArmStats:
    episodes: int = 0
    passes: int = 0
    ring_only_fails: int = 0
    first_rejections: Counter[str] = field(default_factory=Counter)

    @property
    def pass_rate(self) -> float:
        return (self.passes / self.episodes) if self.episodes > 0 else 0.0


@dataclass
class _HistoryFrame:
    timestamp_ms: int
    point_p: np.ndarray | None
    scale_px: float
    arm_results: dict[str, StepResult]


@dataclass
class _OpenEpisode:
    scenario: str
    open_ms: int
    close_ms: int
    outcomes: dict[str, ArmEpisodeOutcome]


class AblationCoordinator:
    """Runs Arms A/B/C/D in lockstep on identical observations and tracks episode-level stats."""

    EPISODE_LOOKBACK_MS = 280
    EPISODE_COLLECT_MS = 320
    EPISODE_REFRACTORY_MS = 850

    def __init__(
        self,
        gesture_cfg: GestureConfig,
        sm_cfg: StateMachineConfig,
        *,
        same_hand_max_jump_scale: float = 1.8,
        primary_arm: str = "A",
    ) -> None:
        self.gesture_cfg = gesture_cfg
        self.sm_cfg = sm_cfg
        self.primary_arm = primary_arm if primary_arm in ("A", "B", "C", "D") else "A"
        self.current_scenario: str = ABLATION_SCENARIOS[0][1]

        self.arms: dict[str, SwipeStateMachine] = {
            arm_id: SwipeStateMachine(
                gesture_cfg,
                sm_cfg,
                same_hand_max_jump_scale=same_hand_max_jump_scale,
                algorithm="dynamic",
                ring_policy=policy,
            )
            for arm_id, policy, _ in ABLATION_ARMS
        }

        self._history: deque[_HistoryFrame] = deque(maxlen=40)
        self._open_episode: _OpenEpisode | None = None
        self._last_episode_open_ms: int = -10_000
        self._episode_seq: int = 0

        self.episodes: list[ActionEpisodeRecord] = []
        # stats[scenario][arm_id] -> ScenarioArmStats
        self.stats: dict[str, dict[str, ScenarioArmStats]] = {
            name: {arm_id: ScenarioArmStats() for arm_id, _, _ in ABLATION_ARMS}
            for _, name, _ in ABLATION_SCENARIOS
        }

    def set_scenario(self, scenario_name: str) -> None:
        if scenario_name not in self.stats:
            self.stats[scenario_name] = {
                arm_id: ScenarioArmStats() for arm_id, _, _ in ABLATION_ARMS
            }
        self.current_scenario = scenario_name

    def cycle_primary_arm(self) -> str:
        order = ("A", "B", "C", "D")
        idx = order.index(self.primary_arm)
        self.primary_arm = order[(idx + 1) % len(order)]
        return self.primary_arm

    def reset_all(self, reason: str, now_ms: int) -> None:
        for sm in self.arms.values():
            sm.reset_and_wait_release(reason, now_ms=now_ms)
        self._history.clear()

    def reload_config(self, gesture_cfg: GestureConfig, sm_cfg: StateMachineConfig, now_ms: int) -> None:
        self.gesture_cfg = gesture_cfg
        self.sm_cfg = sm_cfg
        for sm in self.arms.values():
            sm.gesture_cfg = gesture_cfg
            sm.sm_cfg = sm_cfg
        self.reset_all("配置已重载", now_ms=now_ms)

    def _update_episode_with_results(
        self,
        ep: _OpenEpisode,
        arm_results: dict[str, StepResult],
    ) -> None:
        for arm_id, res in arm_results.items():
            out = ep.outcomes[arm_id]
            if res.trigger is not None:
                out.triggered = True
            if out.triggered:
                continue
            m = res.metrics
            if m is not None and not m.pose_valid and m.rejection_reason:
                if not out.first_rejection_reason:
                    out.first_rejection_reason = m.rejection_reason
                if m.ring_only_fail:
                    out.saw_ring_only_fail = True
                else:
                    out.saw_other_fail = True
            elif res.last_rejection_reason and not out.first_rejection_reason:
                out.first_rejection_reason = res.last_rejection_reason

    def _detect_physical_downward_stroke(self, now_ms: int, point_p: np.ndarray, scale_px: float) -> bool:
        """Pose-agnostic detector for any physical downward swipe (including 3-finger / open / V-sign)."""
        if scale_px < self.gesture_cfg.min_palm_scale_px:
            return False
        cutoff = now_ms - 500
        pts_in_win = [
            h for h in self._history
            if h.timestamp_ms >= cutoff and h.point_p is not None and h.scale_px >= self.gesture_cfg.min_palm_scale_px
        ]
        if len(pts_in_win) < 2:
            return False
        highest = min(pts_in_win, key=lambda h: float(h.point_p[1]))
        dt = now_ms - highest.timestamp_ms
        if dt < 50:
            return False
        dy = float(point_p[1] - highest.point_p[1])
        dx = abs(float(point_p[0] - highest.point_p[0]))
        ref_l = float(np.median([h.scale_px for h in pts_in_win]))
        return dy >= 0.55 * ref_l and dx <= 0.85 * dy

    def _finalize_episode(self, ep: _OpenEpisode) -> ActionEpisodeRecord:
        self._episode_seq += 1
        sc_stats = self.stats[ep.scenario]
        for arm_id, out in ep.outcomes.items():
            st = sc_stats[arm_id]
            st.episodes += 1
            if out.triggered:
                st.passes += 1
            else:
                # Classify ring_only_fail if the arm's failure was solely due to the ring finger
                if out.saw_ring_only_fail and not out.saw_other_fail:
                    out.ring_only_fail = True
                elif out.first_rejection_reason and (
                    "无名指" in out.first_rejection_reason or "三指" in out.first_rejection_reason
                ):
                    out.ring_only_fail = True
                if out.ring_only_fail:
                    st.ring_only_fails += 1
                reason = out.first_rejection_reason or "未达下划轨迹/其他"
                st.first_rejections[reason] += 1

        rec = ActionEpisodeRecord(
            episode_id=self._episode_seq,
            scenario=ep.scenario,
            timestamp_ms=ep.open_ms,
            outcomes=ep.outcomes,
        )
        self.episodes.append(rec)
        return rec

    def step(
        self,
        obs: FrameObservation,
    ) -> tuple[dict[str, StepResult], TriggerEvent | None, ActionEpisodeRecord | None]:
        """Advance all 4 arms on the exact same observation.

        Returns:
            (arm_results, primary_trigger_or_None, finalized_episode_or_None)
        """
        now = obs.timestamp_ms
        arm_results: dict[str, StepResult] = {}
        any_triggered = False
        primary_trigger: TriggerEvent | None = None

        for arm_id, sm in self.arms.items():
            res = sm.step(obs)
            arm_results[arm_id] = res
            if res.trigger is not None:
                any_triggered = True
                if arm_id == self.primary_arm:
                    primary_trigger = res.trigger

        # Record frame history for pose-agnostic episode lookback
        ref_metrics = arm_results["A"].metrics
        point_p = ref_metrics.point_p.copy() if ref_metrics is not None else None
        scale_px = ref_metrics.palm_scale_px if ref_metrics is not None else 0.0
        self._history.append(
            _HistoryFrame(
                timestamp_ms=now,
                point_p=point_p,
                scale_px=scale_px,
                arm_results=arm_results,
            )
        )
        hist_cutoff = now - 700
        while len(self._history) > 2 and self._history[0].timestamp_ms < hist_cutoff:
            self._history.popleft()

        finalized: ActionEpisodeRecord | None = None

        # Update or open an action episode
        if self._open_episode is not None:
            self._update_episode_with_results(self._open_episode, arm_results)
            if now >= self._open_episode.close_ms:
                finalized = self._finalize_episode(self._open_episode)
                self._open_episode = None
        else:
            can_open = (now - self._last_episode_open_ms) >= self.EPISODE_REFRACTORY_MS
            if can_open:
                phys_swipe = (
                    point_p is not None
                    and self._detect_physical_downward_stroke(now, point_p, scale_px)
                )
                if any_triggered or phys_swipe:
                    ep = _OpenEpisode(
                        scenario=self.current_scenario,
                        open_ms=now,
                        close_ms=now + self.EPISODE_COLLECT_MS,
                        outcomes={arm_id: ArmEpisodeOutcome() for arm_id, _, _ in ABLATION_ARMS},
                    )
                    # Backfill recent lookback frames to capture true first rejection reasons
                    lb_cut = now - self.EPISODE_LOOKBACK_MS
                    for h in self._history:
                        if h.timestamp_ms >= lb_cut:
                            self._update_episode_with_results(ep, h.arm_results)
                    self._open_episode = ep
                    self._last_episode_open_ms = now

        return arm_results, primary_trigger, finalized

    def flush_open_episode(self) -> ActionEpisodeRecord | None:
        if self._open_episode is not None:
            rec = self._finalize_episode(self._open_episode)
            self._open_episode = None
            return rec
        return None

    def format_episode_line(self, rec: ActionEpisodeRecord) -> str:
        parts = []
        for arm_id, _, _ in ABLATION_ARMS:
            out = rec.outcomes[arm_id]
            if out.triggered:
                parts.append(f"{arm_id}:PASS")
            else:
                tag = ",RING_ONLY" if out.ring_only_fail else ""
                reason = out.first_rejection_reason or "未触发"
                parts.append(f"{arm_id}:FAIL({reason}{tag})")
        return f"EPISODE #{rec.episode_id} [{rec.scenario}] | " + " | ".join(parts)

    def build_markdown_report(self) -> str:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            f"# MenuCall v1.1 无名指消融实验报告 ({now_str})",
            "",
            "## 实验分组（共用同一份 MediaPipe 关键点与相同轨迹判定 60~700ms / 0.70L / 横移<=60%）",
        ]
        for arm_id, policy, desc in ABLATION_ARMS:
            lines.append(f"- **{desc}** (`ring_policy={policy}`)")
        lines.extend(["", "## 各场景按完整动作统计", ""])

        header = "| 场景 | 动作数 | A(完整) 通过率 / 仅环指失败 | B(放宽) 通过率 / 仅环指失败 | C(忽略) 通过率 | D(三指否决) 通过率 / 仅环指失败 |"
        sep = "| :--- | :---: | :---: | :---: | :---: | :---: |"
        lines.extend([header, sep])

        for _, sc_name, sc_type in ABLATION_SCENARIOS:
            sc_map = self.stats.get(sc_name, {})
            n = sc_map["A"].episodes if "A" in sc_map else 0
            if n == 0:
                lines.append(f"| {sc_name} ({sc_type}) | 0 | - | - | - | - |")
                continue
            a, b, c, d = sc_map["A"], sc_map["B"], sc_map["C"], sc_map["D"]
            lines.append(
                f"| {sc_name} ({sc_type}) | {n} | "
                f"{a.passes}/{n} ({a.pass_rate*100:.0f}%) / 环:{a.ring_only_fails} | "
                f"{b.passes}/{n} ({b.pass_rate*100:.0f}%) / 环:{b.ring_only_fails} | "
                f"{c.passes}/{n} ({c.pass_rate*100:.0f}%) | "
                f"{d.passes}/{n} ({d.pass_rate*100:.0f}%) / 环:{d.ring_only_fails} |"
            )

        lines.extend(["", "## 首次拒绝原因分布（仅列出有样本的场景）", ""])
        for _, sc_name, _ in ABLATION_SCENARIOS:
            sc_map = self.stats.get(sc_name, {})
            if not sc_map or sc_map["A"].episodes == 0:
                continue
            lines.append(f"### {sc_name} (n={sc_map['A'].episodes})")
            for arm_id, _, desc in ABLATION_ARMS:
                st = sc_map[arm_id]
                if st.first_rejections:
                    top = ", ".join(f"{k}×{v}" for k, v in st.first_rejections.most_common(5))
                else:
                    top = "无拒绝（全部通过）"
                lines.append(f"- **{desc}**：通过 {st.passes}/{st.episodes}，仅无名指失败 {st.ring_only_fails} 次 | 首次拒绝：{top}")
            lines.append("")

        return "\n".join(lines)
