"""Three-finger desktop toggle detector. Pure, independent of SAO."""
from src.gesture import evaluate_pose
from src.state_machine import SwipeStateMachine


class ThreeSwipe(SwipeStateMachine):
    @staticmethod
    def pose_evaluator(points, cfg, **kwargs):
        kwargs["ring_policy"] = "ignore"
        m = evaluate_pose(points, cfg, **kwargs)
        if kwargs["in_tracking"]:
            # Keep tracking through perspective changes, reject a folded ring.
            extended = m.ring_angle_deg >= 135 and m.ring_tip_to_palm_ratio >= .85
        else:
            extended = (m.ref_proj_valid and
                        m.ring_proj_ratio >= cfg.ring_veto_enter_proj_ratio and
                        m.ring_angle_deg >= cfg.ring_veto_enter_angle_deg)
        m.ring_ok = extended
        m.ring_only_fail = m.pose_valid and not extended
        if m.ring_only_fail:
            m.rejection_reason = "ring_not_extended"
        m.pose_valid = m.pose_valid and extended
        return m
