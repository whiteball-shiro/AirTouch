from src.airtouch.menunav import MenuNavMode, MenuNavStepResult
from src.airtouch.menunav_executor import classify_exec_outcome


def test_dispatch_does_not_prove_effect():
    for reason, expected in [
        ("scrolled", "unknown"), ("cancel_sent", "unknown"),
        ("confirmed_leaf_or_no_submenu", "unknown"),
        ("already_at_root", "noop"),
        ("confirmed_and_entered_submenu", "confirmed"),
        ("confirmed_and_menu_closed", "confirmed"),
    ]:
        result = MenuNavStepResult(True, None, MenuNavMode.ACTIVE, 0, None, reason, "sent")
        assert classify_exec_outcome(result) == expected
