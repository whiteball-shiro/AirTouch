from types import SimpleNamespace
import numpy as np
from route_c.stroke import Stroke
from route_c.recovery_guard import RecoveryGuard


def test_idle_flick_and_drift():
    for wrist, expected in [(0, 1), (32, 0)]:
        stroke, guard = Stroke(), RecoveryGuard()
        hits = 0
        for i in range(40):
            t = 40*i
            k = max(0, min(1, (i-25)/4))
            p = np.zeros((21, 2))
            p[0,1], p[9,1] = 100+wrist*k, 32*k
            f = SimpleNamespace(valid=True, is_open_palm=True, scale_l=100,
                                palm_x_u=0, palm_y_u=25*k, wrist_y_u=p[0,1])
            guard.observe(t, 1, p)
            if stroke.observe(t, 1, f)=='DOWN' and guard.accept('DOWN', t):
                hits += 1
        assert hits == expected
