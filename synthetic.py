"""Generated landmarks used in replay and tests."""
import numpy as np

def make_hand(
    wrist_xy: tuple[float, float] = (320.0, 260.0),
    scale_l: float = 80.0,
    *,
    pose: str = "two_finger",
    wrist_tilt_dy: float = 0.0,
) -> np.ndarray:
    """Synthesize a realistic 21-point hand landmark array in pixel coordinates (+y down).

    wrist_tilt_dy simulates wrist-flick downward motion where fingertips move down relative
    to the wrist while keeping fingers straight.
    """
    wx, wy = wrist_xy
    L = scale_l
    pts = np.zeros((21, 2), dtype=np.float64)

    # Palm base & MCPs (hand pointing upward when wrist_tilt_dy == 0)
    pts[0] = [wx, wy]                      # Wrist
    pts[1] = [wx - 0.35 * L, wy - 0.25 * L]
    pts[2] = [wx - 0.55 * L, wy - 0.55 * L]
    pts[3] = [wx - 0.65 * L, wy - 0.80 * L]
    pts[4] = [wx - 0.70 * L, wy - 1.00 * L]

    pts[5] = [wx - 0.32 * L, wy - 0.95 * L]  # Index MCP
    pts[9] = [wx, wy - 1.00 * L]             # Middle MCP -> ||pts[9]-pts[0]|| == L
    pts[13] = [wx + 0.30 * L, wy - 0.92 * L] # Ring MCP
    pts[17] = [wx + 0.56 * L, wy - 0.78 * L] # Pinky MCP (palm width ~ 0.90 L)

    # Direction vector for extended index/middle fingers (slightly tilts downward for wrist flick)
    # Default points straight up (0, -1)
    def finger_extended(mcp: np.ndarray, dx_per_seg: float, seg_len: float, bend_x: float = 0.0) -> tuple:
        p1 = mcp + np.array([dx_per_seg, -seg_len + wrist_tilt_dy * 0.35])
        p2 = p1 + np.array([dx_per_seg + bend_x, -seg_len * 0.85 + wrist_tilt_dy * 0.35])
        p3 = p2 + np.array([dx_per_seg + bend_x, -seg_len * 0.75 + wrist_tilt_dy * 0.30])
        return p1, p2, p3

    def finger_curled(mcp: np.ndarray) -> tuple:
        # Folded down toward palm center (acute PIP angle ~ 70 deg, tip close to palm)
        p1 = mcp + np.array([0.0, -0.30 * L])
        p2 = mcp + np.array([0.0, +0.08 * L])
        p3 = mcp + np.array([-0.05 * L, +0.32 * L])
        return p1, p2, p3

    if pose == "two_finger":
        # Natural together index + middle (spread_ratio ~ 0.30)
        pts[6], pts[7], pts[8] = finger_extended(pts[5], dx_per_seg=0.05 * L, seg_len=0.35 * L)
        pts[10], pts[11], pts[12] = finger_extended(pts[9], dx_per_seg=-0.02 * L, seg_len=0.38 * L)
        pts[14], pts[15], pts[16] = finger_curled(pts[13])
        pts[18], pts[19], pts[20] = finger_curled(pts[17])
    elif pose == "v_sign":
        # Wide spread V-sign (spread_ratio > 0.90)
        pts[6], pts[7], pts[8] = finger_extended(pts[5], dx_per_seg=-0.22 * L, seg_len=0.35 * L)
        pts[10], pts[11], pts[12] = finger_extended(pts[9], dx_per_seg=+0.22 * L, seg_len=0.38 * L)
        pts[14], pts[15], pts[16] = finger_curled(pts[13])
        pts[18], pts[19], pts[20] = finger_curled(pts[17])
    elif pose == "fist":
        pts[6], pts[7], pts[8] = finger_curled(pts[5])
        pts[10], pts[11], pts[12] = finger_curled(pts[9])
        pts[14], pts[15], pts[16] = finger_curled(pts[13])
        pts[18], pts[19], pts[20] = finger_curled(pts[17])
    elif pose == "single_finger":
        pts[6], pts[7], pts[8] = finger_extended(pts[5], dx_per_seg=0.0, seg_len=0.35 * L)
        pts[10], pts[11], pts[12] = finger_curled(pts[9])
        pts[14], pts[15], pts[16] = finger_curled(pts[13])
        pts[18], pts[19], pts[20] = finger_curled(pts[17])
    elif pose == "open_palm":
        pts[6], pts[7], pts[8] = finger_extended(pts[5], dx_per_seg=-0.04 * L, seg_len=0.35 * L)
        pts[10], pts[11], pts[12] = finger_extended(pts[9], dx_per_seg=0.0, seg_len=0.38 * L)
        pts[14], pts[15], pts[16] = finger_extended(pts[13], dx_per_seg=0.04 * L, seg_len=0.35 * L)
        pts[18], pts[19], pts[20] = finger_extended(pts[17], dx_per_seg=0.08 * L, seg_len=0.28 * L)
    else:
        raise ValueError(f"Unknown synthetic pose: {pose}")

    return pts


