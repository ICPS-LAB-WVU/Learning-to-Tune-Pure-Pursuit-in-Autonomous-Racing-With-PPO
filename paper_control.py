"""RA-L Eq. 1-3 and 6. No ROS dependencies."""
import math
import numpy as np

LOW = (.35, .45)
HIGH = (4., 1.15)
SCALE = {"montreal": 1.16, "yasmarina": 1.172, "hardware": 1.0}


def observation(speed, curvature, i):
    a, b, c = (abs(curvature[(i+j) % len(curvature)]) for j in (0, 5, 12))
    return np.array([speed, a, b, c, b-a], dtype=np.float32)


def smooth(action, previous):
    a = np.asarray(action, dtype=float)
    if a.shape != (2,) or not np.isfinite(a).all():
        raise ValueError("Expected finite joint PPO action")
    return .2 * np.clip(a, LOW, HIGH) + .8 * np.asarray(previous)


def teacher(v):
    # Deployment fallback from pure_pursuit_train, distinct from Eq. 5.
    return np.clip([1.+(v-3.)/10., .9-(v-3.)/60.], LOW, HIGH)


def command_speed(ref, profile, cap):
    if not math.isfinite(ref) or ref < 0 or not 0 < cap <= 6:
        raise ValueError("Invalid speed configuration")
    v = ref * SCALE[profile]
    return min(v, cap) if profile == "hardware" else v


def steer(points, i, xy, yaw, action):
    """Interpolate the first forward arc-length target on a closed raceline."""
    length, gain = action
    remaining = length
    for _ in range(len(points)):
        j = (i+1) % len(points)
        step = points[j]-points[i]
        ds = np.linalg.norm(step)
        if ds > 0 and remaining <= ds:
            target = points[i] + remaining/ds * step
            dx, dy = target-xy
            y = dy*math.cos(yaw) - dx*math.sin(yaw)
            return float(np.clip(gain*2*y/length**2, -.35, .35)), target
        remaining -= ds
        i = j
    raise ValueError("Track shorter than requested lookahead")


def reward(v, length, old_length, curvature, kmax, collision, progress):
    """Eq. 4 and Table I. Both gain terms have zero weight."""
    ideal = np.clip(.50 + .28*v - 3.5*kmax, .35, 4.)
    r = (1.8*v - 3.*abs(length-ideal) - .4*abs(length-old_length)
         - 1.5*abs(curvature) - 2.*length*kmax
         + 1.5*int(kmax > .08 and length <= 1.2 + .05*v)
         - 10.*int(collision) - .5*int(v < .1) + progress)
    return float(np.clip(r, -30., 100.))


def progress_delta(previous, current, count):
    if previous is None:
        return 0
    return (int(current)-int(previous)+count//2) % count-count//2
