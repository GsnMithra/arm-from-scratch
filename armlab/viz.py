"""Given helper (not an exercise): render the MuJoCo SO-101 at joint angles q."""
import mujoco
import numpy as np
from . import SCENE_XML

_m = mujoco.MjModel.from_xml_path(SCENE_XML)
_d = mujoco.MjData(_m)
_r = None


def truth(q):
    """Ground truth from MuJoCo: (tool position (3,), tool rotation 3x3)."""
    _d.qpos[:] = 0
    _d.qpos[:5] = q
    mujoco.mj_kinematics(_m, _d)
    s = _m.site("gripperframe").id
    return _d.site_xpos[s].copy(), _d.site_xmat[s].reshape(3, 3).copy()


def render(q, gripper=0.0, w=480, h=360, azimuth=135, elevation=-20, distance=0.8):
    """Image (h, w, 3) of the arm. Show it with plt.imshow()."""
    global _r
    if _r is None or _r.width != w or _r.height != h:
        _r = mujoco.Renderer(_m, h, w)
    _d.qpos[:] = 0
    _d.qpos[:5] = q
    _d.qpos[5] = gripper
    mujoco.mj_forward(_m, _d)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    cam.lookat[:] = [0.15, 0, 0.15]
    _r.update_scene(_d, cam)
    return _r.render()


def random_q(rng=None, scale=1.0):
    from .ik import LOWER, UPPER
    rng = rng or np.random.default_rng()
    return rng.uniform(LOWER * scale, UPPER * scale)
