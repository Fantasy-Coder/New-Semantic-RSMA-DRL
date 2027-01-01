"""Coordinate contracts for D1. Definitions only, no dataset iteration on import.

The occupancy target lives in the vehicle's own sensor coordinates. Ground truth
handling is in objective.py, never in the transmitter. Quaternion order is wxyz.
"""
from math import atan2, cos, sin, tau
import numpy as np
from .packets import TILE_SIDE

SIDE = 8 * TILE_SIDE
SPAN = 64.
CELL = SPAN / SIDE


def _transform(t, q):
    from scipy.spatial.transform import Rotation
    q = np.asarray(q, dtype=float)
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    mat[:3, 3] = t
    if not np.isfinite(mat).all():
        raise ValueError("invalid calibration")
    return mat


def sensor_pose(record):
    """Input is one sensor entry, not a full frame with other agents or labels."""
    return (_transform(record["ego_t"], record["ego_q"]) @
            _transform(record["sensor_t"], record["sensor_q"]))


def pose_field(rsu_pose, car_pose):
    """Planar vehicle sensor position and yaw relative to the RSU, 3 x uint16."""
    rel = np.linalg.solve(rsu_pose, car_pose)
    x, y = [int(round(v*100)) + 32768 for v in rel[:2, 3]]
    if not (0 <= x < 65536 and 0 <= y < 65536):
        raise ValueError("relative position beyond 16-bit feedback")
    yaw = atan2(rel[1, 0], rel[0, 0])
    return x, y, round(yaw*65536/tau) % 65536


def centers():
    """After np.rot90(xy_voxels, 3) rows increase with y, columns decrease with x."""
    a = (np.arange(SIDE) + .5)*CELL - SPAN/2
    return np.meshgrid(-a, a, indexing="xy")


def source_map(pose_u16):
    """Vehicle cell -> nearest RSU row, column and tile. No access to true pose.

    Outside the RSU support, row/column are placeholders. Mask owner < 0 before
    using the mapped feature. Each valid cell can depend on only one RSU tile.
    """
    if len(pose_u16) != 3 or any(not 0 <= v < 65536 for v in pose_u16):
        raise ValueError("invalid reported geometry")
    dx, dy, code = pose_u16
    theta = tau * code / 65536
    x, y = centers()
    xr = cos(theta)*x - sin(theta)*y + (dx-32768)*.01
    yr = sin(theta)*x + cos(theta)*y + (dy-32768)*.01
    col = SIDE-1-np.floor((xr+SPAN/2)/CELL).astype(np.int32)
    row = np.floor((yr+SPAN/2)/CELL).astype(np.int32)
    ok = (col >= 0) & (col < SIDE) & (row >= 0) & (row < SIDE)
    owner = np.where(ok, (row//TILE_SIDE)*8 + col//TILE_SIDE, -1)
    return np.where(ok, row, 0), np.where(ok, col, 0), owner


def raster(raw, *, roadside):
    """Ordinary nuScenes-format LiDAR bytes -> [6,128,128] float32 local grid.

    Original order is x,y,z,intensity,ring. Only xyz enters the six-channel map.
    No sensor from a different endpoint is accepted. No semantic labels.
    """
    if not raw or len(raw) % 20:
        raise ValueError("invalid point record stride")
    xyz = np.frombuffer(raw, dtype="<f4").reshape(-1, 5)[:, :3]
    if not np.isfinite(xyz).all():
        raise ValueError("non-finite lidar record")
    z0 = -8. if roadside else -3.
    valid = ((xyz[:, :2] >= -SPAN/2) & (xyz[:, :2] < SPAN/2)).all(axis=1)
    valid &= (xyz[:, 2] >= z0) & (xyz[:, 2] < z0+5)
    x, y, z = xyz[valid].T.astype(np.float64)
    row = ((y + SPAN/2)/CELL).astype(int)
    col = SIDE - 1 - ((x + SPAN/2)/CELL).astype(int)
    height = (z-z0)/5
    out = np.zeros((6, SIDE, SIDE), dtype=np.float32)
    np.add.at(out, ((4*height).astype(int), row, col), 1)
    np.log1p(out[:4], out=out[:4])
    np.maximum.at(out[4], (row, col), height)
    out[5, row, col] = 1
    return out
