"""Software rendering of MuJoCo's visual mesh scene without a window server."""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np


@lru_cache(maxsize=1)
def rasterizer():
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "raster.so"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("raster.cpp")),
                "-o",
                str(target),
            ],
            check=True,
        )
        fun = ct.CDLL(str(target)).draw_mesh
    i = ct.c_int
    f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    index = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    fun.argtypes = [i, i, ct.c_float, i, i, f, i, index, f, index, index, f, f]
    fun.restype = None
    return fun


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def surfaces(m, d, cam):
    scene = mj.MjvScene(m, maxgeom=128)
    opt = mj.MjvOption()
    opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    opt.sitegroup[:] = 0
    mj.mjv_updateScene(m, d, opt, None, mj.MjvCamera(), mj.mjtCatBit.mjCAT_ALL, scene)
    h, w = cam.shape
    ids = np.full(h * w, -1, np.int32)
    depth = np.full(h * w, np.inf, np.float32)
    normal = np.zeros((w * h, 3), np.float32)
    draw = rasterizer()
    for g in scene.geoms[: scene.ngeom]:
        if g.type != mj.mjtGeom.mjGEOM_MESH:
            continue
        idx = m.geom_dataid[g.objid]
        nv, nf, nn = m.mesh_vertnum[idx], m.mesh_facenum[idx], m.mesh_normalnum[idx]
        a, b, c = m.mesh_vertadr[idx], m.mesh_faceadr[idx], m.mesh_normaladr[idx]
        vertices = m.mesh_vert[a : a + nv] @ (g.mat.T @ cam.basis) + (g.pos - cam.eye) @ cam.basis
        normals = m.mesh_normal[c : c + nn] @ g.mat.T
        draw(
            w,
            h,
            cam.focal,
            g.objid,
            nv,
            np.ascontiguousarray(vertices, dtype=np.float32),
            nf,
            m.mesh_face[b : b + nf],
            normals,
            m.mesh_facenormal[b : b + nf],
            ids,
            depth,
            normal,
        )
    if np.any(m.geom_group == 2):
        # Exact MuJoCo ray intersections for the load and spherical wrist pads.
        other = np.empty(h * w, np.int32)
        distance = np.empty(h * w)
        n = np.empty((h * w, 3))
        mj.mj_multiRay(
            m,
            d,
            cam.eye,
            cam.rays.ravel(),
            np.array([0, 0, 1, 0, 0, 0], np.uint8),
            False,
            -1,
            other,
            distance,
            n.ravel(),
            len(ids),
            20.0,
        )
        visible = (other >= 0) & (distance * cam.distance < depth)
        ids[visible] = other[visible]
        depth[visible] = distance[visible] * cam.distance
        normal[visible] = n[visible]
    return ids, depth / cam.distance, normal


class Camera:
    """Perspective camera with a fixed studio floor and analytic lighting."""

    def __init__(self, width, height, angle=-26, span=1.61, center=(0, 0, 0.68), elevation=9):
        self.shape = (height, width)
        az, el = np.deg2rad([angle, elevation])
        towards = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        right = np.array([-np.sin(az), np.cos(az), 0])
        up = np.cross(towards, right)
        distance = 3.4
        self.distance = distance
        self.focal = height * distance / span
        self.basis = np.stack((right, -up, -towards), axis=1).astype(np.float32)
        self.eye = np.array(center) + distance * towards
        y, x = np.indices(self.shape)
        self.rays = (
            (x - width * 0.5 + 0.5)[..., None] * right + (height * 0.5 - y - 0.5)[..., None] * up
        ) * span / height - distance * towards
        self.rays = self.rays.reshape(-1, 3)
        self.light = np.array([2.0, -2.5, 3.7])
        self.backdrop, self.floor = self._floor()

    def _floor(self):
        # World-aligned grid with atmospheric fade at the horizon.
        rays = self.rays
        z = -rays[:, 2]
        pos = self.eye + rays * (self.eye[2] / np.maximum(z, 0.01))[:, None]
        grid = np.abs((pos[:, :2] * 4 + 0.5) % 1 - 0.5).min(axis=1)
        fade = np.clip(z / 1.22, 0, 1)
        line = np.clip(1 - grid * self.shape[0] * 0.1, 0, 1)
        brightness = 52 + 33 * fade - 10 * line * fade
        backdrop = brightness[:, None] * [1.14, 1.01, 0.89]
        return backdrop.astype(np.float32), pos

    def frame(self, m, d):
        ids, dist, normals = surfaces(m, d, self)
        buffer = self.backdrop.copy()
        hit = ids >= 0
        pos = self.eye + dist[hit, None] * self.rays[hit]
        n = unit(normals[hit])
        eye = unit(self.eye - pos)
        n[np.sum(n * eye, axis=1) < 0] *= -1
        key = unit(self.light - pos)
        diffuse = np.maximum(np.sum(n * key, axis=1), 0)
        gloss = np.maximum(np.sum(n * unit(key + eye), axis=1), 0)
        rim = np.maximum(n @ unit(np.array([-0.6, 0.8, 0.45])), 0)
        fill = np.maximum(n @ unit(np.array([0.3, 0.7, 0.45])), 0)
        shade = (0.31 + 0.65 * diffuse + 0.29 * fill + 0.17 * rim + 0.08 * n[:, 2])[:, None]
        color = m.geom_rgba[ids[hit], :3][:, ::-1]
        values = 263 * shade * color
        values += ((0.18 * gloss**15 + 0.37 * gloss**90) * 200)[:, None]
        values += ((1 - np.abs(np.sum(n * eye, axis=1)).clip(0, 1)) ** 3)[:, None] * [59, 48, 38]
        # Soft contact shadows use projected geometry from the current pose.
        ground = self.floor
        shadow = np.zeros(self.shape, np.float32)
        if len(pos):
            projected = (
                pos + (pos - self.light) * (pos[:, 2] / (self.light[2] - pos[:, 2]))[:, None]
            )
            # Project shadow points through the same pinhole camera.
            right = self.rays[1] - self.rays[0]
            down = self.rays[self.shape[1]] - self.rays[0]
            forward = unit(np.cross(right, down))
            dv = projected - self.eye
            uv = dv * (self.distance / np.maximum(1e-6, dv @ forward))[:, None] - self.rays[0]
            x = np.rint(uv @ right / np.dot(right, right)).astype(int)
            y = np.rint(uv @ down / np.dot(down, down)).astype(int)
            keep = (x >= 0) & (y >= 0) & (x < self.shape[1]) & (y < self.shape[0])
            shadow[y[keep], x[keep]] = 1
            radius = max(2, self.shape[0] / 110)
            shadow = cv2.GaussianBlur(cv2.dilate(shadow, np.ones((3, 3), np.uint8)), (0, 0), radius)
        buffer *= 1 - 0.35 * shadow.reshape(-1, 1)
        for name in ["left_ankle_roll_link", "right_ankle_roll_link"]:
            anchor = d.body(name).xpos
            delta = ground[:, :2] - anchor[:2]
            buffer *= (
                1
                - 0.58
                * np.exp(
                    -np.sum((delta / [0.145, 0.073]) ** 2, axis=1) - max(0, anchor[2] - 0.04) * 14
                )[:, None]
            )
        buffer[hit] = values
        return buffer.reshape(*self.shape, 3).clip(0, 255).astype(np.uint8)
