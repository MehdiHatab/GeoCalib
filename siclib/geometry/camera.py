"""Implementation of the pinhole, simple radial, and simple divisional camera models."""

import math
from typing import Dict, Tuple

import torch

from siclib.geometry.base_camera import BaseCamera
from siclib.utils.conversions import deg2rad
from siclib.utils.tensor import autocast

# flake8: noqa: E741

# mypy: ignore-errors


class Pinhole(BaseCamera):
    """Implementation of the pinhole camera model.

    Use this model for undistorted images.
    """

    @classmethod
    def name(cls) -> str:
        return "pinhole"

    def distort(self, p2d: torch.Tensor, return_scale: bool = False) -> Tuple[torch.Tensor]:
        """Distort normalized 2D coordinates."""
        if return_scale:
            return p2d.new_ones(p2d.shape[:-1] + (1,))

        return p2d, p2d.new_ones((p2d.shape[0], 1)).bool()

    def J_distort(self, p2d: torch.Tensor, wrt: str = "pts") -> torch.Tensor:
        """Jacobian of the distortion function."""
        if wrt == "pts":
            return torch.eye(2, device=p2d.device, dtype=p2d.dtype).expand(p2d.shape[:-1] + (2, 2))

        raise ValueError(f"Unknown wrt: {wrt}")

    def undistort(self, pts: torch.Tensor) -> Tuple[torch.Tensor]:
        """Undistort normalized 2D coordinates."""
        return pts, pts.new_ones((pts.shape[0], 1)).bool()

    def J_undistort(self, p2d: torch.Tensor, wrt: str = "pts") -> torch.Tensor:
        """Jacobian of the undistortion function."""
        if wrt == "pts":
            return torch.eye(2, device=p2d.device, dtype=p2d.dtype).expand(p2d.shape[:-1] + (2, 2))

        raise ValueError(f"Unknown wrt: {wrt}")

    def J_up_projection_offset(self, p2d: torch.Tensor, wrt: str = "uv") -> torch.Tensor:
        """Jacobian of the up-projection offset."""
        if wrt == "uv":
            return torch.zeros(p2d.shape[:-1] + (2, 2), device=p2d.device, dtype=p2d.dtype)

        raise ValueError(f"Unknown wrt: {wrt}")


class SimpleRadial(BaseCamera):
    """Implementation of the simple radial camera model.

    Use this model for weakly distorted images.

    The distortion model is 1 + k1 * r^2 where r^2 = x^2 + y^2.
    The undistortion model is 1 - k1 * r^2 estimated as in
    "An Exact Formula for Calculating Inverse Radial Lens Distortions" by Pierre Drap.
    """

    @classmethod
    def name(cls) -> str:
        return "simple_radial"

    @property
    def dist(self) -> torch.Tensor:
        """Distortion parameters, with shape (..., 1)."""
        return self._data[..., 6:7]

    @classmethod
    def num_dist_params(cls) -> int:
        """Number of distortion parameters."""
        return 1

    @property
    def k1(self) -> torch.Tensor:
        """Distortion parameters, with shape (...)."""
        return self._data[..., 6]

    @property
    def k1_hat(self) -> torch.Tensor:
        """Distortion parameters, with shape (...)."""
        return self.k1 / (self.f[..., 1] / self.size[..., 1]) ** 2

    def update_dist(self, delta: torch.Tensor, dist_range: Tuple[float, float] = (-0.7, 0.7)):
        """Update the self parameters after changing the k1 distortion parameter."""
        delta_dist = self.new_ones(self.dist.shape) * delta
        dist = (self.dist + delta_dist).clamp(*dist_range)
        data = torch.cat([self.size, self.f, self.c, dist], -1)
        return self.__class__(data)

    @autocast
    def check_valid(self, p2d: torch.Tensor) -> torch.Tensor:
        """Check if the distorted points are valid."""
        return p2d.new_ones(p2d.shape[:-1]).bool()

    def distort(self, p2d: torch.Tensor, return_scale: bool = False) -> Tuple[torch.Tensor]:
        """Distort normalized 2D coordinates and check for validity of the distortion model."""
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        radial = 1 + self.k1[..., None, None] * r2

        if return_scale:
            return radial, None

        return p2d * radial, self.check_valid(p2d)

    def J_distort(self, p2d: torch.Tensor, wrt: str = "pts"):
        """Jacobian of the distortion function."""
        if wrt == "scale2dist":  # (..., 1)
            return torch.sum(p2d**2, -1, keepdim=True)
        elif wrt == "scale2pts":  # (..., 2)
            return 2 * self.k1[..., None, None] * p2d
        else:
            return super().J_distort(p2d, wrt)

    @autocast
    def undistort(self, p2d: torch.Tensor) -> Tuple[torch.Tensor]:
        """Undistort normalized 2D coordinates and check for validity of the distortion model."""
        b1 = -self.k1[..., None, None]
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        radial = 1 + b1 * r2
        return p2d * radial, self.check_valid(p2d)

    @autocast
    def J_undistort(self, p2d: torch.Tensor, wrt: str = "pts") -> torch.Tensor:
        """Jacobian of the undistortion function."""
        b1 = -self.k1[..., None, None]
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        if wrt == "dist":
            return (-r2 * p2d)[..., None]  # (..., 2, K)
        elif wrt == "pts":
            radial = 1 + b1 * r2
            radial_diag = torch.diag_embed(radial.expand(radial.shape[:-1] + (2,)))
            ppT = torch.einsum("...i,...j->...ij", p2d, p2d)  # (..., 2, 2)
            return (2 * b1[..., None] * ppT) + radial_diag
        else:
            return super().J_undistort(p2d, wrt)

    def J_up_projection_offset(self, p2d: torch.Tensor, wrt: str = "uv") -> torch.Tensor:
        """Jacobian of the up-projection offset."""
        if wrt == "uv":  # (..., 2, 2)
            return torch.diag_embed((2 * self.k1[..., None, None]).expand(p2d.shape[:-1] + (2,)))
        elif wrt == "dist":
            return (2 * p2d)[..., None]  # (..., 2)
        else:
            return super().J_up_projection_offset(p2d, wrt)


class Radial(BaseCamera):
    """Implementation of the radial camera model.

    Use this model for distorted images.

    The distortion model is 1 + k1 * r^2 + k2 * r^4 where r^2 = x^2 + y^2.
    The undistortion model is 1 - k1 * r^2 + (3 * k1^2 - k2) * r^4 estimated as in
    "An Exact Formula for Calculating Inverse Radial Lens Distortions" by Pierre Drap.
    """

    @classmethod
    def name(cls) -> str:
        return "radial"

    @property
    def dist(self) -> torch.Tensor:
        """
        Distortion parameters, with shape (..., 2).
        Camera parameters with shape (..., {w, h, fx, fy, cx, cy, k1, k2}).
        """
        return self._data[..., 6:8]

    @classmethod
    def num_dist_params(cls) -> int:
        """Number of distortion parameters."""
        return 2

    @property
    def k1(self) -> torch.Tensor:
        """Distortion parameters, with shape (...)."""
        return self._data[..., 6]

    @property
    def k2(self) -> torch.Tensor:
        """Distortion parameters, with shape (...)."""
        return self._data[..., 7]

    def update_dist(self, delta: torch.Tensor, dist_range: Tuple[float, float] = (-0.7, 0.7)):
        """Update the self parameters after changing the k1, k2 distortion parameter."""
        delta_dist = self.new_ones(self.dist.shape) * delta
        dist = (self.dist + delta_dist).clamp(*dist_range)
        data = torch.cat([self.size, self.f, self.c, dist], -1)
        return self.__class__(data)

    @autocast
    def check_valid(self, p2d: torch.Tensor) -> torch.Tensor:
        """Check if the distorted points are valid."""
        return p2d.new_ones(p2d.shape[:-1]).bool()

    def distort(self, p2d: torch.Tensor, return_scale: bool = False) -> Tuple[torch.Tensor]:
        """Distort normalized 2D coordinates and check for validity of the distortion model."""
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        r4 = r2**2
        radial = 1 + self.k1[..., None, None] * r2 + self.k2[..., None, None] * r4

        if return_scale:
            return radial, None

        return p2d * radial, self.check_valid(p2d)

    def J_distort(self, p2d: torch.Tensor, wrt: str = "pts"):
        """Jacobian of the distortion function."""
        if wrt == "scale2dist":  # (..., 2)
            r2 = torch.sum(p2d**2, -1, keepdim=True)  # (..., 1)
            r4 = r2**2  # (..., 1)
            return torch.cat([r2, r4], -1)  # (..., 2)
        elif wrt == "scale2pts":  # (..., 2)
            r2 = torch.sum(p2d**2, -1, keepdim=True)
            k1, k2 = self.k1[..., None, None], self.k2[..., None, None]
            return (2 * k1 + 4 * k2 * r2) * p2d  # (..., 2)
        else:
            return super().J_distort(p2d, wrt)

    @autocast
    def undistort(self, p2d: torch.Tensor) -> Tuple[torch.Tensor]:
        """
        Undistort normalized 2D coordinates and check for validity of the distortion model.
        d = 1 - k1 * r^2 + (3 * k1^2 - k2) * r^4
        """
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        k1, k2 = self.k1[..., None, None], self.k2[..., None, None]
        b1, b2 = -k1, 3 * k1**2 - k2
        radial = 1 + b1 * r2 + b2 * r2**2
        return p2d * radial, self.check_valid(p2d)

    @autocast
    def J_undistort(self, p2d: torch.Tensor, wrt: str = "pts") -> torch.Tensor:
        """Jacobian of the undistortion function."""
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        r4 = r2**2

        k1, k2 = self.k1[..., None, None], self.k2[..., None, None]

        if wrt == "dist":
            J_k1 = (6 * r4 * k1 - r2) * p2d
            J_k2 = -r4 * p2d
            return torch.stack([J_k1, J_k2], -1)
        elif wrt == "pts":  # (..., 2, K)
            b1, b2 = -k1, 3 * k1**2 - k2

            uv_uvT = torch.einsum("...i,...j->...ij", p2d, p2d)  # (..., 2, 2)
            J = (4 * r2 * b2 + 2 * b1)[..., None] * uv_uvT

            I = torch.eye(2, device=p2d.device, dtype=p2d.dtype).expand(p2d.shape[:-1] + (2, 2))
            return J + (1 + b1 * r2 + b2 * r4)[..., None] * I

        else:
            return super().J_undistort(p2d, wrt)

    def J_up_projection_offset(self, p2d: torch.Tensor, wrt: str = "uv") -> torch.Tensor:
        """Jacobian of the up-projection offset.
        up-projection offset := 2*(k1 + 2k2*r^2) [u v] (Eq 11 in paper)
        """
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        k1, k2 = self.k1[..., None, None], self.k2[..., None, None]

        if wrt == "uv":
            uv_uvT = torch.einsum("...i,...j->...ij", p2d, p2d)  # (..., 2, 2)
            I = torch.eye(2, device=p2d.device, dtype=p2d.dtype).expand(p2d.shape[:-1] + (2, 2))
            return 8 * k2[..., None] * uv_uvT + (2 * k1 + 4 * k2 * r2)[..., None] * I
        elif wrt == "dist":
            return torch.stack([2 * p2d, 4 * r2 * p2d], -1)  # (..., 2, K)

        return super().J_up_projection_offset(p2d, wrt)


class SimpleDivisional(BaseCamera):
    """Implementation of the simple divisional camera model.

    Use this model for strongly distorted images.

    The distortion model is (1 - sqrt(1 - 4 * k1 * r^2)) / (2 * k1 * r^2) where r^2 = x^2 + y^2.
    The undistortion model is 1 / (1 + k1 * r^2).
    """

    @classmethod
    def name(cls) -> str:
        return "simple_divisional"

    @property
    def dist(self) -> torch.Tensor:
        """Distortion parameters, with shape (..., 1)."""
        return self._data[..., 6:]

    @classmethod
    def num_dist_params(cls) -> int:
        """Number of distortion parameters."""
        return 1

    @property
    def k1(self) -> torch.Tensor:
        """Distortion parameters, with shape (...)."""
        return self._data[..., 6]

    def update_dist(self, delta: torch.Tensor, dist_range: Tuple[float, float] = (-3.0, 3.0)):
        """Update the self parameters after changing the k1 distortion parameter."""
        delta_dist = self.new_ones(self.dist.shape) * delta
        dist = (self.dist + delta_dist).clamp(*dist_range)
        data = torch.cat([self.size, self.f, self.c, dist], -1)
        return self.__class__(data)

    @autocast
    def check_valid(self, p2d: torch.Tensor) -> torch.Tensor:
        """Check if the distorted points are valid."""
        return p2d.new_ones(p2d.shape[:-1]).bool()

    def distort(self, p2d: torch.Tensor, return_scale: bool = False) -> Tuple[torch.Tensor]:
        """Distort normalized 2D coordinates and check for validity of the distortion model."""
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        radial = 1 - torch.sqrt((1 - 4 * self.k1[..., None, None] * r2).clamp(min=0))
        denom = 2 * self.k1[..., None, None] * r2

        ones = radial.new_ones(radial.shape)
        radial = torch.where(denom == 0, ones, radial / denom.masked_fill(denom == 0, 1e6))

        if return_scale:
            return radial, None

        return p2d * radial, self.check_valid(p2d)

    def J_distort(self, p2d: torch.Tensor, wrt: str = "pts"):
        """Jacobian of the distortion function."""
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        t0 = torch.sqrt((1 - 4 * self.k1[..., None, None] * r2).clamp(min=1e-6))
        if wrt == "scale2pts":  # (B, N, 2)
            d1 = t0 * 2 * r2
            d2 = self.k1[..., None, None] * r2**2
            denom = d1 * d2
            return p2d * (4 * d2 - (1 - t0) * d1) / denom.masked_fill(denom == 0, 1e6)

        elif wrt == "scale2dist":
            d1 = 2 * self.k1[..., None, None] * t0
            d2 = 2 * r2 * self.k1[..., None, None] ** 2
            denom = d1 * d2
            return (2 * d2 - (1 - t0) * d1) / denom.masked_fill(denom == 0, 1e6)

        else:
            return super().J_distort(p2d, wrt)

    @autocast
    def undistort(self, p2d: torch.Tensor) -> Tuple[torch.Tensor]:
        """Undistort normalized 2D coordinates and check for validity of the distortion model."""
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        denom = 1 + self.k1[..., None, None] * r2
        radial = 1 / denom.masked_fill(denom == 0, 1e6)
        return p2d * radial, self.check_valid(p2d)

    def J_undistort(self, p2d: torch.Tensor, wrt: str = "pts") -> torch.Tensor:
        """Jacobian of the undistortion function."""
        # return super().J_undistort(p2d, wrt)
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        k1 = self.k1[..., None, None]
        if wrt == "dist":
            denom = (1 + k1 * r2) ** 2
            return (-r2 / denom.masked_fill(denom == 0, 1e6) * p2d)[..., None]  # (..., 2, K)
        elif wrt == "pts":
            t0 = 1 + k1 * r2
            t0 = t0.masked_fill(t0 == 0, 1e6)
            ppT = torch.einsum("...i,...j->...ij", p2d, p2d)  # (..., 2, 2)
            J = torch.diag_embed((1 / t0).expand(p2d.shape[:-1] + (2,)))
            return J - 2 * k1[..., None] * ppT / t0[..., None] ** 2  # (..., N, 2, 2)

        else:
            return super().J_undistort(p2d, wrt)

    def J_up_projection_offset(self, p2d: torch.Tensor, wrt: str = "uv") -> torch.Tensor:
        """Jacobian of the up-projection offset.

        func(uv, dist) = 4 / (2 * norm2(uv)^2 * (1-4*k1*norm2(uv)^2)^0.5) * uv
        - (1-(1-4*k1*norm2(uv)^2)^0.5) / (k1 * norm2(uv)^4) * uv
        """
        k1 = self.k1[..., None, None]
        r2 = torch.sum(p2d**2, -1, keepdim=True)
        t0 = (1 - 4 * k1 * r2).clamp(min=1e-6)
        t1 = torch.sqrt(t0)
        if wrt == "dist":
            denom = 4 * t0 ** (3 / 2)
            denom = denom.masked_fill(denom == 0, 1e6)
            J = 16 / denom

            denom = r2 * t1 * k1
            denom = denom.masked_fill(denom == 0, 1e6)
            J = J - 2 / denom

            denom = (r2 * k1) ** 2
            denom = denom.masked_fill(denom == 0, 1e6)
            J = J + (1 - t1) / denom

            return (J * p2d)[..., None]  # (..., 2, K)
        elif wrt == "uv":
            # ! unstable (gradient checker might fail), rewrite to use single division (by denom)
            ppT = torch.einsum("...i,...j->...ij", p2d, p2d)  # (..., 2, 2)

            denom = 2 * r2 * t1
            denom = denom.masked_fill(denom == 0, 1e6)
            J = torch.diag_embed((4 / denom).expand(p2d.shape[:-1] + (2,)))

            denom = 4 * t1 * r2**2
            denom = denom.masked_fill(denom == 0, 1e6)
            J = J - 16 / denom[..., None] * ppT

            denom = 4 * r2 * t0 ** (3 / 2)
            denom = denom.masked_fill(denom == 0, 1e6)
            J = J + (32 * k1[..., None]) / denom[..., None] * ppT

            denom = r2**2 * t1
            denom = denom.masked_fill(denom == 0, 1e6)
            J = J - 4 / denom[..., None] * ppT

            denom = k1 * r2**3
            denom = denom.masked_fill(denom == 0, 1e6)
            J = J + (4 * (1 - t1) / denom)[..., None] * ppT

            denom = k1 * r2**2
            denom = denom.masked_fill(denom == 0, 1e6)
            J = J - torch.diag_embed(((1 - t1) / denom).expand(p2d.shape[:-1] + (2,)))

            return J
        else:
            return super().J_up_projection_offset(p2d, wrt)


class KB4(BaseCamera):
    """Kannala-Brandt fisheye model with four distortion coefficients (OpenCV fisheye / KB4).

    A 3D point (X, Y, Z) is mapped with the standard OpenCV fisheye pipeline:

        a = X/Z,  b = Y/Z,  r = hypot(a, b),  θ = atan(r)
        θ_d = θ · (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸)
        (x', y') = (θ_d / r) · (a, b)
        u = fx x' + cx,  v = fy y' + cy

    Even with all kᵢ = 0 this is an *equidistant* fisheye, not a pinhole. The pinhole
    intermediate plane used by GeoCalib cannot represent rays with Z ≤ 0, so this model
    is limited to fields of view below 180°.

    Tensor layout: (..., {w, h, fx, fy, cx, cy, k1, k2, k3, k4}).
    """

    _eps_r = 1e-8
    _max_theta = 1.5707963267948966 - 1e-3  # π/2 - eps
    _newton_iters = 25
    _dist_min = (-0.5, -0.25, -0.12, -0.06)
    _dist_max = (0.5, 0.25, 0.12, 0.06)

    def __init__(self, data: torch.Tensor):
        """Pad to the 10-parameter KB4 layout."""
        if data.shape[-1] < 10:
            pad = data.new_zeros(data.shape[:-1] + (10 - data.shape[-1],))
            data = torch.cat([data, pad], -1)
        super().__init__(data)

    @classmethod
    def name(cls) -> str:
        return "kb4"

    @classmethod
    def num_dist_params(cls) -> int:
        return 4

    @property
    def dist(self) -> torch.Tensor:
        """Distortion parameters (k1, k2, k3, k4), shape (..., 4)."""
        return self._data[..., 6:10]

    @property
    def k1(self) -> torch.Tensor:
        return self._data[..., 6]

    @property
    def k2(self) -> torch.Tensor:
        return self._data[..., 7]

    @property
    def k3(self) -> torch.Tensor:
        return self._data[..., 8]

    @property
    def k4(self) -> torch.Tensor:
        return self._data[..., 9]

    def pinhole(self):
        """True pinhole (identity distortion), used for undistort remaps."""
        return Pinhole(self._data[..., :6])

    @classmethod
    def from_dict(cls, param_dict: Dict[str, torch.Tensor]) -> "KB4":
        """Create a KB4 camera. ``vfov`` is the *angular* vertical field of view."""
        param_dict = dict(param_dict)
        for key, value in list(param_dict.items()):
            if not isinstance(value, torch.Tensor):
                param_dict[key] = torch.tensor(value)

        if "f" not in param_dict and "vfov" in param_dict:
            h = param_dict["height"].to(dtype=torch.get_default_dtype())
            theta = param_dict["vfov"].to(dtype=h.dtype) * 0.5
            if "dist" in param_dict:
                dist = param_dict["dist"].to(dtype=h.dtype)
                ks = [dist[..., i] for i in range(min(4, dist.shape[-1]))]
            else:
                ks = [
                    param_dict.get(name, torch.zeros_like(theta)).to(dtype=h.dtype)
                    for name in ("k1", "k2", "k3", "k4")
                ]
            while len(ks) < 4:
                ks.append(torch.zeros_like(theta))
            t2 = theta * theta
            t4 = t2 * t2
            poly = 1 + ks[0] * t2 + ks[1] * t4 + ks[2] * t4 * t2 + ks[3] * t4 * t4
            theta_d = (theta * poly).clamp(min=1e-6)
            param_dict["f"] = (h * 0.5) / theta_d
            param_dict.pop("vfov", None)

        return super().from_dict(param_dict)

    @property
    def vfov(self) -> torch.Tensor:
        """Angular vertical field of view in radians (KB / equidistant)."""
        r_d = (self.size[..., 1] * 0.5) / self.f[..., 1].clamp(min=self.eps)
        theta = self._undistort_theta(r_d.unsqueeze(-1)).squeeze(-1)
        return 2.0 * theta

    @property
    def hfov(self) -> torch.Tensor:
        """Angular horizontal field of view in radians (KB / equidistant)."""
        r_d = (self.size[..., 0] * 0.5) / self.f[..., 0].clamp(min=self.eps)
        theta = self._undistort_theta(r_d.unsqueeze(-1)).squeeze(-1)
        return 2.0 * theta

    def update_focal(self, delta: torch.Tensor, as_log: bool = False):
        """Update focal length, clamped to an angular FoV of roughly 15°–175°."""
        f = torch.exp(torch.log(self.f) + delta) if as_log else self.f + delta

        h = self.size[..., 1]
        min_f = (h / deg2rad(self.new_ones(self.shape[0]) * 175.0)).unsqueeze(-1).expand(-1, 2)
        max_f = (h / deg2rad(self.new_ones(self.shape[0]) * 15.0)).unsqueeze(-1).expand(-1, 2)
        f = f.clamp(min=min_f, max=max_f)

        fx = f[..., 1] * self.f[..., 0] / self.f[..., 1]
        f = torch.stack([fx, f[..., 1]], -1)
        return self.__class__(torch.cat([self.size, f, self.c, self.dist], -1))

    def update_dist(
        self,
        delta: torch.Tensor,
        dist_range: Tuple[float, float] = None,
    ):
        """Update k1–k4. ``delta`` has shape (..., 4)."""
        dist = self.dist + delta
        if dist_range is None:
            lo = dist.new_tensor(self._dist_min)
            hi = dist.new_tensor(self._dist_max)
            dist = dist.clamp(min=lo, max=hi)
        else:
            dist = dist.clamp(*dist_range)
        return self.__class__(torch.cat([self.size, self.f, self.c, dist], -1))

    @classmethod
    def distortion_is_valid(
        cls,
        dist: torch.Tensor,
        min_slope: float = 0.05,
        num_samples: int = 64,
    ) -> torch.Tensor:
        """Check that the KB radial mapping is positive and monotonic.

        A valid calibration must have both ``P(theta) > 0`` and
        ``d(theta * P(theta)) / dtheta > 0`` over the front hemisphere.
        Otherwise multiple incident angles can map to the same image radius,
        making KB undistortion ambiguous or numerically unstable.

        Args:
            dist: Distortion coefficients with shape ``(..., 4)``.
            min_slope: Smallest accepted value for P and its radial derivative.
            num_samples: Number of angles used to check the interval.

        Returns:
            A boolean tensor with shape ``dist.shape[:-1]``.
        """
        if dist.shape[-1] != 4:
            raise ValueError(f"Expected four KB coefficients, got shape {dist.shape}")

        theta = torch.linspace(0, cls._max_theta, num_samples, device=dist.device, dtype=dist.dtype)
        powers = dist.new_tensor([2, 4, 6, 8])
        terms = theta.unsqueeze(-1) ** powers
        weighted_terms = dist.unsqueeze(-2) * terms
        P = 1 + weighted_terms.sum(-1)
        Q = 1 + (weighted_terms * dist.new_tensor([3, 5, 7, 9])).sum(-1)
        return (
            torch.isfinite(P).all(-1)
            & torch.isfinite(Q).all(-1)
            & (P > min_slope).all(-1)
            & (Q > min_slope).all(-1)
        )

    def _k_broadcast(self, p2d: torch.Tensor):
        """Broadcast k1–k4 to (..., 1) so they match r / θ of shape (..., 1)."""
        extra = (1,) * (p2d.ndim - self.dist.ndim)
        k = self.dist.view(self.dist.shape[:-1] + extra + (4,))
        return k[..., 0:1], k[..., 1:2], k[..., 2:3], k[..., 3:4]

    def _poly_PQ(self, theta: torch.Tensor, p2d: torch.Tensor):
        """Return (P, Q, t2, t4, t6, t8, k's) for θ_d = θ P, Q = dθ_d/dθ."""
        k1, k2, k3, k4 = self._k_broadcast(p2d)
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        P = 1 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8
        Q = 1 + 3 * k1 * t2 + 5 * k2 * t4 + 7 * k3 * t6 + 9 * k4 * t8
        return P, Q, t2, t4, t6, t8, k1, k2, k3, k4

    def _undistort_theta(self, theta_d: torch.Tensor) -> torch.Tensor:
        """Invert θ_d = θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸) with Newton iterations."""
        theta = theta_d.clamp(min=0, max=self._max_theta)
        dummy = theta.expand(theta.shape[:-1] + (2,))
        for _ in range(self._newton_iters):
            P, Q, *_ = self._poly_PQ(theta, dummy)
            theta = theta - (theta * P - theta_d) / Q.clamp(min=1e-6)
            theta = theta.clamp(min=0, max=self._max_theta)
        return theta

    @autocast
    def check_valid(self, p2d: torch.Tensor) -> torch.Tensor:
        """Rays must stay in the front hemisphere (θ < π/2)."""
        r = torch.linalg.norm(p2d, dim=-1)
        return r < math.tan(self._max_theta)

    def distort(self, p2d: torch.Tensor, return_scale: bool = False) -> Tuple[torch.Tensor]:
        """Apply the Kannala-Brandt radial scale θ_d / r to pinhole coordinates."""
        r = torch.linalg.norm(p2d, dim=-1, keepdim=True)
        r_safe = r.clamp(min=self._eps_r)
        theta = torch.atan(r_safe)
        P, *_ = self._poly_PQ(theta, p2d)
        scale = torch.where(r < self._eps_r, torch.ones_like(r), (theta * P) / r_safe)

        if return_scale:
            return scale, None

        return p2d * scale, self.check_valid(p2d)

    def J_distort(self, p2d: torch.Tensor, wrt: str = "pts"):
        """Jacobian of the KB distortion."""
        r = torch.linalg.norm(p2d, dim=-1, keepdim=True)
        r_safe = r.clamp(min=self._eps_r)
        theta = torch.atan(r_safe)
        P, Q, t2, t4, t6, t8, k1, k2, k3, k4 = self._poly_PQ(theta, p2d)
        theta_d = theta * P
        dtheta_dr = 1.0 / (1.0 + r_safe * r_safe)

        if wrt == "scale2dist":
            J = torch.cat([theta * t2, theta * t4, theta * t6, theta * t8], -1) / r_safe
            return torch.where(r < self._eps_r, torch.zeros_like(J), J)

        if wrt == "scale2pts":
            dtheta_d_dr = dtheta_dr * Q
            alpha = (dtheta_d_dr * r_safe - theta_d) / (r_safe * r_safe)
            offset = alpha * (p2d / r_safe)
            return torch.where(r < self._eps_r, torch.zeros_like(p2d), offset)

        if wrt == "pts":
            scale = torch.where(r < self._eps_r, torch.ones_like(r), theta_d / r_safe)
            offset = self.J_distort(p2d, wrt="scale2pts")
            I = torch.eye(2, device=p2d.device, dtype=p2d.dtype).expand(p2d.shape[:-1] + (2, 2))
            return scale[..., None] * I + torch.einsum("...i,...j->...ij", p2d, offset)

        return super().J_distort(p2d, wrt)

    @autocast
    def undistort(self, p2d: torch.Tensor) -> Tuple[torch.Tensor]:
        """Invert KB: θ_d = ||p||, solve for θ, return tan(θ) · p / ||p||."""
        r_d = torch.linalg.norm(p2d, dim=-1, keepdim=True)
        r_d_safe = r_d.clamp(min=self._eps_r)
        theta = self._undistort_theta(r_d_safe)
        r = torch.tan(theta)
        scale = torch.where(r_d < self._eps_r, torch.ones_like(r_d), r / r_d_safe)

        # theta_d is a distorted radius and can legitimately exceed pi/2.
        # Validate the recovered incident angle and its reprojection instead.
        P, *_ = self._poly_PQ(theta, p2d)
        inversion_error = (theta * P - r_d).abs()
        tolerance = 1e-5 + 1e-4 * r_d
        valid = (
            (theta.squeeze(-1) < self._max_theta)
            & torch.isfinite(scale.squeeze(-1))
            & (inversion_error.squeeze(-1) <= tolerance.squeeze(-1))
        )
        return p2d * scale, valid

    @autocast
    def J_undistort(self, p2d: torch.Tensor, wrt: str = "pts") -> torch.Tensor:
        """Jacobian of KB undistortion via implicit differentiation of θ_d = θ P(θ)."""
        r_d = torch.linalg.norm(p2d, dim=-1, keepdim=True)
        r_d_safe = r_d.clamp(min=self._eps_r)
        theta = self._undistort_theta(r_d_safe)
        P, Q, t2, t4, t6, t8, k1, k2, k3, k4 = self._poly_PQ(theta, p2d)
        Q_safe = Q.clamp(min=1e-6)
        r = torch.tan(theta)
        dr_dtheta = 1.0 + r * r

        if wrt == "dist":
            dtheta_dk = torch.cat(
                [-(theta * t2), -(theta * t4), -(theta * t6), -(theta * t8)], -1
            ) / Q_safe
            dbeta_dk = (dr_dtheta / r_d_safe) * dtheta_dk
            J = torch.einsum("...i,...k->...ik", p2d, dbeta_dk)
            return torch.where((r_d < self._eps_r)[..., None], torch.zeros_like(J), J)

        if wrt == "pts":
            dr_drd = dr_dtheta / Q_safe
            beta = torch.where(r_d < self._eps_r, torch.ones_like(r_d), r / r_d_safe)
            dbeta_drd = (dr_drd * r_d_safe - r) / (r_d_safe * r_d_safe)
            dbeta_dp = dbeta_drd * (p2d / r_d_safe)
            I = torch.eye(2, device=p2d.device, dtype=p2d.dtype).expand(p2d.shape[:-1] + (2, 2))
            J = beta[..., None] * I + torch.einsum("...i,...j->...ij", p2d, dbeta_dp)
            J0 = dr_drd[..., None] * I
            return torch.where((r_d < self._eps_r)[..., None], J0, J)

        return super().J_undistort(p2d, wrt)

    def J_up_projection_offset(self, p2d: torch.Tensor, wrt: str = "uv") -> torch.Tensor:
        """Jacobian of offset = ∂scale/∂p."""
        r = torch.linalg.norm(p2d, dim=-1, keepdim=True)
        r_safe = r.clamp(min=self._eps_r)
        theta = torch.atan(r_safe)
        P, Q, t2, t4, t6, t8, k1, k2, k3, k4 = self._poly_PQ(theta, p2d)
        theta_d = theta * P
        dtheta_dr = 1.0 / (1.0 + r_safe * r_safe)
        d2theta_dr2 = -2.0 * r_safe / (1.0 + r_safe * r_safe) ** 2

        dQ_dtheta = 6 * k1 * theta + 20 * k2 * (theta * t2) + 42 * k3 * (theta * t4) + 72 * k4 * (
            theta * t6
        )
        dtheta_d_dr = dtheta_dr * Q
        d2theta_d_dr2 = d2theta_dr2 * Q + dtheta_dr * dQ_dtheta * dtheta_dr

        num = dtheta_d_dr * r_safe - theta_d
        alpha = num / (r_safe * r_safe)
        dalpha_dr = (r_safe * r_safe * d2theta_d_dr2 - 2.0 * num) / (r_safe**3)

        uh = p2d / r_safe
        I = torch.eye(2, device=p2d.device, dtype=p2d.dtype).expand(p2d.shape[:-1] + (2, 2))

        if wrt == "uv":
            J = (alpha / r_safe)[..., None] * I + (dalpha_dr - alpha / r_safe)[
                ..., None
            ] * torch.einsum("...i,...j->...ij", uh, uh)
            J0 = (2.0 * (k1 - 1.0 / 3.0))[..., None] * I
            return torch.where((r < self._eps_r)[..., None], J0, J)

        if wrt == "dist":
            dQ_dk = torch.cat([3 * t2, 5 * t4, 7 * t6, 9 * t8], -1)
            dtheta_d_dr_dk = dtheta_dr * dQ_dk
            dtheta_d_dk = torch.cat([theta * t2, theta * t4, theta * t6, theta * t8], -1)
            dalpha_dk = (dtheta_d_dr_dk * r_safe - dtheta_d_dk) / (r_safe * r_safe)
            J = torch.einsum("...i,...k->...ik", uh, dalpha_dk)
            return torch.where((r < self._eps_r)[..., None], torch.zeros_like(J), J)

        return super().J_up_projection_offset(p2d, wrt)


camera_models = {
    "pinhole": Pinhole,
    "radial": Radial,
    "simple_radial": SimpleRadial,
    "simple_divisional": SimpleDivisional,
    "kb4": KB4,
    "kannala_brandt": KB4,
}
