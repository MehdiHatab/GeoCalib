"""Implementation of pinhole, radial, divisional, and Kannala-Brandt (KB4) camera models."""

import math
from abc import abstractmethod
from typing import Dict, Optional, Tuple, Union

import torch
from torch.func import jacfwd, vmap
from torch.nn import functional as F

from geocalib.gravity import Gravity
from geocalib.misc import TensorWrapper, autocast
from geocalib.utils import deg2rad, focal2fov, fov2focal, rad2rotmat

# flake8: noqa: E741
# mypy: ignore-errors


class BaseCamera(TensorWrapper):
    """Camera tensor class."""

    eps = 1e-3

    @autocast
    def __init__(self, data: torch.Tensor):
        """Camera parameters with shape (..., {w, h, fx, fy, cx, cy, *dist}).

        Tensor convention: (..., {w, h, fx, fy, cx, cy, pitch, roll, *dist}) where
        - w, h: image size in pixels
        - fx, fy: focal lengths in pixels
        - cx, cy: principal points in normalized image coordinates
        - dist: distortion parameters

        Args:
            data (torch.Tensor): Camera parameters with shape (..., {6, 7, 8, 9, 10}).
        """
        # w, h, fx, fy, cx, cy, *dist  (pad legacy 6/7-param tensors to 8)
        assert data.shape[-1] >= 6, data.shape
        if data.shape[-1] < 8:
            pad = data.new_zeros(data.shape[:-1] + (8 - data.shape[-1],))
            data = torch.cat([data, pad], -1)
        super().__init__(data)

    @classmethod
    def num_dist_params(cls) -> int:
        """Number of distortion parameters (0 for pinhole)."""
        return 0

    @classmethod
    @abstractmethod
    def name(cls) -> str:
        """Name of the camera model."""

    @classmethod
    def from_dict(cls, param_dict: Dict[str, torch.Tensor]) -> "BaseCamera":
        """Create a Camera object from a dictionary of parameters.

        Args:
            param_dict (Dict[str, torch.Tensor]): Dictionary of parameters.

        Returns:
            Camera: Camera object.
        """
        for key, value in param_dict.items():
            if not isinstance(value, torch.Tensor):
                param_dict[key] = torch.tensor(value)

        h, w = param_dict["height"], param_dict["width"]
        cx, cy = param_dict.get("cx", w / 2), param_dict.get("cy", h / 2)

        if "f" in param_dict:
            f = param_dict["f"]
        elif "vfov" in param_dict:
            vfov = param_dict["vfov"]
            f = fov2focal(vfov, h)
        else:
            raise ValueError("Focal length or vertical field of view must be provided.")

        if "dist" in param_dict:
            dist = param_dict["dist"]
            ks = [dist[..., i] for i in range(dist.shape[-1])]
        elif "k1_hat" in param_dict:
            ks = [param_dict["k1_hat"] * (f / h) ** 2]
            if "k2" in param_dict:
                ks.append(param_dict["k2"])
        else:
            ks = []
            for name in ("k1", "k2", "k3", "k4"):
                if name in param_dict:
                    ks.append(param_dict[name])

        # Pad to this model's coefficient count, but keep the historical 8-wide layout
        # (k1, k2) for pinhole / 1-2 parameter models.
        n_dist = max(cls.num_dist_params(), 2)
        zeros = torch.zeros_like(f)
        while len(ks) < n_dist:
            ks.append(zeros)
        ks = ks[:n_dist]

        fx, fy = f, f
        if "scales" in param_dict:
            fx = fx * param_dict["scales"][..., 0] / param_dict["scales"][..., 1]

        params = torch.stack([w, h, fx, fy, cx, cy, *ks], dim=-1)
        return cls(params)

    def pinhole(self):
        """Return the pinhole camera model."""
        return self.__class__(self._data[..., :6])

    @property
    def size(self) -> torch.Tensor:
        """Size (width height) of the images, with shape (..., 2)."""
        return self._data[..., :2]

    @property
    def f(self) -> torch.Tensor:
        """Focal lengths (fx, fy) with shape (..., 2)."""
        return self._data[..., 2:4]

    @property
    def vfov(self) -> torch.Tensor:
        """Vertical field of view in radians."""
        return focal2fov(self.f[..., 1], self.size[..., 1])

    @property
    def hfov(self) -> torch.Tensor:
        """Horizontal field of view in radians."""
        return focal2fov(self.f[..., 0], self.size[..., 0])

    @property
    def c(self) -> torch.Tensor:
        """Principal points (cx, cy) with shape (..., 2)."""
        return self._data[..., 4:6]

    @property
    def K(self) -> torch.Tensor:
        """Returns the self intrinsic matrix with shape (..., 3, 3)."""
        shape = self.shape + (3, 3)
        K = self._data.new_zeros(shape)
        K[..., 0, 0] = self.f[..., 0]
        K[..., 1, 1] = self.f[..., 1]
        K[..., 0, 2] = self.c[..., 0]
        K[..., 1, 2] = self.c[..., 1]
        K[..., 2, 2] = 1
        return K

    def update_focal(self, delta: torch.Tensor, as_log: bool = False):
        """Update the self parameters after changing the focal length."""
        f = torch.exp(torch.log(self.f) + delta) if as_log else self.f + delta

        # clamp focal length to a reasonable range for stability during training
        min_f = fov2focal(self.new_ones(self.shape[0]) * deg2rad(150), self.size[..., 1])
        max_f = fov2focal(self.new_ones(self.shape[0]) * deg2rad(5), self.size[..., 1])
        min_f = min_f.unsqueeze(-1).expand(-1, 2)
        max_f = max_f.unsqueeze(-1).expand(-1, 2)
        f = f.clamp(min=min_f, max=max_f)

        # make sure focal ration stays the same (avoid inplace operations)
        fx = f[..., 1] * self.f[..., 0] / self.f[..., 1]
        f = torch.stack([fx, f[..., 1]], -1)

        dist = self.dist if hasattr(self, "dist") else self.new_zeros(self.f.shape)
        return self.__class__(torch.cat([self.size, f, self.c, dist], -1))

    def scale(self, scales: Union[float, int, Tuple[Union[float, int]]]):
        """Update the self parameters after resizing an image."""
        scales = (scales, scales) if isinstance(scales, (int, float)) else scales
        s = scales if isinstance(scales, torch.Tensor) else self.new_tensor(scales)

        dist = self.dist if hasattr(self, "dist") else self.new_zeros(self.f.shape)
        return self.__class__(torch.cat([self.size * s, self.f * s, self.c * s, dist], -1))

    def crop(self, pad: Tuple[float]):
        """Update the self parameters after cropping an image."""
        pad = pad if isinstance(pad, torch.Tensor) else self.new_tensor(pad)
        size = self.size + pad.to(self.size)
        c = self.c + pad.to(self.c) / 2

        dist = self.dist if hasattr(self, "dist") else self.new_zeros(self.f.shape)
        return self.__class__(torch.cat([size, self.f, c, dist], -1))

    @autocast
    def in_image(self, p2d: torch.Tensor):
        """Check if 2D points are within the image boundaries."""
        assert p2d.shape[-1] == 2
        size = self.size.unsqueeze(-2)
        return torch.all((p2d >= 0) & (p2d <= (size - 1)), -1)

    @autocast
    def project(self, p3d: torch.Tensor) -> Tuple[torch.Tensor]:
        """Project 3D points into the self plane and check for visibility.
        2D point [x', y']
        3D point [x, y, z]
        [x', y'] = [x/z, y/z]
        """
        z = p3d[..., -1]
        valid = z > self.eps
        z = z.clamp(min=self.eps)
        p2d = p3d[..., :-1] / z.unsqueeze(-1)
        return p2d, valid

    def J_project(self, p3d: torch.Tensor):
        """Jacobian of the projection function.
        2D point [x', y']
        3D point [x, y, z]
        [x', y'] = [x/z, y/z]
        J = [dx'/dx, dx'/dy, dx'/dz] = [1/z, 0, -x/z^2]
            [dy'/dx, dy'/dy, dy'/dx] = [0, 1/z, -y/z^2]
        """
        x, y, z = p3d[..., 0], p3d[..., 1], p3d[..., 2]
        zero = torch.zeros_like(z)
        z = z.clamp(min=self.eps)
        J = torch.stack([1 / z, zero, -x / z**2, zero, 1 / z, -y / z**2], dim=-1)
        J = J.reshape(p3d.shape[:-1] + (2, 3))
        return J  # N x 2 x 3

    def undo_scale_crop(self, data: Dict[str, torch.Tensor]):
        """Undo transforms done during scaling and cropping."""
        camera = self.crop(-data["crop_pad"]) if "crop_pad" in data else self
        return camera.scale(1.0 / data["scales"])

    @abstractmethod
    def distort(self, pts: torch.Tensor, return_scale: bool = False) -> Tuple[torch.Tensor]:
        """Distort normalized 2D coordinates and check for validity of the distortion model."""
        raise NotImplementedError("distort() must be implemented.")

    def J_distort(self, p2d: torch.Tensor, wrt: str = "pts") -> torch.Tensor:
        """Jacobian of the distortion function."""
        if wrt == "scale2pts":  # (..., 2)
            J = [
                vmap(jacfwd(lambda x: self[idx].distort(x, return_scale=True)[0]))(p2d[idx])[None]
                for idx in range(p2d.shape[0])
            ]

            return torch.cat(J, dim=0).squeeze(-3, -2)

        elif wrt == "scale2dist":  # (..., 1)
            J = []
            for idx in range(p2d.shape[0]):  # loop to batch pts dimension

                def func(x):
                    params = torch.cat([self._data[idx, :6], x[None]], -1)
                    return self.__class__(params).distort(p2d[idx], return_scale=True)[0]

                J.append(vmap(jacfwd(func))(self[idx].dist))

            return torch.cat(J, dim=0)

        else:
            raise NotImplementedError(f"Jacobian not implemented for wrt={wrt}")

    @abstractmethod
    def undistort(self, pts: torch.Tensor) -> Tuple[torch.Tensor]:
        """Undistort normalized 2D coordinates and check for validity of the distortion model."""
        raise NotImplementedError("undistort() must be implemented.")

    def J_undistort(self, p2d: torch.Tensor, wrt: str = "pts") -> torch.Tensor:
        """Jacobian of the undistortion function."""
        if wrt == "pts":  # (..., 2, 2)
            J = [
                vmap(jacfwd(lambda x: self[idx].undistort(x)[0]))(p2d[idx])[None]
                for idx in range(p2d.shape[0])
            ]

            return torch.cat(J, dim=0).squeeze(-3)

        elif wrt == "dist":  # (..., 1)
            J = []
            for batch_idx in range(p2d.shape[0]):  # loop to batch pts dimension

                def func(x):
                    params = torch.cat([self._data[batch_idx, :6], x[None]], -1)
                    return self.__class__(params).undistort(p2d[batch_idx])[0]

                J.append(vmap(jacfwd(func))(self[batch_idx].dist))

            return torch.cat(J, dim=0)
        else:
            raise NotImplementedError(f"Jacobian not implemented for wrt={wrt}")

    @autocast
    def up_projection_offset(self, p2d: torch.Tensor) -> torch.Tensor:
        """Compute the offset for the up-projection."""
        return self.J_distort(p2d, wrt="scale2pts")  # (B, N, 2)

    def J_up_projection_offset(self, p2d: torch.Tensor, wrt: str = "uv") -> torch.Tensor:
        """Jacobian of the distortion offset for up-projection."""
        if wrt == "uv":  # (B, N, 2, 2)
            J = [
                vmap(jacfwd(lambda x: self[idx].up_projection_offset(x)[0, 0]))(p2d[idx])[None]
                for idx in range(p2d.shape[0])
            ]

            return torch.cat(J, dim=0)

        elif wrt == "dist":  # (B, N, 2)
            J = []
            for batch_idx in range(p2d.shape[0]):  # loop to batch pts dimension

                def func(x):
                    params = torch.cat([self._data[batch_idx, :6], x[None]], -1)[None]
                    return self.__class__(params).up_projection_offset(p2d[batch_idx][None])

                J.append(vmap(jacfwd(func))(self[batch_idx].dist))

            return torch.cat(J, dim=0).squeeze(1)
        else:
            raise NotImplementedError(f"Jacobian not implemented for wrt={wrt}")

    @autocast
    def denormalize(self, p2d: torch.Tensor) -> torch.Tensor:
        """Convert normalized 2D coordinates into pixel coordinates."""
        return p2d * self.f.unsqueeze(-2) + self.c.unsqueeze(-2)

    def J_denormalize(self):
        """Jacobian of the denormalization function."""
        return torch.diag_embed(self.f)  # ..., 2 x 2

    @autocast
    def normalize(self, p2d: torch.Tensor) -> torch.Tensor:
        """Convert pixel coordinates into normalized 2D coordinates."""
        return (p2d - self.c.unsqueeze(-2)) / (self.f.unsqueeze(-2))

    def J_normalize(self, p2d: torch.Tensor, wrt: str = "f"):
        """Jacobian of the normalization function."""
        # ... x N x 2 x 2
        if wrt == "f":
            J_f = -(p2d - self.c.unsqueeze(-2)) / ((self.f.unsqueeze(-2)) ** 2)
            return torch.diag_embed(J_f)
        elif wrt == "pts":
            J_pts = 1 / self.f
            return torch.diag_embed(J_pts)
        else:
            raise NotImplementedError(f"Jacobian not implemented for wrt={wrt}")

    def pixel_coordinates(self) -> torch.Tensor:
        """Pixel coordinates in self frame.

        Returns:
            torch.Tensor: Pixel coordinates as a tensor of shape (B, h * w, 2).
        """
        w, h = self.size[0].unbind(-1)
        h, w = h.round().to(int), w.round().to(int)

        # create grid
        x = torch.arange(0, w, dtype=self.dtype, device=self.device)
        y = torch.arange(0, h, dtype=self.dtype, device=self.device)
        x, y = torch.meshgrid(x, y, indexing="xy")
        xy = torch.stack((x, y), dim=-1).reshape(-1, 2)  # shape (h * w, 2)

        # add batch dimension (normalize() would broadcast but we make it explicit)
        B = self.shape[0]
        xy = xy.unsqueeze(0).expand(B, -1, -1)  # if B > 0 else xy

        return xy.to(self.device).to(self.dtype)

    @autocast
    def pixel_bearing_many(self, p3d: torch.Tensor) -> torch.Tensor:
        """Get the bearing vectors of pixel coordinates by normalizing them."""
        return F.normalize(p3d, dim=-1)

    @autocast
    def world2image(self, p3d: torch.Tensor) -> Tuple[torch.Tensor]:
        """Transform 3D points into 2D pixel coordinates."""
        p2d, visible = self.project(p3d)
        p2d, mask = self.distort(p2d)
        p2d = self.denormalize(p2d)
        valid = visible & mask & self.in_image(p2d)
        return p2d, valid

    @autocast
    def J_world2image(self, p3d: torch.Tensor):
        """Jacobian of the world2image function."""
        p2d_proj, valid = self.project(p3d)

        J_dnorm = self.J_denormalize()
        J_dist = self.J_distort(p2d_proj)
        J_proj = self.J_project(p3d)

        J = torch.einsum("...ij,...jk,...kl->...il", J_dnorm, J_dist, J_proj)
        return J, valid

    @autocast
    def image2world(self, p2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transform point in the image plane to 3D world coordinates."""
        p2d = self.normalize(p2d)
        p2d, valid = self.undistort(p2d)
        ones = p2d.new_ones(p2d.shape[:-1] + (1,))
        p3d = torch.cat([p2d, ones], -1)
        return p3d, valid

    @autocast
    def J_image2world(self, p2d: torch.Tensor, wrt: str = "f") -> Tuple[torch.Tensor, torch.Tensor]:
        """Jacobian of the image2world function."""
        if wrt == "dist":
            p2d_norm = self.normalize(p2d)
            return self.J_undistort(p2d_norm, wrt)
        elif wrt == "f":
            J_norm2f = self.J_normalize(p2d, wrt)
            p2d_norm = self.normalize(p2d)
            J_dist2norm = self.J_undistort(p2d_norm, "pts")

            return torch.einsum("...ij,...jk->...ik", J_dist2norm, J_norm2f)
        else:
            raise ValueError(f"Unknown wrt: {wrt}")

    @autocast
    def undistort_image(self, img: torch.Tensor) -> torch.Tensor:
        """Undistort an image using the distortion model."""
        assert self.shape[0] == 1, "Batch size must be 1."
        W, H = self.size.unbind(-1)
        H, W = H.int().item(), W.int().item()

        x, y = torch.meshgrid(torch.arange(0, W), torch.arange(0, H), indexing="xy")
        coords = torch.stack((x, y), dim=-1).reshape(-1, 2)

        p3d, _ = self.pinhole().image2world(coords.to(self.device).to(self.dtype))
        p2d, _ = self.world2image(p3d)

        mapx, mapy = p2d[..., 0].reshape((1, H, W)), p2d[..., 1].reshape((1, H, W))
        grid = torch.stack((mapx, mapy), dim=-1)
        grid = 2.0 * grid / torch.tensor([W - 1, H - 1]).to(grid) - 1
        return F.grid_sample(img, grid, align_corners=True)

    def get_img_from_pano(
        self,
        pano_img: torch.Tensor,
        gravity: Gravity,
        yaws: torch.Tensor = 0.0,
        resize_factor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Render an image from a panorama.

        Args:
            pano_img (torch.Tensor): Panorama image of shape (3, H, W) in [0, 1].
            gravity (Gravity): Gravity direction of the camera.
            yaws (torch.Tensor | list, optional): Yaw angle in radians. Defaults to 0.0.
            resize_factor (torch.Tensor, optional): Resize the panorama to be a multiple of the
            field of view. Defaults to 1.

        Returns:
            torch.Tensor: Image rendered from the panorama.
        """
        B = self.shape[0]
        if B > 0:
            assert self.size[..., 0].unique().shape[0] == 1, "All images must have the same width."
            assert self.size[..., 1].unique().shape[0] == 1, "All images must have the same height."

        w, h = self.size[0].unbind(-1)
        h, w = h.round().to(int), w.round().to(int)

        if isinstance(yaws, (int, float)):
            yaws = [yaws]
        if isinstance(resize_factor, (int, float)):
            resize_factor = [resize_factor]

        yaws = (
            yaws.to(self.dtype).to(self.device)
            if isinstance(yaws, torch.Tensor)
            else self.new_tensor(yaws)
        )

        if isinstance(resize_factor, torch.Tensor):
            resize_factor = resize_factor.to(self.dtype).to(self.device)
        elif resize_factor is not None:
            resize_factor = self.new_tensor(resize_factor)

        assert isinstance(pano_img, torch.Tensor), "Panorama image must be a torch.Tensor."
        pano_img = pano_img if pano_img.dim() == 4 else pano_img.unsqueeze(0)  # B x 3 x H x W

        pano_imgs = []
        for i, yaw in enumerate(yaws):
            if resize_factor is not None:
                # resize the panorama such that the fov of the panorama has the same height as the
                # image
                vfov = self.vfov[i] if B != 0 else self.vfov
                scale = torch.pi / float(vfov) * float(h) / pano_img.shape[-2] * resize_factor[i]
                pano_shape = (int(pano_img.shape[-2] * scale), int(pano_img.shape[-1] * scale))

                mode = "bicubic" if scale >= 1 else "area"
                resized_pano = F.interpolate(pano_img, size=pano_shape, mode=mode)
                # clamp as bicubic interpolation can over- or under-shoot
                resized_pano = resized_pano.clamp(pano_img.min(), pano_img.max())
            else:
                # make sure to copy: resized_pano = pano_img
                resized_pano = pano_img
                pano_shape = pano_img.shape[-2:][::-1]

            pano_imgs.append((resized_pano, pano_shape))

        xy = self.pixel_coordinates()
        uv1, _ = self.image2world(xy)
        bearings = self.pixel_bearing_many(uv1)

        # rotate bearings
        R_yaw = rad2rotmat(self.new_zeros(yaw.shape), self.new_zeros(yaw.shape), yaws)
        rotated_bearings = bearings @ gravity.R @ R_yaw

        # spherical coordinates
        lon = torch.atan2(rotated_bearings[..., 0], rotated_bearings[..., 2])
        lat = torch.atan2(
            rotated_bearings[..., 1], torch.norm(rotated_bearings[..., [0, 2]], dim=-1)
        )

        images = []
        for idx, (resized_pano, pano_shape) in enumerate(pano_imgs):
            min_lon, max_lon = -torch.pi, torch.pi
            min_lat, max_lat = -torch.pi / 2.0, torch.pi / 2.0
            min_x, max_x = 0, pano_shape[0] - 1.0
            min_y, max_y = 0, pano_shape[1] - 1.0

            # map Spherical Coordinates to Panoramic Coordinates
            nx = (lon[idx] - min_lon) / (max_lon - min_lon) * (max_x - min_x) + min_x
            ny = (lat[idx] - min_lat) / (max_lat - min_lat) * (max_y - min_y) + min_y

            # reshape and cast to numpy for remap
            mapx, mapy = nx.reshape((1, h, w)), ny.reshape((1, h, w))

            grid = torch.stack((mapx, mapy), dim=-1)  # Add batch dimension
            # Normalize to [-1, 1]
            grid = 2.0 * grid / torch.tensor([pano_shape[-2] - 1, pano_shape[-1] - 1]).to(grid) - 1
            # Apply grid sample
            image = F.grid_sample(resized_pano, grid, align_corners=True)
            images.append(image)

        return torch.concatenate(images, 0) if B > 0 else images[0]

    def __repr__(self):
        """Print the Camera object."""
        return f"{self.__class__.__name__} {self.shape} {self.dtype} {self.device}"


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
    # Per-coefficient clamps used by the LM update (higher orders are less observable).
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
        # f ≈ (h/2) / (vfov/2) = h / vfov  for the equidistant (k=0) model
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
        # Dummy p2d used only to broadcast k's against theta's trailing dim.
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
        """Jacobian of the KB distortion.

        scale = θ_d / r,  θ = atan(r),  θ_d = θ P(θ).
        """
        r = torch.linalg.norm(p2d, dim=-1, keepdim=True)
        r_safe = r.clamp(min=self._eps_r)
        theta = torch.atan(r_safe)
        P, Q, t2, t4, t6, t8, k1, k2, k3, k4 = self._poly_PQ(theta, p2d)
        theta_d = theta * P
        dtheta_dr = 1.0 / (1.0 + r_safe * r_safe)

        if wrt == "scale2dist":
            # ∂scale/∂k_i = θ^{2i+1} / r
            J = torch.cat([theta * t2, theta * t4, theta * t6, theta * t8], -1) / r_safe
            return torch.where(r < self._eps_r, torch.zeros_like(J), J)

        if wrt == "scale2pts":
            # α = dscale/dr, offset = α · p / r
            dtheta_d_dr = dtheta_dr * Q
            alpha = (dtheta_d_dr * r_safe - theta_d) / (r_safe * r_safe)
            offset = alpha * (p2d / r_safe)
            return torch.where(r < self._eps_r, torch.zeros_like(p2d), offset)

        if wrt == "pts":
            # p' = scale p  ⇒  J = scale I + p ⊗ (∂scale/∂p)^T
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
        # Keep every validity term at shape (..., N); combining (..., N, 1)
        # with (..., N) would broadcast to (..., N, N) and exhaust memory.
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
        dr_dtheta = 1.0 + r * r  # sec²(θ)

        if wrt == "dist":
            # dθ/dk_i = -θ^{2i+1} / Q,  p = (r/r_d) p_d
            dtheta_dk = torch.cat(
                [-(theta * t2), -(theta * t4), -(theta * t6), -(theta * t8)], -1
            ) / Q_safe
            dbeta_dk = (dr_dtheta / r_d_safe) * dtheta_dk  # (..., 4)
            J = torch.einsum("...i,...k->...ik", p2d, dbeta_dk)
            return torch.where((r_d < self._eps_r)[..., None], torch.zeros_like(J), J)

        if wrt == "pts":
            # β = r / r_d,  p = β p_d
            # dr/dr_d = (dr/dθ)(dθ/dθ_d) = sec²(θ) / Q
            dr_drd = dr_dtheta / Q_safe
            beta = torch.where(r_d < self._eps_r, torch.ones_like(r_d), r / r_d_safe)
            dbeta_drd = (dr_drd * r_d_safe - r) / (r_d_safe * r_d_safe)
            dbeta_dp = dbeta_drd * (p2d / r_d_safe)  # (..., 2)
            I = torch.eye(2, device=p2d.device, dtype=p2d.dtype).expand(p2d.shape[:-1] + (2, 2))
            J = beta[..., None] * I + torch.einsum("...i,...j->...ij", p2d, dbeta_dp)
            J0 = dr_drd[..., None] * I
            return torch.where((r_d < self._eps_r)[..., None], J0, J)

        return super().J_undistort(p2d, wrt)

    def J_up_projection_offset(self, p2d: torch.Tensor, wrt: str = "uv") -> torch.Tensor:
        """Jacobian of offset = ∂scale/∂p.

        With α = dscale/dr and û = p/r:
            offset = α û
            ∂offset/∂p = (α/r) I + (dα/dr − α/r) û ûᵀ
        """
        r = torch.linalg.norm(p2d, dim=-1, keepdim=True)
        r_safe = r.clamp(min=self._eps_r)
        theta = torch.atan(r_safe)
        P, Q, t2, t4, t6, t8, k1, k2, k3, k4 = self._poly_PQ(theta, p2d)
        theta_d = theta * P
        dtheta_dr = 1.0 / (1.0 + r_safe * r_safe)
        d2theta_dr2 = -2.0 * r_safe / (1.0 + r_safe * r_safe) ** 2

        # Q = dθ_d/dθ,  dQ/dθ = 6 k1 θ + 20 k2 θ³ + 42 k3 θ⁵ + 72 k4 θ⁷
        dQ_dtheta = 6 * k1 * theta + 20 * k2 * (theta * t2) + 42 * k3 * (theta * t4) + 72 * k4 * (
            theta * t6
        )
        dtheta_d_dr = dtheta_dr * Q
        d2theta_d_dr2 = d2theta_dr2 * Q + dtheta_dr * dQ_dtheta * dtheta_dr

        # α = (dθ_d/dr · r − θ_d) / r²
        num = dtheta_d_dr * r_safe - theta_d
        alpha = num / (r_safe * r_safe)
        # dα/dr = (r² d²θ_d/dr² − 2 num) / r³
        dalpha_dr = (r_safe * r_safe * d2theta_d_dr2 - 2.0 * num) / (r_safe**3)

        uh = p2d / r_safe
        I = torch.eye(2, device=p2d.device, dtype=p2d.dtype).expand(p2d.shape[:-1] + (2, 2))

        if wrt == "uv":
            # At r=0: scale = 1 + (k1 − 1/3) r² + O(r⁴) ⇒ J = 2(k1 − 1/3) I
            J = (alpha / r_safe)[..., None] * I + (dalpha_dr - alpha / r_safe)[
                ..., None
            ] * torch.einsum("...i,...j->...ij", uh, uh)
            J0 = (2.0 * (k1 - 1.0 / 3.0))[..., None] * I
            return torch.where((r < self._eps_r)[..., None], J0, J)

        if wrt == "dist":
            # ∂α/∂k_i = [ (dθ/dr)(2i+1) θ^{2i} · r − θ^{2i+1} ] / r²
            # then ∂offset/∂k_i = (∂α/∂k_i) û
            dQ_dk = torch.cat([3 * t2, 5 * t4, 7 * t6, 9 * t8], -1)  # (..., 4)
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
