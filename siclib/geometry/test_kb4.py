"""Unit tests for the Kannala-Brandt (KB4) camera model."""

import unittest

import torch
from torch.func import jacfwd, vmap

from geocalib.camera import KB4 as InferenceKB4
from siclib.geometry.camera import KB4, Pinhole, camera_models
from siclib.geometry.gravity import Gravity
from siclib.geometry.perspective_fields import get_perspective_field
from siclib.utils.conversions import deg2rad

# mypy: ignore-errors

H, W = 160, 160
K = [0.04, -0.015, 0.006, -0.002]


def _camera(k=None, vfov_deg=90.0, h=H, w=W):
    k = K if k is None else k
    return KB4.from_dict(
        {
            "height": [h],
            "width": [w],
            "vfov": [deg2rad(vfov_deg)],
            "k1": [k[0]],
            "k2": [k[1]],
            "k3": [k[2]],
            "k4": [k[3]],
        }
    ).float()


class TestKB4Model(unittest.TestCase):
    def test_registered(self):
        self.assertIs(camera_models["kb4"], KB4)
        self.assertIs(camera_models["kannala_brandt"], KB4)
        self.assertEqual(KB4.num_dist_params(), 4)
        self.assertEqual(KB4.name(), "kb4")

    def test_layout_and_from_dict(self):
        cam = _camera()
        self.assertEqual(cam._data.shape[-1], 10)
        self.assertEqual(cam.dist.shape[-1], 4)
        # Angular vfov round-trips through from_dict.
        self.assertTrue(torch.allclose(cam.vfov, cam.new_tensor([deg2rad(90.0)]), atol=1e-3))

    def test_k0_is_equidistant_not_pinhole(self):
        cam = _camera(k=[0, 0, 0, 0], vfov_deg=100.0)
        xy = torch.tensor([[[40.0, 20.0]]])  # offset from center
        pin = Pinhole(cam._data[..., :6])
        p_kb, _ = cam.image2world(xy)
        p_pin, _ = pin.image2world(xy)
        # Equidistant undistort is not the identity, so the rays must differ.
        self.assertFalse(torch.allclose(p_kb[..., :2], p_pin[..., :2], atol=1e-3))

    def test_distort_undistort_roundtrip(self):
        cam = _camera()
        # Normalized pinhole coords well inside the front hemisphere.
        pts = torch.tensor(
            [[[0.0, 0.0], [0.2, -0.1], [0.5, 0.3], [-0.4, 0.6], [0.05, 0.8]]]
        ).float()
        dist, valid = cam.distort(pts)
        back, valid_u = cam.undistort(dist)
        self.assertTrue(valid.all() and valid_u.all())
        self.assertTrue(torch.allclose(back, pts, atol=1e-4, rtol=1e-4), (back - pts).abs().max())

    def test_world2image_image2world_roundtrip(self):
        cam = _camera(vfov_deg=80.0)
        # Front-hemisphere rays.
        rays = torch.tensor([[[0.0, 0.0, 1.0], [0.3, -0.2, 1.0], [-0.4, 0.5, 1.2]]]).float()
        pix, vis = cam.world2image(rays)
        back, valid = cam.image2world(pix)
        self.assertTrue(vis.all() and valid.all())
        # Compare directions.
        rays_n = torch.nn.functional.normalize(rays, dim=-1)
        back_n = torch.nn.functional.normalize(back, dim=-1)
        self.assertTrue(torch.allclose(rays_n, back_n, atol=1e-4), (rays_n - back_n).abs().max())

    def test_center_scale_is_one(self):
        cam = _camera()
        z = torch.zeros(1, 4, 2)
        scale, _ = cam.distort(z, return_scale=True)
        self.assertTrue(torch.allclose(scale, torch.ones_like(scale), atol=1e-6))

    def test_batched_undistort_validity_shape(self):
        batch_size, num_points = 8, 17
        cam = KB4(_camera()._data.expand(batch_size, -1).clone())
        points = torch.rand(batch_size, num_points, 2) - 0.5
        distorted, _ = cam.distort(points)
        undistorted, valid = cam.undistort(distorted)
        self.assertEqual(valid.shape, (batch_size, num_points))
        self.assertTrue(valid.all())
        self.assertTrue(torch.allclose(undistorted, points, atol=1e-4, rtol=1e-4))

    def test_valid_distorted_radius_can_exceed_half_pi(self):
        cam = _camera(k=[0.1, 0.03, 0.0, 0.0])
        theta = torch.tensor(1.4)
        point = torch.tensor([[[torch.tan(theta), 0.0]]])
        distorted, _ = cam.distort(point)
        self.assertGreater(distorted.norm(dim=-1).item(), torch.pi / 2)
        undistorted, valid = cam.undistort(distorted)
        self.assertTrue(valid.all())
        self.assertTrue(torch.allclose(undistorted, point, atol=1e-3, rtol=1e-4))

    def test_distortion_validity_rejects_folded_mapping(self):
        coefficients = torch.tensor(
            [
                K,
                [0.0179, -0.0170, -0.0334, 0.00108],
            ]
        )
        valid = KB4.distortion_is_valid(coefficients)
        self.assertTrue(valid[0])
        self.assertFalse(valid[1])

    def test_batched_panorama_render(self):
        batch_size, height, width = 8, 24, 24
        cam = KB4.from_dict(
            {
                "height": torch.full((batch_size,), height),
                "width": torch.full((batch_size,), width),
                "vfov": torch.linspace(deg2rad(65.0), deg2rad(115.0), batch_size),
                "dist": torch.tensor(K).expand(batch_size, -1),
            }
        ).float()
        gravity = Gravity.from_rp(torch.zeros(batch_size), torch.zeros(batch_size))
        panorama = torch.rand(3, 48, 96)
        images = cam.get_img_from_pano(
            panorama,
            gravity,
            yaws=torch.linspace(0, 2 * torch.pi, batch_size + 1)[:-1],
            resize_factor=torch.ones(batch_size),
        )
        self.assertEqual(images.shape, (batch_size, 3, height, width))
        self.assertTrue(torch.isfinite(images).all())

    def test_inference_camera_dense_grid_does_not_expand_validity_mask(self):
        height, width = 32, 32
        cam = InferenceKB4.from_dict(
            {
                "height": [height],
                "width": [width],
                "vfov": [deg2rad(100.0)],
                "dist": [K],
            }
        ).float()
        rays, valid = cam.image2world(cam.pixel_coordinates())
        self.assertEqual(rays.shape, (1, height * width, 3))
        self.assertEqual(valid.shape, (1, height * width))
        self.assertTrue(torch.isfinite(rays).all())


class TestKB4Jacobians(unittest.TestCase):
    eps = 5e-3

    def _close(self, J, J_auto, name):
        self.assertTrue(torch.isfinite(J).all(), f"{name}: nan in analytical")
        self.assertTrue(torch.isfinite(J_auto).all(), f"{name}: nan in autodiff")
        max_diff = (J - J_auto).abs().max()
        self.assertTrue(
            torch.allclose(J, J_auto, atol=self.eps, rtol=1e-3),
            f"{name}: max diff {max_diff:.4e}\nJ={J[0, :2]}\nA={J_auto[0, :2]}",
        )

    def test_J_scale2pts(self):
        cam = _camera()
        uv = cam.normalize(cam.pixel_coordinates())
        J = cam.J_distort(uv, "scale2pts")

        def fn(p):
            return cam.distort(p[None], return_scale=True)[0][0, 0]

        J_auto = vmap(jacfwd(fn))(uv[0])
        self._close(J[0], J_auto, "scale2pts")

    def test_J_scale2dist(self):
        cam = _camera()
        uv = cam.normalize(cam.pixel_coordinates())
        J = cam.J_distort(uv, "scale2dist")

        def fn(dist):
            params = torch.cat([cam._data[0, :6], dist], -1)
            return KB4(params[None]).distort(uv, return_scale=True)[0][0]

        J_auto = jacfwd(fn)(cam.dist[0]).permute(1, 0, 2).squeeze(0)
        # jacfwd over dist (4,) of output (N, 1) -> (N, 1, 4)
        J_auto = jacfwd(fn)(cam.dist[0]).squeeze(-2)
        self._close(J[0], J_auto, "scale2dist")

    def test_J_undistort_pts(self):
        cam = _camera()
        uv = cam.normalize(cam.pixel_coordinates())
        J = cam.J_undistort(uv, "pts")

        def fn(p):
            return cam.undistort(p.view(1, 1, 2))[0][0, 0]

        J_auto = vmap(jacfwd(fn))(uv[0])
        self._close(J[0], J_auto, "undistort_pts")

    def test_J_undistort_dist(self):
        cam = _camera()
        uv = cam.normalize(cam.pixel_coordinates())
        J = cam.J_undistort(uv, "dist")

        def fn(dist):
            params = torch.cat([cam._data[0, :6], dist], -1)
            return KB4(params[None]).undistort(uv)[0][0]

        J_auto = jacfwd(fn)(cam.dist[0])
        self._close(J[0], J_auto, "undistort_dist")

    def test_J_up_projection_offset_uv(self):
        cam = _camera()
        uv = cam.normalize(cam.pixel_coordinates())
        J = cam.J_up_projection_offset(uv, "uv")

        def fn(p):
            return cam.up_projection_offset(p.view(1, 1, 2))[0, 0]

        J_auto = vmap(jacfwd(fn))(uv[0])
        # Exact r=0 is piecewise (offset is hard-zeroed) so autodiff misses the
        # analytic limit J = 2(k1 - 1/3) I. Compare everywhere else.
        mask = uv[0].norm(dim=-1) > 1e-6
        self._close(J[0][mask], J_auto[mask], "up_offset_uv")

    def test_J_up_projection_offset_dist(self):
        cam = _camera()
        uv = cam.normalize(cam.pixel_coordinates())
        J = cam.J_up_projection_offset(uv, "dist")

        def fn(dist):
            params = torch.cat([cam._data[0, :6], dist], -1)
            return KB4(params[None]).up_projection_offset(uv)[0]

        J_auto = jacfwd(fn)(cam.dist[0])
        self._close(J[0], J_auto, "up_offset_dist")


class TestKB4LM(unittest.TestCase):
    def test_lm_recovers_params(self):
        from siclib.models.optimization.lm_optimizer import LMOptimizer

        cam = _camera(k=[0.03, -0.01, 0.004, -0.001], vfov_deg=85.0)
        gravity = Gravity.from_rp(torch.tensor([0.1]), torch.tensor([-0.15]))
        up, lat = get_perspective_field(cam, gravity)

        lm = LMOptimizer({"camera_model": "kb4", "num_steps": 40, "early_stop": False})
        out = lm({"up_field": up, "latitude_field": lat})
        cam_opt, g_opt = out["camera"], out["gravity"]

        self.assertTrue(
            torch.allclose(g_opt.roll, gravity.roll, atol=2e-3),
            f"roll {g_opt.roll.item():.4f} vs {gravity.roll.item():.4f}",
        )
        self.assertTrue(
            torch.allclose(g_opt.pitch, gravity.pitch, atol=2e-3),
            f"pitch {g_opt.pitch.item():.4f} vs {gravity.pitch.item():.4f}",
        )
        self.assertTrue(
            torch.allclose(cam_opt.f[..., 1], cam.f[..., 1], atol=1.0),
            f"f {cam_opt.f[0, 1].item():.2f} vs {cam.f[0, 1].item():.2f}",
        )
        # k1 is the dominant, well-observed coefficient.
        self.assertTrue(
            torch.allclose(cam_opt.k1, cam.k1, atol=2e-2),
            f"k1 {cam_opt.k1.item():.4f} vs {cam.k1.item():.4f}",
        )


if __name__ == "__main__":
    unittest.main()
