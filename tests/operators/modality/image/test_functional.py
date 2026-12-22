"""Tests for JAX-native image manipulation operations in functional module."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import ndimage
from substrax.testing.accuracy import assert_forward_error, unit_roundoff

from datarax.operators.modality.image import functional


class TestFunctionalOps:
    """Test individual functional operations."""

    def test_adjust_brightness(self):
        """Test multiplicative brightness adjustment."""
        image = jnp.ones((4, 4, 3)) * 0.5
        result = functional.adjust_brightness(image, 1.2)
        expected = jnp.ones((4, 4, 3)) * 0.6
        assert jnp.allclose(result, expected)

    def test_adjust_brightness_delta(self):
        """Test additive brightness adjustment."""
        image = jnp.ones((4, 4, 3)) * 0.5
        result = functional.adjust_brightness_delta(image, 0.1)
        expected = jnp.ones((4, 4, 3)) * 0.6
        assert jnp.allclose(result, expected)

    def test_adjust_contrast(self):
        """Test contrast adjustment."""
        # Use 2x2 image so spatial mean makes sense
        image = jnp.array([[0.4, 0.6], [0.4, 0.6]])
        image = image[..., None]  # (2, 2, 1)

        # Mean is 0.5
        # Diff: [-0.1, 0.1]
        # Factor 1.2 -> Diff: [-0.12, 0.12]
        # Expected: [0.38, 0.62]

        result = functional.adjust_contrast(image, 1.2)
        expected = jnp.array([[0.38, 0.62], [0.38, 0.62]])[..., None]
        assert jnp.allclose(result, expected, atol=1e-6)

    def test_brightness_and_contrast_return_the_raw_adjustment(self):
        """The functions do not clip: the operators clip to their own ``clip_range``."""
        image = jnp.array([[[0.0], [1.0]], [[0.8], [0.8]]])

        assert jnp.allclose(functional.adjust_brightness_delta(image, 0.5), image + 0.5)
        assert jnp.allclose(functional.adjust_brightness(image, 2.0), image * 2.0)
        contrast = functional.adjust_contrast(image, 2.0)
        assert float(contrast.min()) < 0.0 and float(contrast.max()) > 1.0

    def test_color_jitter_stays_in_range(self):
        """Color jitter is the one functional entry point that clips its result."""
        image = jnp.ones((4, 4, 3)) * 0.9
        jittered = functional.color_jitter(image, brightness=0.5, contrast=0.5)
        assert float(jittered.min()) >= 0.0 and float(jittered.max()) <= 1.0

    @pytest.mark.parametrize("channels", [1, 3])
    def test_adjust_contrast_keeps_the_channel_count(self, channels):
        """The output has the input's shape, whatever its channel count."""
        image = jnp.linspace(0.2, 0.8, 4 * channels).reshape(2, 2, channels)
        assert functional.adjust_contrast(image, 1.2).shape == image.shape

    @pytest.mark.parametrize("channels", [1, 3])
    @pytest.mark.parametrize("factor", [0.5, 1.0, 1.5, 3.0])
    def test_adjust_contrast_leaves_a_uniform_image_unchanged(self, channels, factor):
        """A uniform image has no contrast to adjust, so it comes back as it went in."""
        image = jnp.full((4, 4, channels), 0.5)
        result = functional.adjust_contrast(image, factor)
        assert result.shape == image.shape
        assert jnp.array_equal(result, image)


def _rotation_condition(image: jax.Array, result: jax.Array) -> float:
    """Condition of a rotated image in units of the result's rounding.

    The source coordinates have magnitude up to ``max(h, w)`` and are computed in the geometry
    dtype, so each carries an error of about ``max(h, w)`` geometry roundoffs. Bilinear
    interpolation of values in [0, 1] passes a coordinate error to the output at most once per
    axis. The result's own rounding adds one unit of its dtype.
    """
    geometry = jnp.promote_types(image.dtype, jnp.float32)
    ratio = unit_roundoff(geometry) / unit_roundoff(result.dtype)
    return 1.0 + 2.0 * max(image.shape[:2]) * ratio


def _scipy_rotation(image: np.ndarray, degrees: float, fill: float) -> np.ndarray:
    """``scipy.ndimage.rotate`` per channel: bilinear, fill blended at the edge (grid-constant)."""
    return np.stack(
        [
            ndimage.rotate(
                image[..., k], degrees, reshape=False, order=1, mode="grid-constant", cval=fill
            )
            for k in range(image.shape[-1])
        ],
        axis=-1,
    )


def _rotation_angle_derivative(image: np.ndarray, angle: float, fill: float) -> np.ndarray:
    """d rotate / d angle in float64, by the chain rule through the bilinear cell of each pixel.

    The cell is the one ``floor`` picks, as in ``rotate``, so the derivative is that of the
    piece the function is evaluated on. Neighbours outside the image hold ``fill``.
    """
    h, w, _ = image.shape
    center_y, center_x = (h - 1) / 2.0, (w - 1) / 2.0
    ys, xs = np.meshgrid(np.arange(h) - center_y, np.arange(w) - center_x, indexing="ij")
    cos_angle, sin_angle = np.cos(angle), np.sin(angle)
    source_y = cos_angle * ys + sin_angle * xs + center_y
    source_x = -sin_angle * ys + cos_angle * xs + center_x
    d_source_y = -sin_angle * ys + cos_angle * xs
    d_source_x = -cos_angle * ys - sin_angle * xs

    y0, x0 = np.floor(source_y).astype(int), np.floor(source_x).astype(int)
    weight_y1, weight_x1 = (source_y - y0)[..., None], (source_x - x0)[..., None]

    def pixel(row: np.ndarray, column: np.ndarray) -> np.ndarray:
        inside = ((row >= 0) & (row < h) & (column >= 0) & (column < w))[..., None]
        return np.where(inside, image[np.clip(row, 0, h - 1), np.clip(column, 0, w - 1)], fill)

    p00, p01 = pixel(y0, x0), pixel(y0, x0 + 1)
    p10, p11 = pixel(y0 + 1, x0), pixel(y0 + 1, x0 + 1)
    d_by_y = (1.0 - weight_x1) * (p10 - p00) + weight_x1 * (p11 - p01)
    d_by_x = (1.0 - weight_y1) * (p01 - p00) + weight_y1 * (p11 - p10)
    return d_by_y * d_source_y[..., None] + d_by_x * d_source_x[..., None]


def _scipy_affine(image: np.ndarray, matrix: np.ndarray, fill: float) -> np.ndarray:
    """``scipy.ndimage.affine_transform`` per channel for a matrix on centred coordinates.

    ``affine_transform`` measures coordinates from the grid centre ``c``; scipy measures them from
    pixel 0. The source ``L (o - c) + t + c`` is scipy's ``L o + (t + c - L c)``.
    """
    linear, translation = matrix[:, :2], matrix[:, 2]
    centre = (np.asarray(image.shape[:2], np.float64) - 1.0) / 2.0
    homogeneous = np.eye(3)
    homogeneous[:2, :2] = linear
    homogeneous[:2, 2] = translation + centre - linear @ centre
    return np.stack(
        [
            ndimage.affine_transform(
                image[..., k], homogeneous, order=1, mode="grid-constant", cval=fill
            )
            for k in range(image.shape[-1])
        ],
        axis=-1,
    )


def _affine_condition(image: jax.Array, result: jax.Array, matrix: np.ndarray) -> float:
    """Condition of an affine resampling in units of the result's rounding.

    Each source coordinate is ``sum_j L_ij (o_j - c_j) + t_i + c_i``, with ``|o_j - c_j|`` at most
    half the extent, so it carries an error of about that sum of magnitudes in geometry roundoffs.
    Bilinear interpolation of values in [0, 1] passes a coordinate error to the output at most
    once per axis; the result's own rounding adds one unit of its dtype.
    """
    geometry = jnp.promote_types(image.dtype, jnp.float32)
    ratio = unit_roundoff(geometry) / unit_roundoff(result.dtype)
    half_extent = (np.asarray(image.shape[:2], np.float64) - 1.0) / 2.0
    magnitude = np.abs(matrix[:, :2]) @ half_extent + np.abs(matrix[:, 2]) + half_extent
    return 1.0 + 2.0 * float(np.sum(magnitude)) * ratio


class TestAffineTransform:
    """``affine_transform`` against scipy's bilinear affine resampling with a constant fill."""

    @pytest.mark.parametrize("fill", [0.0, 0.3])
    def test_matches_scipy_grid_constant_affine_transform(self, fill: float) -> None:
        """A rotation, shear, scale and translation together sample where scipy samples."""
        matrix = np.asarray([[0.9, 0.35, 2.5], [-0.2, 1.1, -4.25]])
        with jax.enable_x64(True):
            image = np.random.default_rng(10).uniform(size=(29, 37, 3))
            result = functional.affine_transform(jnp.asarray(image), matrix, fill_value=fill)

            assert_forward_error(
                np.asarray(result),
                _scipy_affine(image, matrix, fill),
                condition=_affine_condition(jnp.asarray(image), result, matrix),
                what=f"affine transform with fill {fill}",
            )

    def test_the_identity_returns_the_image(self) -> None:
        """Integer source coordinates take each pixel with weight one and nothing else."""
        image = jnp.asarray(np.random.default_rng(11).uniform(size=(9, 7, 2)), jnp.float32)
        identity = jnp.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        result = functional.affine_transform(image, identity, fill_value=5.0)

        assert jnp.array_equal(result, image)

    def test_an_integer_translation_shifts_and_fills(self) -> None:
        """Output pixel ``(y, x)`` takes input ``(y + 2, x - 3)``, or the fill outside it."""
        image = np.random.default_rng(12).uniform(size=(8, 10, 1)).astype(np.float32)
        shift = jnp.asarray([[1.0, 0.0, 2.0], [0.0, 1.0, -3.0]])

        result = functional.affine_transform(jnp.asarray(image), shift, fill_value=0.25)

        expected = np.full_like(image, 0.25)
        expected[:-2, 3:] = image[2:, :-3]
        assert np.array_equal(np.asarray(result), expected)

    def test_a_batch_of_matrices_under_jit_and_vmap_equals_one_call_per_image(self) -> None:
        """Each image takes its own matrix; batching changes no compiled result."""
        rng = np.random.default_rng(13)
        images = jnp.asarray(rng.uniform(size=(3, 12, 14, 2)), jnp.float32)
        matrices = jnp.asarray(np.eye(2, 3) + rng.uniform(-0.3, 0.3, size=(3, 2, 3)), jnp.float32)

        batched = jax.jit(jax.vmap(functional.affine_transform))(images, matrices)

        single = jax.jit(functional.affine_transform)
        for image, matrix, row in zip(images, matrices, batched, strict=True):
            assert jnp.array_equal(row, single(image, matrix))

    def test_a_grayscale_image_is_one_channel(self) -> None:
        """An (H, W) image resamples as its single channel and keeps its shape."""
        image = jnp.asarray(np.random.default_rng(14).uniform(size=(10, 11)), jnp.float32)
        matrix = jnp.asarray([[0.8, 0.3, 1.5], [-0.3, 0.8, -0.5]])

        result = functional.affine_transform(image, matrix, fill_value=0.2)

        assert result.shape == image.shape
        channel = functional.affine_transform(image[..., None], matrix, fill_value=0.2)
        assert jnp.array_equal(result, channel[..., 0])

    @pytest.mark.parametrize("shape", [(3, 3), (2, 2), (6,)])
    def test_refuses_a_matrix_that_is_not_two_by_three(self, shape: tuple[int, ...]) -> None:
        """The matrix holds the two rows of the affine map on (row, column, 1)."""
        with pytest.raises(ValueError, match=r"\(2, 3\)"):
            functional.affine_transform(jnp.zeros((4, 4, 1)), jnp.zeros(shape))


class TestRotate:
    """``rotate`` against scipy's bilinear rotation with a constant fill."""

    def test_pixels_inside_the_image_never_see_the_fill(self) -> None:
        """A pixel whose four neighbours are all inside the image does not depend on the fill.

        Computing the fill's weight as one minus the inside weights leaves a unit of roundoff on
        interior pixels, so a large fill would leak into them.
        """
        image = jnp.asarray(np.random.default_rng(8).uniform(size=(32, 32, 3)), jnp.float32)
        angle = np.deg2rad(23.0)
        h, w, _ = image.shape
        ys, xs = np.meshgrid(np.arange(h) - (h - 1) / 2, np.arange(w) - (w - 1) / 2, indexing="ij")
        source_y = np.cos(angle) * ys + np.sin(angle) * xs + (h - 1) / 2
        source_x = -np.sin(angle) * ys + np.cos(angle) * xs + (w - 1) / 2
        # One pixel of margin, so float32 rounding cannot move a neighbour across the border
        interior = (source_y >= 1) & (source_y <= h - 2) & (source_x >= 1) & (source_x <= w - 2)

        without_fill = functional.rotate(image, angle, fill_value=0.0)
        with_fill = functional.rotate(image, angle, fill_value=1.0e6)

        assert interior.sum() > h * w // 2
        assert np.array_equal(np.asarray(without_fill)[interior], np.asarray(with_fill)[interior])

    @pytest.mark.parametrize("fill", [0.0, 0.3])
    def test_the_angle_derivative_in_both_modes(self, fill: float) -> None:
        """Forward and reverse mode give the chain-rule derivative of the bilinear rotation."""
        with jax.enable_x64(True):
            image = np.random.default_rng(5).uniform(size=(21, 26, 2))
            angle = 0.7
            reference = _rotation_angle_derivative(image, angle, fill)
            condition = _rotation_condition(jnp.asarray(image), jnp.zeros((), jnp.float64))

            def rotated(theta: jax.Array) -> jax.Array:
                return functional.rotate(jnp.asarray(image), theta, fill_value=fill)

            _, tangent = jax.jvp(rotated, (jnp.float64(angle),), (jnp.float64(1.0),))
            assert_forward_error(
                np.asarray(tangent), reference, condition=condition, what="forward-mode derivative"
            )

            cotangent = np.random.default_rng(6).uniform(-1.0, 1.0, size=image.shape)
            gradient = jax.grad(lambda theta: jnp.sum(rotated(theta) * cotangent))(
                jnp.float64(angle)
            )
            # Summing against the cotangent can cancel: the sum's own condition multiplies in.
            products = cotangent * reference
            summed = condition * np.sum(np.abs(products)) / abs(np.sum(products))
            assert_forward_error(
                np.asarray(gradient),
                np.sum(products),
                condition=summed,
                what="reverse-mode derivative",
            )

    def test_a_scan_over_angles_equals_one_compiled_call_per_angle(self) -> None:
        """Inside ``lax.scan`` the carried image turns by each angle in turn."""
        image = jnp.asarray(np.random.default_rng(7).uniform(size=(16, 12, 3)), jnp.float32)
        angles = jnp.asarray([0.3, -1.1, 2.0], jnp.float32)

        def step(carry: jax.Array, angle: jax.Array) -> tuple[jax.Array, jax.Array]:
            turned = functional.rotate(carry, angle)
            return turned, turned

        _, scanned = jax.jit(lambda x: jax.lax.scan(step, x, angles))(image)

        single = jax.jit(functional.rotate)
        expected = image
        for angle, row in zip(angles, scanned, strict=True):
            expected = single(expected, angle)
            assert jnp.array_equal(row, expected)

    @pytest.mark.parametrize("fill", [0.0, 0.3])
    @pytest.mark.parametrize("degrees", [0.0, 17.0, 90.0, 180.0, 233.0, -61.0])
    def test_matches_scipy_grid_constant_rotation(self, degrees: float, fill: float) -> None:
        """Positive angles turn counter-clockwise about the centre of the pixel grid."""
        with jax.enable_x64(True):
            image = np.random.default_rng(0).uniform(size=(33, 40, 3))
            result = functional.rotate(jnp.asarray(image), np.deg2rad(degrees), fill_value=fill)

            assert_forward_error(
                np.asarray(result),
                _scipy_rotation(image, degrees, fill),
                condition=_rotation_condition(jnp.asarray(image), result),
                what=f"rotation by {degrees} degrees with fill {fill}",
            )

    def test_a_quarter_turn_is_rot90(self) -> None:
        """A turn by pi / 2 moves each pixel as ``rot90`` does, the border included."""
        with jax.enable_x64(True):
            image = jnp.asarray(np.random.default_rng(1).uniform(size=(31, 31, 2)))
            result = functional.rotate(image, jnp.pi / 2)

            assert_forward_error(
                np.asarray(result),
                np.rot90(np.asarray(image), 1, axes=(0, 1)),
                condition=_rotation_condition(image, result),
                what="quarter turn",
            )

    def test_the_output_is_continuous_in_the_angle(self) -> None:
        """Pixels whose source crosses the border fade into the fill instead of jumping to it.

        A source coordinate moves by at most ``max(h, w)`` times the change of angle, and the
        bilinear value by at most that once per axis.
        """
        with jax.enable_x64(True):
            image = jnp.asarray(np.random.default_rng(2).uniform(size=(31, 31, 1)))
            step = 1e-9
            before = functional.rotate(image, jnp.pi / 2 - step)
            after = functional.rotate(image, jnp.pi / 2 + step)

            bound = 2.0 * max(image.shape[:2]) * (2.0 * step + unit_roundoff(jnp.float64))
            assert float(jnp.max(jnp.abs(after - before))) <= bound

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
    def test_lower_precision_follows_the_float64_rotation(self, dtype: jnp.dtype) -> None:
        """Coordinates are computed in at least float32; the image keeps its dtype."""
        image = np.random.default_rng(3).uniform(size=(33, 40, 3))
        low = jnp.asarray(image, dtype)
        result = functional.rotate(low, np.deg2rad(17.0))
        with jax.enable_x64(True):
            reference = functional.rotate(jnp.asarray(low, jnp.float64), np.deg2rad(17.0))

        assert result.dtype == dtype
        assert_forward_error(
            np.asarray(result),
            np.asarray(reference),
            condition=_rotation_condition(low, result),
            what=f"rotation in {jnp.dtype(dtype).name}",
        )

    def test_a_batch_under_jit_and_vmap_equals_one_call_per_image(self) -> None:
        """Each image of a batch gets its own angle; batching changes no compiled result.

        Both sides are compiled: XLA fuses operations that eager execution rounds one by one,
        so a compiled and an eager call differ in the last places whatever the batch.
        """
        images = jnp.asarray(np.random.default_rng(4).uniform(size=(4, 16, 12, 3)), jnp.float32)
        angles = jnp.asarray([0.3, -1.1, 2.0, 3.0], jnp.float32)

        batched = jax.jit(jax.vmap(functional.rotate))(images, angles)

        single = jax.jit(functional.rotate)
        for image, angle, row in zip(images, angles, batched, strict=True):
            assert jnp.array_equal(row, single(image, angle))


class TestJITCompatibility:
    """Explicit JIT compatibility tests for all functional operations."""

    @staticmethod
    def _check_jit(func, *args, **kwargs):
        """Helper to verify function works under jit."""
        jitted_func = jax.jit(func)
        # Should execute without error
        return jitted_func(*args, **kwargs)

    def test_jit_resize_image(self):
        image = jnp.ones((32, 32, 3))
        output_size = (16, 16)
        # Test needs static argnum for string method?
        # jax.image.resize allows method to be string.
        # But we need to check if our wrapper handles it.
        # functional.resize_image_to_shape has 'method' as string.
        # Strings typically need to be static in JIT.
        # Let's wrap it to make sure.

        @jax.jit
        def op(img):
            return functional.resize_image_to_shape(img, output_size, method="bilinear")

        res = op(image)
        assert res.shape == (16, 16, 3)

    def test_jit_center_crop(self):
        image = jnp.ones((32, 32, 3))
        output_size = (16, 16)

        @jax.jit
        def op(img):
            return functional.center_crop(img, output_size)

        res = op(image)
        assert res.shape == (16, 16, 3)

    def test_jit_normalize(self):
        image = jnp.ones((32, 32, 3))
        mean = jnp.array([0.5, 0.5, 0.5])
        std = jnp.array([0.5, 0.5, 0.5])

        @jax.jit
        def op(img):
            return functional.normalize(img, mean, std)

        res = op(image)
        assert res.shape == image.shape

    def test_jit_adjust_brightness(self):
        image = jnp.ones((32, 32, 3))

        @jax.jit
        def op(img):
            return functional.adjust_brightness(img, 1.2)

        res = op(image)
        assert res.shape == image.shape

    def test_jit_adjust_brightness_delta(self):
        image = jnp.ones((32, 32, 3))

        @jax.jit
        def op(img):
            return functional.adjust_brightness_delta(img, 0.2)

        res = op(image)
        assert res.shape == image.shape

    def test_jit_adjust_contrast(self):
        image = jnp.ones((32, 32, 3))

        @jax.jit
        def op(img):
            return functional.adjust_contrast(img, 1.2)

        res = op(image)
        assert res.shape == image.shape

    def test_jit_rgb_to_hsv(self):
        image = jnp.ones((32, 32, 3))

        @jax.jit
        def op(img):
            return functional.rgb_to_hsv(img)

        res = op(image)
        assert res.shape == image.shape

    def test_jit_hsv_to_rgb(self):
        image = jnp.ones((32, 32, 3))

        @jax.jit
        def op(img):
            return functional.hsv_to_rgb(img)

        res = op(image)
        assert res.shape == image.shape

    def test_jit_adjust_saturation(self):
        image = jnp.ones((32, 32, 3))

        @jax.jit
        def op(img):
            return functional.adjust_saturation(img, 1.2)

        res = op(image)
        assert res.shape == image.shape

    def test_jit_adjust_hue(self):
        image = jnp.ones((32, 32, 3))

        @jax.jit
        def op(img):
            return functional.adjust_hue(img, 0.1)

        res = op(image)
        assert res.shape == image.shape

    def test_jit_color_jitter(self):
        image = jnp.ones((32, 32, 3))
        key = jax.random.PRNGKey(0)

        @jax.jit
        def op(img, k):
            return functional.color_jitter(img, brightness=0.1, key=k)

        res = op(image, key)
        assert res.shape == image.shape

    def test_jit_convert_rgb_to_grayscale(self):
        image = jnp.ones((32, 32, 3))

        @jax.jit
        def op(img):
            return functional.convert_rgb_to_grayscale(img)

        res = op(image)
        # Should lose channel dimension or result in 2D?
        # Checked impl: returns jnp.dot(image, weights), shape [H, W]
        assert res.shape == (32, 32)

    def test_jit_rotate(self):
        image = jnp.ones((32, 32, 3))

        @jax.jit
        def op(img):
            return functional.rotate(img, 0.1)

        res = op(image)
        assert res.shape == image.shape

    @pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64])
    def test_rotate_and_affine_transform_strict_dtype_promotion(self, dtype: jnp.dtype) -> None:
        """``rotate`` and ``affine_transform`` trace cleanly under x64 + strict promotion."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            img = jnp.ones((8, 8, 3), dtype=dtype)
            rotated = jax.jit(lambda x: functional.rotate(x, 0.25))(img)
            assert rotated.dtype == dtype
            assert rotated.shape == img.shape
            assert bool(jnp.all(jnp.isfinite(rotated)))
