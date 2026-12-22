"""JAX-native image manipulation operations.

This module provides JAX-native implementations of common image manipulation operations,
optimized for use with JAX transformations like jit and vmap. All functions are designed
to be compatible with JAX's functional programming model.
"""

import logging

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.math import working_float_dtype


logger = logging.getLogger(__name__)


def resize_image_to_shape(
    image: jax.Array,
    output_size: tuple[int, int],
    method: str = "bilinear",
    antialias: bool = True,
) -> jax.Array:
    """Resize an image to the specified dimensions using JAX-native operations.

    Args:
        image: Input image as JAX array with shape [height, width, channels]
               or [height, width] for grayscale.
        output_size: Target size as (height, width) tuple.
        method: Interpolation method, one of "nearest", "bilinear", or "bicubic".
        antialias: Whether to use antialiasing when downsampling.

    Returns:
        Resized image with shape [new_height, new_width, channels] or
        [new_height, new_width] for grayscale.

    Raises:
        ValueError: If ``method`` is not one of the supported interpolation methods.
    """
    # Get input dimensions
    input_shape = image.shape
    input_h, input_w = input_shape[0], input_shape[1]
    output_h, output_w = output_size

    # Check if resize is needed
    if input_h == output_h and input_w == output_w:
        return image

    # Handle different interpolation methods
    if method == "nearest":
        interpolation = "nearest"
    elif method == "bilinear":
        interpolation = "linear"
    elif method == "bicubic":
        interpolation = "cubic"
    else:
        raise ValueError(f"Unsupported interpolation method: {method}")

    # Handle both RGB/RGBA and grayscale images
    if len(input_shape) == 3:
        # For RGB/RGBA images, use image.resize with channels
        return jax.image.resize(
            image,
            shape=(output_h, output_w, input_shape[2]),
            method=interpolation,
            antialias=antialias,
        )
    # For grayscale images (2D)
    return jax.image.resize(
        image,
        shape=(output_h, output_w),
        method=interpolation,
        antialias=antialias,
    )


PADDING_MODES = ("constant", "edge", "reflect", "symmetric")
"""``jnp.pad``'s modes that torchvision's ``RandomCrop`` also names: edge repeats the border pixel,
reflect mirrors without repeating it, symmetric mirrors repeating it."""

type Padding = int | tuple[int, int] | tuple[int, int, int, int]
"""Padding as torchvision takes it: every side, (left/right, top/bottom) or
(left, top, right, bottom)."""


def padding_sides(padding: Padding) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ``((top, bottom), (left, right))`` for padding in any of torchvision's forms.

    Args:
        padding: One int for every side, ``(left/right, top/bottom)``, or
            ``(left, top, right, bottom)``.

    Returns:
        The padding of the height axis and of the width axis.

    Raises:
        ValueError: If the padding has another length or a negative side.
    """
    if isinstance(padding, int):
        left = top = right = bottom = padding
    elif len(padding) == 2:
        left = right = padding[0]
        top = bottom = padding[1]
    elif len(padding) == 4:
        left, top, right, bottom = padding
    else:
        raise ValueError(f"padding takes one, two or four values, got {padding!r}")
    if min(left, top, right, bottom) < 0:
        raise ValueError(f"padding must be non-negative, got {padding!r}")
    return (top, bottom), (left, right)


def pad(
    image: jax.Array,
    padding: Padding,
    *,
    mode: str = "constant",
    fill: float = 0.0,
) -> jax.Array:
    """Pad an image's height and width axes, as torchvision's ``RandomCrop`` pads.

    The modes are ``jnp.pad``'s. Reflect needs each side's padding smaller than its axis and
    symmetric no larger than it, as torchvision requires (``jnp.pad`` would repeat the
    reflection instead).

    Args:
        image: ``(H, W)`` or ``(H, W, C)``.
        padding: One int, ``(left/right, top/bottom)`` or ``(left, top, right, bottom)``.
        mode: One of ``PADDING_MODES``.
        fill: The value of constant padding, in the image's dtype.

    Returns:
        The padded image, in the image's dtype.

    Raises:
        ValueError: For an unknown mode, or padding a reflect or symmetric mode cannot mirror.
    """
    if mode not in PADDING_MODES:
        raise ValueError(f"padding mode must be one of {PADDING_MODES}, got {mode!r}")
    (top, bottom), (left, right) = padding_sides(padding)
    height, width = image.shape[0], image.shape[1]
    if mode == "reflect" and (max(top, bottom) >= height or max(left, right) >= width):
        raise ValueError(
            f"reflect padding {padding!r} must be smaller than the image {image.shape}"
        )
    if mode == "symmetric" and (max(top, bottom) > height or max(left, right) > width):
        raise ValueError(f"symmetric padding {padding!r} must not exceed the image {image.shape}")
    widths = ((top, bottom), (left, right), *((0, 0),) * (image.ndim - 2))
    if mode == "constant":
        return jnp.pad(image, widths, constant_values=jnp.asarray(fill, image.dtype))
    return jnp.pad(image, widths, mode=mode)


def _check_fits(image: jax.Array, output_size: tuple[int, int]) -> None:
    """Refuse a crop larger than the image it is taken from.

    Args:
        image: ``(H, W)`` or ``(H, W, C)``.
        output_size: ``(height, width)`` of the crop.

    Raises:
        ValueError: If either side of ``output_size`` exceeds the image's.
    """
    if output_size[0] > image.shape[0] or output_size[1] > image.shape[1]:
        raise ValueError(f"crop {output_size} is larger than the image {image.shape[:2]}")


def center_crop(
    image: jax.Array,
    output_size: tuple[int, int],
) -> jax.Array:
    """Crop the centre of an image, the offset rounded as torchvision's ``CenterCrop`` rounds.

    Args:
        image: ``(H, W)`` or ``(H, W, C)``.
        output_size: ``(height, width)`` of the crop.

    Returns:
        The crop, in the image's dtype.
    """
    _check_fits(image, output_size)
    top = int(round((image.shape[0] - output_size[0]) / 2.0))
    left = int(round((image.shape[1] - output_size[1]) / 2.0))
    return image[top : top + output_size[0], left : left + output_size[1]]


def random_crop(
    image: jax.Array,
    output_size: tuple[int, int],
    key: jax.Array,
    *,
    padding: Padding = 0,
    padding_mode: str = "constant",
    fill: float = 0.0,
) -> jax.Array:
    """Pad an image, then crop it at an offset drawn from ``key``, as torchvision's ``RandomCrop``.

    Top and left are drawn independently and uniformly over every valid offset, the last
    included (``torch.randint(0, padded - size + 1)``). Sizes and padding are static, so the
    output shape is too; the offsets stay on the device.

    Args:
        image: ``(H, W)`` or ``(H, W, C)``.
        output_size: ``(height, width)`` of the crop.
        key: This image's PRNG key.
        padding: Padding before the crop, in any of ``pad``'s forms.
        padding_mode: One of ``PADDING_MODES``.
        fill: The value of constant padding.

    Returns:
        The crop, in the image's dtype.
    """
    padded = pad(image, padding, mode=padding_mode, fill=fill)
    _check_fits(padded, output_size)
    top_key, left_key = jax.random.split(key)
    top = jax.random.randint(top_key, (), 0, padded.shape[0] - output_size[0] + 1)
    left = jax.random.randint(left_key, (), 0, padded.shape[1] - output_size[1] + 1)
    starts = (top, left, *(0,) * (padded.ndim - 2))
    return jax.lax.dynamic_slice(padded, starts, (*output_size, *padded.shape[2:]))


def normalize(
    image: jax.Array,
    mean: float | jax.Array,
    std: float | jax.Array,
    clip: bool = False,
) -> jax.Array:
    """Normalize an image by subtracting mean and dividing by std.

    Args:
        image: Input image as JAX array.
        mean: Mean value(s) to subtract. Can be a scalar or array matching the channel dimension.
        std: Standard deviation value(s) to divide by.
            Can be a scalar or array matching the channel dimension.
        clip: Whether to clip the output to [0, 1] range.

    Returns:
        Normalized image.
    """
    # Convert mean and std to arrays if they're scalars
    if isinstance(mean, int | float):
        mean = jnp.array(mean)
    if isinstance(std, int | float):
        std = jnp.array(std)

    # Check if mean and std are per-channel
    if len(image.shape) == 3 and mean.ndim > 0 and mean.shape[0] == image.shape[2]:
        # Reshape for broadcasting across height and width, but specific per channel
        mean = mean.reshape(1, 1, -1)
        std = std.reshape(1, 1, -1)

    normalized = (image - mean) / std

    if clip:
        normalized = jnp.clip(normalized, 0.0, 1.0)

    return normalized


def flip_left_right(image: jax.Array) -> jax.Array:
    """Mirror an ``(H, W)`` or ``(H, W, C)`` image left to right (its width axis)."""
    return jnp.flip(image, axis=1)


def flip_up_down(image: jax.Array) -> jax.Array:
    """Mirror an ``(H, W)`` or ``(H, W, C)`` image top to bottom (its height axis)."""
    return jnp.flip(image, axis=0)


def random_flip_left_right(
    image: jax.Array,
    key: jax.Array,
    probability: float | jax.Array = 0.5,
) -> jax.Array:
    """Mirror an image left to right with probability ``probability``, decided from ``key``.

    Args:
        image: ``(H, W)`` or ``(H, W, C)``.
        key: This image's PRNG key.
        probability: The chance of flipping; may be traced.

    Returns:
        The flipped or the unchanged image.
    """
    return jnp.where(jax.random.uniform(key) < probability, flip_left_right(image), image)


def random_flip_up_down(
    image: jax.Array,
    key: jax.Array,
    probability: float | jax.Array = 0.5,
) -> jax.Array:
    """Mirror an image top to bottom with probability ``probability``, decided from ``key``.

    Args:
        image: ``(H, W)`` or ``(H, W, C)``.
        key: This image's PRNG key.
        probability: The chance of flipping; may be traced.

    Returns:
        The flipped or the unchanged image.
    """
    return jnp.where(jax.random.uniform(key) < probability, flip_up_down(image), image)


def adjust_brightness(
    image: jax.Array,
    factor: float | jax.Array,
) -> jax.Array:
    """Adjust the brightness of an image.

    The result is not clipped: an operator clips to its ``clip_range``, and
    :func:`color_jitter` clips its final result.

    Args:
        image: Input image as JAX array with values in [0, 1].
        factor: Brightness adjustment factor. Values > 1 increase brightness, < 1 decrease it.

    Returns:
        ``image * factor``, in the image's dtype.
    """
    return image * jnp.asarray(factor, image.dtype)


def adjust_brightness_delta(
    image: jax.Array,
    delta: float | jax.Array,
) -> jax.Array:
    """Adjust the brightness of an image using an additive delta.

    The result is not clipped: an operator clips to its ``clip_range``.

    Args:
        image: Input image as JAX array with values in [0, 1].
        delta: Brightness adjustment delta, a constant or a value drawn for this record.
            Values > 0 increase brightness, < 0 decrease it.

    Returns:
        ``image + delta``, in the image's dtype.
    """
    return image + jnp.asarray(delta, image.dtype)


def adjust_contrast(
    image: jax.Array,
    factor: float | jax.Array,
) -> jax.Array:
    """Adjust the contrast of an image.

    Each channel is scaled about its spatial mean, so a uniform image, which has no contrast,
    is returned unchanged for every factor. The result is not clipped: an operator clips to
    its ``clip_range``, and :func:`color_jitter` clips its final result.

    Args:
        image: Input image as JAX array with values in [0, 1].
        factor: Contrast adjustment factor. Values > 1 increase contrast, < 1 decrease it.

    Returns:
        ``mean + factor * (image - mean)`` per channel, with the input's shape and dtype.
    """
    mean = jnp.mean(image, axis=(0, 1), keepdims=True)
    return mean + jnp.asarray(factor, image.dtype) * (image - mean)


def rgb_to_hsv(rgb: jax.Array) -> jax.Array:
    """Convert RGB image to HSV color space.

    Implementation follows the algorithm from OpenCV's cvtColor.

    Args:
        rgb: RGB image with values in range [0, 1] and shape [..., 3]

    Returns:
        HSV image with values in ranges H: [0, 2π], S: [0, 1], V: [0, 1]

    Raises:
        ValueError: If the last axis of ``rgb`` does not hold three channels.
    """
    # Ensure input has the correct shape
    if rgb.shape[-1] != 3:
        raise ValueError(f"Expected RGB image with 3 channels, got shape {rgb.shape}")

    # Using a different approach to avoid broadcasting issues
    # Create a function that processes a single pixel
    def convert_pixel(rgb_pixel: jax.Array) -> jax.Array:
        r, g, b = rgb_pixel

        # Find the maximum and minimum values
        v = jnp.max(rgb_pixel)
        min_val = jnp.min(rgb_pixel)
        diff = v - min_val

        # Compute saturation (0 when diff is 0 to avoid division by zero)
        s = jnp.where(v > 0, diff / jnp.maximum(v, 1e-10), 0.0)

        # Compute hue based on which channel is maximum
        # Default hue value (for grayscale pixels)
        h = 0.0

        # Check for non-grayscale pixel (where saturation is non-zero)
        is_color = s > 0

        # Case 1: R is max
        is_r_max = (r == v) & is_color
        h_r = jnp.where(
            g >= b, (g - b) / jnp.maximum(diff, 1e-10), 6.0 - (g - b) / jnp.maximum(diff, 1e-10)
        )

        # Case 2: G is max
        is_g_max = (g == v) & is_color
        h_g = 2.0 + (b - r) / jnp.maximum(diff, 1e-10)

        # Case 3: B is max
        is_b_max = (b == v) & is_color
        h_b = 4.0 + (r - g) / jnp.maximum(diff, 1e-10)

        # Combine hue values based on which channel is maximum.
        # jnp.where supports scalar broadcast at runtime, but JAX's type stubs
        # don't model all overloads — suppress reportCallIssue on these calls.
        h_inner = jnp.where(is_b_max, h_b, 0.0)  # type: ignore[reportCallIssue]
        h_mid = jnp.where(is_g_max, h_g, h_inner)  # type: ignore[reportCallIssue]
        h = jnp.where(is_r_max, h_r, h_mid)  # type: ignore[reportCallIssue]

        # Convert hue to radians (from [0,6] to [0,2π])
        h = h * jnp.pi / 3.0

        return jnp.array([h, s, v])

    # Vectorize the function to process all pixels
    convert_vmap = jax.vmap(convert_pixel)

    # For higher dimensional inputs, we need to reshape then apply vmap
    shape = rgb.shape[:-1]  # All dimensions except the last (color channels)

    if len(shape) == 0:
        # Single pixel
        return convert_pixel(rgb)
    # Reshape to (-1, 3), apply vmap, then reshape back
    # Use -1 to let JAX infer the dimension size statically
    rgb_flat = rgb.reshape((-1, 3))
    hsv_flat = convert_vmap(rgb_flat)
    return hsv_flat.reshape((*shape, 3))


def hsv_to_rgb(hsv: jax.Array) -> jax.Array:
    """Convert HSV image to RGB color space.

    Args:
        hsv: HSV image with values in ranges H: [0, 2π], S: [0, 1], V: [0, 1]

    Returns:
        RGB image with values in range [0, 1]

    Raises:
        ValueError: If the last axis of ``hsv`` does not hold three channels.
    """
    # Ensure input has the correct shape
    if hsv.shape[-1] != 3:
        raise ValueError(f"Expected HSV image with 3 channels, got shape {hsv.shape}")

    # Extract HSV channels
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Convert hue from radians to [0, 6] range
    h_norm = h * 3.0 / jnp.pi

    # Calculate components for the RGB conversion
    c = v * s
    x = c * (1 - jnp.abs((h_norm % 2) - 1))
    m = v - c

    # Using a different approach to avoid broadcasting issues
    # Create a function that processes a single pixel
    def convert_pixel(
        h_val: jax.Array,
        c_val: jax.Array,
        x_val: jax.Array,
        m_val: jax.Array,
    ) -> jax.Array:
        # Convert a single HSV pixel to RGB
        sector = jnp.floor(h_val).astype(jnp.int32) % 6

        # Create the RGB values directly based on the sector
        # Decomposed to avoid nested jnp.where type inference issues
        r_45 = jnp.where(sector == 4, x_val, c_val)  # type: ignore[reportCallIssue]
        r_345 = jnp.where(sector == 3, 0.0, r_45)  # type: ignore[reportCallIssue]
        r_2345 = jnp.where(sector == 2, 0.0, r_345)  # type: ignore[reportCallIssue]
        r_12345 = jnp.where(sector == 1, x_val, r_2345)  # type: ignore[reportCallIssue]
        r = jnp.where(sector == 0, c_val, r_12345)  # type: ignore[reportCallIssue]

        g_45 = jnp.where(sector == 4, 0.0, 0.0)  # type: ignore[reportCallIssue]
        g_345 = jnp.where(sector == 3, x_val, g_45)  # type: ignore[reportCallIssue]
        g_2345 = jnp.where(sector == 2, c_val, g_345)  # type: ignore[reportCallIssue]
        g_12345 = jnp.where(sector == 1, c_val, g_2345)  # type: ignore[reportCallIssue]
        g = jnp.where(sector == 0, x_val, g_12345)  # type: ignore[reportCallIssue]

        b_45 = jnp.where(sector == 4, c_val, x_val)  # type: ignore[reportCallIssue]
        b_345 = jnp.where(sector == 3, c_val, b_45)  # type: ignore[reportCallIssue]
        b_2345 = jnp.where(sector == 2, x_val, b_345)  # type: ignore[reportCallIssue]
        b_12345 = jnp.where(sector == 1, 0.0, b_2345)  # type: ignore[reportCallIssue]
        b = jnp.where(sector == 0, 0.0, b_12345)  # type: ignore[reportCallIssue]

        # Add the monochromatic component to each channel
        return jnp.stack([r + m_val, g + m_val, b + m_val], axis=-1)

    # Vectorize the function to process all pixels
    convert_vmap = jax.vmap(convert_pixel)

    # For higher dimensional inputs, flatten to 1D, apply vmap, reshape back.
    # This matches rgb_to_hsv()'s approach and avoids nested vmap overhead.
    shape = h_norm.shape
    if len(shape) == 0:
        rgb = convert_pixel(h_norm, c, x, m)
    else:
        flat = (-1,)
        rgb = convert_vmap(
            h_norm.reshape(flat),
            c.reshape(flat),
            x.reshape(flat),
            m.reshape(flat),
        )
        rgb = rgb.reshape((*shape, 3))

    # Handle case where saturation is 0 (grayscale)
    # In this case, we'll set RGB = V (preserving brightness)
    rgb = jnp.where(jnp.expand_dims(s <= 0, axis=-1), jnp.expand_dims(v, axis=-1), rgb)

    return jnp.clip(rgb, 0.0, 1.0)


def adjust_saturation(
    image: jax.Array,
    factor: float | jax.Array,
) -> jax.Array:
    """Adjust the saturation of an image.

    Args:
        image: Input RGB image as JAX array with values in [0, 1].
        factor: Saturation adjustment factor. Values > 1 increase saturation, < 1 decrease it.

    Returns:
        Saturation-adjusted image, clipped to [0, 1].

    Raises:
        ValueError: If ``image`` is not an RGB image of shape ``[H, W, 3]``.
    """
    # Ensure input is RGB
    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Saturation adjustment requires RGB images with shape [H, W, 3]")

    # Convert to HSV color space
    hsv = rgb_to_hsv(image)

    # Adjust saturation channel (index 1), the factor in the image's dtype
    hsv = hsv.at[..., 1].set(jnp.clip(hsv[..., 1] * jnp.asarray(factor, image.dtype), 0.0, 1.0))

    # Convert back to RGB
    return hsv_to_rgb(hsv)


def adjust_hue(
    image: jax.Array,
    delta: float | jax.Array,
) -> jax.Array:
    """Adjust the hue of an image.

    Args:
        image: Input RGB image as JAX array with values in [0, 1].
        delta: Hue adjustment in radians. Valid range is [-π, π].

    Returns:
        Hue-adjusted image, clipped to [0, 1].

    Raises:
        ValueError: If ``image`` is not an RGB image of shape ``[H, W, 3]``.
    """
    # Ensure input is RGB
    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Hue adjustment requires RGB images with shape [H, W, 3]")

    # Ensure delta is in valid range
    clamped_delta = jnp.clip(jnp.asarray(delta, image.dtype), -jnp.pi, jnp.pi)

    # Convert to HSV color space
    hsv = rgb_to_hsv(image)

    # Adjust hue channel (index 0)
    # Add delta and ensure it stays in [0, 2π] range
    new_hue = (hsv[..., 0] + clamped_delta) % (2 * jnp.pi)
    hsv = hsv.at[..., 0].set(new_hue)

    # Convert back to RGB
    return hsv_to_rgb(hsv)


def _adjust_hsv(
    image: jax.Array,
    saturation_factor: float | jax.Array | None = None,
    hue_delta: float | jax.Array | None = None,
) -> jax.Array:
    """Batch saturation + hue adjustment in a single RGB-HSV roundtrip.

    When both adjustments are needed, this avoids the cost of two separate
    rgb_to_hsv / hsv_to_rgb conversions.

    Args:
        image: Input RGB image as JAX array with values in [0, 1] and shape [H, W, 3].
        saturation_factor: Multiplicative factor for saturation channel. None to skip.
        hue_delta: Additive offset for hue channel (radians). None to skip.

    Returns:
        Adjusted RGB image, clipped to [0, 1].
    """
    hsv = rgb_to_hsv(image)
    if saturation_factor is not None:
        factor = jnp.asarray(saturation_factor, image.dtype)
        hsv = hsv.at[..., 1].set(jnp.clip(hsv[..., 1] * factor, 0.0, 1.0))
    if hue_delta is not None:
        delta = jnp.asarray(hue_delta, image.dtype)
        hsv = hsv.at[..., 0].set((hsv[..., 0] + delta) % (2 * jnp.pi))
    return hsv_to_rgb(hsv)


def _validate_color_jitter_input(image: jax.Array) -> None:
    """Validate that color jitter input is an RGB image."""
    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Color jittering requires RGB images with shape [H, W, 3]")


def _has_color_jitter_adjustment(
    brightness: float, contrast: float, saturation: float, hue: float
) -> bool:
    """Return True when at least one jitter adjustment is enabled."""
    return any(value != 0.0 for value in (brightness, contrast, saturation, hue))


def _apply_static_hsv_adjustment(image: jax.Array, saturation: float, hue: float) -> jax.Array:
    """Apply saturation and hue adjustments with deterministic factors."""
    if saturation != 0.0 and hue != 0.0:
        return _adjust_hsv(image, saturation_factor=1.0 + saturation, hue_delta=hue)
    if saturation != 0.0:
        return adjust_saturation(image, 1.0 + saturation)
    if hue != 0.0:
        return adjust_hue(image, hue)
    return image


def _uniform(key: jax.Array, half_width: float) -> jax.Array:
    """One value drawn uniformly from ``[-half_width, half_width]``."""
    return jax.random.uniform(key, (), minval=-half_width, maxval=half_width)


def _advance_rng_state(key: jax.Array) -> jax.Array:
    """Advance RNG key deterministically using split semantics."""
    key, _ = jax.random.split(key)
    return key


def _apply_random_hsv_adjustment(
    image: jax.Array, saturation: float, hue: float, key: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Apply random saturation/hue adjustments and return updated key."""
    has_saturation = saturation != 0.0
    has_hue = hue != 0.0

    if has_saturation and has_hue:
        sat_factor = 1.0 + _uniform(key, saturation)
        key = _advance_rng_state(key)
        h_delta = _uniform(key, hue)
        key = _advance_rng_state(key)
        return _adjust_hsv(image, saturation_factor=sat_factor, hue_delta=h_delta), key

    if has_saturation:
        sat_factor = 1.0 + _uniform(key, saturation)
        key = _advance_rng_state(key)
        return adjust_saturation(image, sat_factor), key

    if has_hue:
        h_delta = _uniform(key, hue)
        key = _advance_rng_state(key)
        return adjust_hue(image, h_delta), key

    return image, key


def _apply_color_jitter_static(
    image: jax.Array, brightness: float, contrast: float, saturation: float, hue: float
) -> jax.Array:
    """Apply deterministic color jitter (max positive adjustment)."""
    result = image
    if brightness != 0.0:
        result = adjust_brightness(result, 1.0 + brightness)
    if contrast != 0.0:
        result = adjust_contrast(result, 1.0 + contrast)
    return _apply_static_hsv_adjustment(result, saturation, hue)


def _apply_color_jitter_random(
    image: jax.Array,
    brightness: float,
    contrast: float,
    saturation: float,
    hue: float,
    key: jax.Array,
) -> jax.Array:
    """Apply random color jitter sampled from the provided RNG key."""
    result = image
    if brightness != 0.0:
        brightness_factor = 1.0 + _uniform(key, brightness)
        key = _advance_rng_state(key)
        result = adjust_brightness(result, brightness_factor)
    if contrast != 0.0:
        contrast_factor = 1.0 + _uniform(key, contrast)
        key = _advance_rng_state(key)
        result = adjust_contrast(result, contrast_factor)
    result, _ = _apply_random_hsv_adjustment(result, saturation, hue, key)
    return result


def color_jitter(
    image: jax.Array,
    brightness: float = 0.0,
    contrast: float = 0.0,
    saturation: float = 0.0,
    hue: float = 0.0,
    key: jax.Array | None = None,
) -> jax.Array:
    """Apply color jittering to an image.

    Args:
        image: Input RGB image as JAX array with values in [0, 1].
        brightness: Maximum brightness adjustment factor.
        contrast: Maximum contrast adjustment factor.
        saturation: Maximum saturation adjustment factor.
        hue: Maximum hue adjustment in radians.
        key: JAX PRNG key for randomness. If provided, random adjustments are made.

    Returns:
        Color-jittered image, clipped to [0, 1].
    """
    _validate_color_jitter_input(image)
    if not _has_color_jitter_adjustment(brightness, contrast, saturation, hue):
        return image

    if key is None:
        result = _apply_color_jitter_static(image, brightness, contrast, saturation, hue)
        return jnp.clip(result, 0.0, 1.0)

    result = _apply_color_jitter_random(image, brightness, contrast, saturation, hue, key)
    return jnp.clip(result, 0.0, 1.0)


def convert_rgb_to_grayscale(image: jax.Array) -> jax.Array:
    """Convert an RGB image to grayscale.

    Args:
        image: Input RGB image as JAX array with shape [height, width, 3].

    Returns:
        Grayscale image with shape [height, width].
    """
    # Use standard RGB to grayscale conversion weights
    weights = jnp.asarray([0.299, 0.587, 0.114], image.dtype)
    return jnp.dot(image, weights)


_AFFINE_MATRIX_SHAPE = (2, 3)


def affine_transform(
    image: jax.Array,
    matrix: ArrayLike,
    fill_value: float = 0.0,
) -> jax.Array:
    """Resample an image under an affine map of its pixel grid, with bilinear interpolation.

    Coordinates are ``(row, column)`` measured from the centre of the pixel grid,
    ``c = ((h - 1) / 2, (w - 1) / 2)``. The output pixel at ``o`` takes the input at
    ``L (o - c) + t + c``, where ``matrix = [L | t]``: the matrix maps output to input ("pull"
    resampling, as ``scipy.ndimage.affine_transform``). A neighbour outside the image takes
    ``fill_value``, so the output fades into the fill and is continuous in the matrix: this is
    ``jax.scipy.ndimage.map_coordinates(..., order=1, mode="constant")``, scipy's
    ``mode="grid-constant"``. Rotation, shear and scale about the centre have ``t = 0``.

    Args:
        image: Input image array, shape (H, W, C) or (H, W).
        matrix: The affine map from output to input coordinates, shape (2, 3): the rows of
            ``[L | t]`` for the row and the column coordinate.
        fill_value: Value outside the input image.

    Returns:
        The resampled image, with the input's shape and, for a floating image, its dtype.

    Raises:
        ValueError: If ``matrix`` is not of shape (2, 3).
    """
    if jnp.shape(matrix) != _AFFINE_MATRIX_SHAPE:
        raise ValueError(
            f"matrix must have shape {_AFFINE_MATRIX_SHAPE}, the rows of [L | t]; "
            f"got {jnp.shape(matrix)}"
        )
    original_shape = image.shape
    if len(image.shape) == 2:
        image = image[..., None]
    h, w, _ = image.shape

    # Geometry and accumulation in at least float32 (bfloat16 coordinates would misplace pixels),
    # float64 for a float64 image; the matrix joins it, so a float64 matrix cannot promote a
    # float32 image.
    geometry = working_float_dtype(image.dtype)
    linear_and_translation = jnp.asarray(matrix, geometry)
    center_y = jnp.asarray((h - 1) / 2.0, dtype=geometry)
    center_x = jnp.asarray((w - 1) / 2.0, dtype=geometry)
    rows, columns = jnp.meshgrid(
        jnp.arange(h, dtype=geometry) - center_y,
        jnp.arange(w, dtype=geometry) - center_x,
        indexing="ij",
    )
    source = [
        linear_and_translation[axis, 0] * rows
        + linear_and_translation[axis, 1] * columns
        + linear_and_translation[axis, 2]
        + center
        for axis, center in enumerate((center_y, center_x))
    ]

    def resample(channel: jax.Array) -> jax.Array:
        return jax.scipy.ndimage.map_coordinates(
            channel, source, order=1, mode="constant", cval=fill_value
        )

    resampled = jax.vmap(resample, in_axes=-1, out_axes=-1)(image.astype(geometry))

    if len(original_shape) == 2:
        resampled = resampled[..., 0]

    # A floating image gets its own dtype back
    if jnp.issubdtype(image.dtype, jnp.floating):
        resampled = resampled.astype(image.dtype)
    return resampled


def rotate(
    image: jax.Array,
    angle_rad: float | jax.Array,
    fill_value: float = 0.0,
) -> jax.Array:
    """Rotate an image about the centre of its pixel grid, with bilinear interpolation.

    The centre is ``((h - 1) / 2, (w - 1) / 2)``, so a quarter turn moves pixels as ``rot90``
    does, and a source point outside the image takes ``fill_value`` in place of each missing
    neighbour, so the output is continuous in the angle. This is
    ``scipy.ndimage.rotate(..., order=1, mode="grid-constant", reshape=False)``, through
    ``affine_transform``.

    Args:
        image: Input image array, shape (H, W, C) or (H, W).
        angle_rad: Rotation angle in radians (counter-clockwise), a constant or a value
            drawn for this record.
        fill_value: Value outside the input image.

    Returns:
        Rotated image with same shape as input.
    """
    geometry = working_float_dtype(image.dtype)
    angle = jnp.asarray(angle_rad, geometry)
    cos_angle, sin_angle = jnp.cos(angle), jnp.sin(angle)
    zero = jnp.zeros((), geometry)
    # The inverse rotation: the transpose of the rotation matrix
    matrix = jnp.stack(
        [jnp.stack([cos_angle, sin_angle, zero]), jnp.stack([-sin_angle, cos_angle, zero])]
    )
    return affine_transform(image, matrix, fill_value=fill_value)
