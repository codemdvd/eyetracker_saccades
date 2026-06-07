from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class CameraSource(ABC):
    """Minimal frame-source abstraction over different camera backends.

    read() always returns a BGR frame ready for downstream code (FaceMesh, etc.).
    """

    @abstractmethod
    def open(self) -> None:
        """Open the camera. Raises RuntimeError on failure."""

    @abstractmethod
    def read(self) -> Optional[np.ndarray]:
        """Read next frame. Returns BGR ndarray or None on dropped frame."""

    @abstractmethod
    def close(self) -> None:
        """Release camera resources."""

    @property
    @abstractmethod
    def actual_width(self) -> int: ...

    @property
    @abstractmethod
    def actual_height(self) -> int: ...

    @property
    @abstractmethod
    def reported_fps(self) -> float:
        """Reported FPS from the camera driver (0.0 if unavailable)."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Human-readable backend identifier stored in metadata.json."""


class OpenCVCameraSource(CameraSource):
    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 120.0,
    ) -> None:
        self._index = camera_index
        self._req_w = width
        self._req_h = height
        self._req_fps = fps
        self._cap = None
        self._actual_w = 0
        self._actual_h = 0
        self._reported_fps = 0.0
        self._backend = "UNINITIALIZED"

    def open(self) -> None:
        import cv2

        cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
        backend = "CAP_DSHOW"
        if not cap.isOpened():
            cap = cv2.VideoCapture(self._index)
            backend = "DEFAULT"
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {self._index}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._req_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._req_h))
        cap.set(cv2.CAP_PROP_FPS, float(self._req_fps))

        self._cap = cap
        self._actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._backend = f"opencv/{backend}"

    def read(self) -> Optional[np.ndarray]:
        if self._cap is None:
            return None
        ret, frame = self._cap.read()
        return frame if (ret and frame is not None) else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def actual_width(self) -> int:
        return self._actual_w

    @property
    def actual_height(self) -> int:
        return self._actual_h

    @property
    def reported_fps(self) -> float:
        return self._reported_fps

    @property
    def backend_name(self) -> str:
        return self._backend


class DahengCameraSource(CameraSource):
    """Daheng / Galaxy industrial camera via gxipy.

    Always returns BGR frames (MONO8 → cv2.COLOR_GRAY2BGR conversion applied internally).
    reported_fps is 0.0 because gxipy does not expose it; measure real FPS from frames.csv.

    ROI parameters (roi_width, roi_height, roi_offset_x, roi_offset_y) reduce the sensor
    readout area and directly increase achievable FPS.  Pass 0 to keep the camera default
    (full sensor).  Width/Height must be multiples of 4; offsets must be multiples of 2.
    """

    def __init__(
        self,
        device_index: int = 1,
        exposure: float = 5000.0,
        gain: float = 12.0,
        roi_width: int = 0,
        roi_height: int = 0,
        roi_offset_x: int = 0,
        roi_offset_y: int = 0,
    ) -> None:
        self._device_index = device_index
        self._exposure = exposure
        self._gain = gain
        self._roi_width = roi_width
        self._roi_height = roi_height
        self._roi_offset_x = roi_offset_x
        self._roi_offset_y = roi_offset_y
        self._dm = None   # must stay alive — its __del__ calls gx_close_lib()
        self._cam = None
        self._actual_w = 0
        self._actual_h = 0

    def open(self) -> None:
        import gxipy as gx

        dm = gx.DeviceManager()
        self._dm = dm  # keep alive — __del__ calls gx_close_lib()
        dev_num, _ = dm.update_device_list()
        if dev_num == 0:
            raise RuntimeError("No Daheng camera found")
        if self._device_index < 1 or self._device_index > dev_num:
            raise RuntimeError(
                f"Device index {self._device_index} is invalid — gxipy uses 1-based indexing "
                f"({dev_num} device(s) found, valid range: 1..{dev_num})"
            )

        cam = dm.open_device_by_index(self._device_index)
        cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
        cam.ExposureAuto.set(gx.GxAutoEntry.OFF)
        cam.GainAuto.set(gx.GxAutoEntry.OFF)
        cam.PixelFormat.set(gx.GxPixelFormatEntry.MONO8)
        cam.ExposureTime.set(self._exposure)
        cam.Gain.set(self._gain)

        # Apply ROI if requested.  Reset offsets to 0 first so Width/Height
        # cannot exceed the current (offset + size) sensor limit.
        if self._roi_width > 0 or self._roi_height > 0:
            try:
                cam.OffsetX.set(0)
                cam.OffsetY.set(0)
                if self._roi_width > 0:
                    cam.Width.set(self._roi_width)
                if self._roi_height > 0:
                    cam.Height.set(self._roi_height)
                cam.OffsetX.set(self._roi_offset_x)
                cam.OffsetY.set(self._roi_offset_y)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to set Daheng ROI "
                    f"({self._roi_width}x{self._roi_height} @"
                    f"+{self._roi_offset_x}+{self._roi_offset_y}): {exc}"
                ) from exc

        cam.stream_on()
        self._cam = cam
        # Resolution is detected lazily from the first frame in read().

    def read(self) -> Optional[np.ndarray]:
        import cv2

        if self._cam is None:
            return None
        img = self._cam.data_stream[0].get_image(timeout=1000)
        if img is None:
            return None
        arr = img.get_numpy_array()
        if arr is None:
            return None
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if self._actual_w == 0:
            self._actual_h, self._actual_w = bgr.shape[:2]
        return bgr

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.stream_off()
                self._cam.close_device()
            except Exception:
                pass
            self._cam = None
        self._dm = None  # now safe to let DeviceManager call gx_close_lib()

    @property
    def actual_width(self) -> int:
        return self._actual_w

    @property
    def actual_height(self) -> int:
        return self._actual_h

    @property
    def reported_fps(self) -> float:
        return 0.0

    @property
    def backend_name(self) -> str:
        return "daheng/gxipy"


def create_camera_source(
    backend: str,
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: float = 120.0,
    daheng_exposure: float = 5000.0,
    daheng_gain: float = 12.0,
    daheng_roi_width: int = 0,
    daheng_roi_height: int = 0,
    daheng_roi_offset_x: int = 0,
    daheng_roi_offset_y: int = 0,
) -> CameraSource:
    """Factory.  backend must be 'opencv' or 'daheng'."""
    if backend == "opencv":
        return OpenCVCameraSource(
            camera_index=camera_index, width=width, height=height, fps=fps
        )
    if backend == "daheng":
        return DahengCameraSource(
            device_index=camera_index,
            exposure=daheng_exposure,
            gain=daheng_gain,
            roi_width=daheng_roi_width,
            roi_height=daheng_roi_height,
            roi_offset_x=daheng_roi_offset_x,
            roi_offset_y=daheng_roi_offset_y,
        )
    raise ValueError(f"Unknown camera backend: {backend!r}. Use 'opencv' or 'daheng'.")
