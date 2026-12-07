import cv2
import numpy as np

from camera import LatestFrameCamera


class FakeCapture:
    def __init__(self):
        self.open = True
        self.value = 0
        self.properties = {
            cv2.CAP_PROP_FRAME_WIDTH: 640,
            cv2.CAP_PROP_FRAME_HEIGHT: 480,
        }

    def isOpened(self):
        return self.open

    def set(self, key, value):
        self.properties[key] = value
        return True

    def get(self, key):
        return self.properties.get(key, 0)

    def read(self):
        self.value += 1
        return True, np.full((4, 4, 3), self.value % 255, dtype=np.uint8)

    def release(self):
        self.open = False


def test_latest_frame_camera_uses_bounded_latest_frame_queue(monkeypatch):
    fake = FakeCapture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: fake)
    camera = LatestFrameCamera(width=640, height=480)
    success, frame = camera.read(timeout=1.0)
    camera.release()
    assert success
    assert frame.shape == (4, 4, 3)
    assert camera.actual_width == 640 and camera.actual_height == 480
    assert camera.frames.maxsize == 1
