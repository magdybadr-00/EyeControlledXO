import logging
import queue
import threading
import time

import cv2


logger = logging.getLogger(__name__)


class LatestFrameCamera:
    def __init__(self, index=0, width=1280, height=720):
        self.capture = self._open_camera(index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.actual_width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(
            "Webcam opened at %sx%s",
            self.actual_width,
            self.actual_height
        )

        self.frames = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._capture_loop,
            name="eye-xo-camera",
            daemon=True
        )
        self.thread.start()

    @staticmethod
    def _open_camera(index):
        backends = []
        if hasattr(cv2, "CAP_DSHOW"):
            backends.append(cv2.CAP_DSHOW)
        backends.append(cv2.CAP_ANY)

        for backend in backends:
            capture = cv2.VideoCapture(index, backend)
            if capture.isOpened():
                logger.info("Webcam opened with backend %s", backend)
                return capture
            capture.release()

        return cv2.VideoCapture(index)

    def isOpened(self):
        return self.capture.isOpened()

    def _capture_loop(self):
        while not self.stop_event.is_set():
            success, frame = self.capture.read()
            if not success:
                time.sleep(0.01)
                continue

            packet = (time.monotonic(), frame)
            try:
                self.frames.put_nowait(packet)
            except queue.Full:
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.frames.put_nowait(packet)
                except queue.Full:
                    pass

    def read(self, timeout=1.0):
        try:
            packet = self.frames.get(timeout=timeout)
        except queue.Empty:
            return False, None

        while True:
            try:
                packet = self.frames.get_nowait()
            except queue.Empty:
                break
        return True, packet[1]

    def release(self):
        self.stop_event.set()
        # Releasing while the thread is inside read() can crash the process.
        if self.thread.is_alive():
            self.thread.join(timeout=3.0)
        if not self.thread.is_alive():
            self.capture.release()
