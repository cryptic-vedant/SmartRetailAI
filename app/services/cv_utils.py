import cv2
import numpy as np


class CVUtils:
    @staticmethod
    def resize(image, width=640):
        h, w = image.shape[:2]
        ratio = width / w
        height = int(h * ratio)
        return cv2.resize(image, (width, height))

    @staticmethod
    def to_grayscale(image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def gaussian_blur(image, kernel=(5, 5)):
        return cv2.GaussianBlur(image, kernel, 0)

    @staticmethod
    def canny_edges(image, threshold1=100, threshold2=200):
        return cv2.Canny(image, threshold1, threshold2)

    @staticmethod
    def draw_text(image, text, position=(10, 30)):
        cv2.putText(
            image,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    @staticmethod
    def draw_rectangle(image, x, y, w, h):
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)