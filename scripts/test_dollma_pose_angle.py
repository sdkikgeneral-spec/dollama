"""dollma_pose_angle の検査: 答えの分かっている合成画像を測る。"""
import os
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_pose_angle as pa  # noqa: E402


def arm(deg, shift=0):
    """肘 (200,300) から右上へ伸びる腕。deg だけ反時計回りに回す。"""
    a = np.radians(40 + deg)
    im = Image.new("L", (512, 512), 255)
    dr = ImageDraw.Draw(im)
    f = lambda r: (200 + shift + r * np.cos(a), 300 - r * np.sin(a))  # noqa: E731
    dr.line([f(0), f(200)], fill=0, width=40)
    dr.ellipse([f(200)[0] - 32, f(200)[1] - 32, f(200)[0] + 32, f(200)[1] + 32], fill=90)
    return np.asarray(im.filter(ImageFilter.GaussianBlur(3)), float)


@pytest.mark.parametrize("deg,shift", [(0, 0), (1, 0), (5, 3), (20, -4)])
def test_known_angle(deg, shift):
    a = np.radians(40)
    got, s = pa.forearm_turn(arm(0), arm(deg, shift), (200, 300), (200 + 200 * np.cos(a), 300 - 200 * np.sin(a)))
    assert abs(got - deg) < 0.4 and s > 0.95
