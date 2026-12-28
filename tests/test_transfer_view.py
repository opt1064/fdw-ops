"""Capture completion must account for every numbered file."""
from unittest.mock import Mock

from fdw_sim.visualization.transfer_view import TransferCapture


def test_capture_waits_for_incomplete_middle_frame_and_rejects_gaps(tmp_path):
    capture = TransferCapture.__new__(TransferCapture)
    capture.fps = 12
    capture.count, capture.stride, capture.steps = 3, 10, 32
    capture.directory, capture.error = tmp_path, None
    app = Mock()
    end = b"\0\0\0\0IEND\xaeB\x60\x82"
    start = b"\x89PNG\r\n\x1a\n"
    for i in (0, 2, 3):
        (tmp_path / f"{i:05d}.png").write_bytes(start + end)
    path = tmp_path / "00001.png"
    path.write_bytes(start)
    partial = capture.finish(app)
    assert not partial["complete"] and partial["missing_or_incomplete"] == [1]
    app.update.side_effect = lambda: path.write_bytes(start + end)
    assert capture.finish(app)["complete"]
    capture.steps = 40
    assert not capture.finish(app)["complete"]
