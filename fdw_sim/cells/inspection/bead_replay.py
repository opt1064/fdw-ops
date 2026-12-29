"""Regrade saved camera images independently of the rendering scene."""
import hashlib

import numpy as np
from PIL import Image

from fdw_sim.cells.inspection.bead_disposition import run_disposition
from fdw_sim.cells.inspection.bead_vision import measure, summarize, N


def replay(report, frames, *, strips=False):
    camera = report["camera"]
    batch = []
    if (report["status"] != "PASSED_SIMULATED_BEAD_INSPECTION" or report["errors"] or len(report["scans"]) != 3):
        raise ValueError("expected a complete three-part scan")
    for i, record in enumerate(report["scans"]):
        rows = []
        if len(record["observations"]) != N:
            raise ValueError("incomplete camera evidence")
        for j, sample in enumerate(record["observations"]):
            number = i*N + j
            path = frames/("strips" if strips else "sensor")/f"{number:05d}.png"
            with Image.open(path) as image:
                raw = np.asarray(image)
            if sample["image_index"] != number:
                raise ValueError(f"frame order mismatch at {path}")
            if strips:
                if raw.shape != (7, 960, 3) or raw.dtype != np.uint8:
                    raise ValueError("invalid saved strip")
                # Re-insert just the observed rows. The detector only reads
                # the five central rows, and uses the camera projection.
                y = sample["sample_y_px"]
                frame = np.zeros((540, 960, 3), np.uint8)
                frame[y-3:y+4] = raw
            else:
                frame = raw
                if hashlib.sha256(raw.tobytes()).hexdigest() != sample["rgb_sha256"]:
                    raise ValueError(f"RGB digest mismatch at {path}")
            measured = measure(frame, camera)
            if any(sample[k] != v for k, v in measured.items()):
                raise ValueError(f"inconsistent measurement at {path}")
            rows.append(measured)
        scan = summarize(rows)
        if any(record[k] != v for k, v in scan.items()):
            raise ValueError("inconsistent scan summary")
        batch.append(dict(part_id=record["part_id"], **scan))
    result = run_disposition(batch)
    if result != report["disposition"]:
        raise ValueError("disposition mismatch")
    return dict(frames=N*len(batch), source="strips" if strips else "full_rgb", results=result["results"])
