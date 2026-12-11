import numpy as np
import torch
import cv2
from sst_samtrack.data import read_hsi, pad_bands


def test_true_15_channel_cube_and_padding(tmp_path):
    raw = np.arange(15 * 8 * 9, dtype=np.uint16).reshape(8, 9, 15)
    path = tmp_path / "cube.npy"
    np.save(path, raw)
    cube = read_hsi(path, 15, scale=1000)
    padded, valid = pad_bands(cube, 25)
    assert cube.shape == (15, 8, 9)
    assert valid.sum() == 15
    assert torch.equal(padded[0], torch.from_numpy(raw[:, :, 0].astype(np.float32) / 1000))
    assert padded[15:].count_nonzero() == 0


def test_25_channel_mosaic_band_order(tmp_path):
    # Each 5x5 tile cell has a distinct band ID, for explicit decoder order verification.
    mosaic = np.tile(np.arange(25, dtype=np.uint8).reshape(5, 5), (2, 3))
    path = tmp_path / "mosaic.tif"
    assert cv2.imwrite(str(path), mosaic)
    cube = read_hsi(path, 25, mosaic_cell=5, scale=25)
    assert cube.shape == (25, 2, 3)
    assert torch.allclose(cube[:, 0, 0], torch.arange(25, dtype=torch.float32) / 25)
