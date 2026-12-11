"""Native-radiometry HOT2020 decoder within CSSTrack's HSI3D dataset contract."""
from .hsi3d import HSI3D
from sst_samtrack.data import read_hsi


class HSI3DNative(HSI3D):
    def __init__(self, *args, scale=1023.0, **kwargs):
        self.native_scale = scale
        super().__init__(*args, **kwargs)

    def get_image_loader(self, img_file, cellSize=-1):
        if cellSize != 4:
            raise ValueError("HOT2020 HSI3DNative expects a 4x4 mosaic")
        cube = read_hsi(img_file, bands=16, mosaic_cell=4, scale=self.native_scale)
        return cube.permute(1, 2, 0).numpy()

    def get_name(self):
        return "hsi3d_native"
