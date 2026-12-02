"""Read the exact published DIV2K validation ×4 bicubic inputs."""

from contextlib import contextmanager
from hashlib import file_digest
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

from PIL import Image

from .core import digest

ARCHIVE = "DIV2K_valid_LR_bicubic_X4.zip"
SOURCE = f"https://data.vision.ee.ethz.ch/cvl/DIV2K/{ARCHIVE}"
SHA256 = "a50a5d1c4b88de4e8d300d8fb2b904c52fe93b2b298a4899697760d7cbb6d553"


class OfficialValidationLR:
    def __init__(self, archive):
        self.archive = archive
        members = [name for name in archive.namelist() if not name.endswith("/")]
        self.members = {PurePosixPath(name).name: name for name in members}
        expected = {f"{sample:04d}x4.png" for sample in range(801, 901)}
        if self.members.keys() != expected or len(members) != len(expected):
            raise ValueError("official LR archive does not contain the expected validation images")

    def load(self, hr_name, reference_size, scale):
        member = self.members[f"{PurePosixPath(hr_name).stem}x4.png"]
        data = self.archive.read(member)
        with Image.open(BytesIO(data)) as image:
            if image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"official LR image must be single-frame RGB: {member}")
            if tuple(axis * scale for axis in image.size) != reference_size:
                raise ValueError(f"official LR dimensions do not align with HR: {member}")
            rgb = image.copy()
            rgb.info.clear()
        return rgb, {"member": member, "sha256": digest(data)}


@contextmanager
def open_official_lr(path):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"official DIV2K LR archive SHA-256 mismatch: {path}")
        stream.seek(0)
        with ZipFile(stream) as archive:
            yield OfficialValidationLR(archive)
