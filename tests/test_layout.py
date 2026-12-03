"""Layout auto-detection on the shapes of widely used public datasets."""
import pytest

from hsipreview.layout import guess_layout, layout_to_axes, validate_layout

# (name, stored shape, expected layout)
KNOWN = [
    ("Indian Pines .mat", (145, 145, 200), "HWC"),
    ("Indian Pines torch", (200, 145, 145), "CHW"),
    ("Pavia University", (610, 340, 103), "HWC"),
    ("Pavia Centre", (1096, 715, 102), "HWC"),
    ("Salinas", (512, 217, 224), "HWC"),
    ("Salinas corrected", (512, 217, 204), "HWC"),
    ("KSC", (512, 614, 176), "HWC"),
    ("Botswana", (1476, 256, 145), "HWC"),
    ("Houston 2013", (349, 1905, 144), "HWC"),
    ("Houston 2018", (601, 2384, 48), "HWC"),
    ("Urban", (307, 307, 162), "HWC"),
    ("Samson", (95, 95, 156), "HWC"),
    ("Jasper Ridge", (100, 100, 198), "HWC"),
    ("Cuprite S1", (250, 190, 188), "HWC"),
    ("Chikusei", (2517, 2335, 128), "HWC"),
    ("Xiongan", (3750, 1580, 256), "HWC"),
    ("WHU-Hi LongKou", (550, 400, 270), "HWC"),
    ("WHU-Hi HanChuan", (1217, 303, 274), "HWC"),
    ("WHU-Hi HongHu", (940, 475, 270), "HWC"),
    ("CAVE", (512, 512, 31), "HWC"),
    ("Harvard", (1040, 1392, 31), "HWC"),
    ("KAUST", (482, 512, 34), "HWC"),
    ("ARAD-1K", (482, 512, 31), "HWC"),
    ("HSI-Drive v2", (216, 409, 25), "HWC"),
    ("Hyperspectral City v2", (1422, 1889, 128), "HWC"),
    ("TIVITA (as read by htc)", (480, 640, 100), "HWC"),
    ("PRISMA VNIR BIL", (1000, 66, 1000), "HCW"),
    ("PRISMA SWIR BIL", (1000, 173, 1000), "HCW"),
    ("Specim FX10 BIL scan", (1500, 224, 1024), "HCW"),
    ("long push-broom strip HWC", (10000, 640, 224), "HWC"),
    ("FX17 strip HWC", (4000, 384, 288), "HWC"),
    ("PaviaU torch", (103, 610, 340), "CHW"),
    ("CAVE torch", (31, 512, 512), "CHW"),
    ("RGB torch", (3, 224, 224), "CHW"),
    ("patch 9x9x200", (9, 9, 200), "HWC"),
    ("patch 200x9x9", (200, 9, 9), "CHW"),
    ("small cube many bands", (40, 30, 600), "HWC"),
    ("batch NCHW", (64, 200, 9, 9), "NCHW"),
    ("batch NHWC", (64, 11, 11, 103), "NHWC"),
    ("time series NCHW", (12, 4, 512, 512), "NCHW"),
    ("2-D band", (512, 512), "HW"),
]


@pytest.mark.parametrize("name,shape,expected", KNOWN, ids=[k[0] for k in KNOWN])
def test_known_dataset_shapes(name, shape, expected):
    lay, reason = guess_layout(shape)
    assert lay == expected, f"{name}: {lay} ({reason})"


def test_hint_resolves_ambiguity():
    assert guess_layout((40, 30, 600), n_bands_hint=40)[0] == "CHW"
    assert guess_layout((23, 11, 17), n_bands_hint=11)[0] == "HCW"


def test_validate_and_axes():
    assert validate_layout("nchw", 4) == "NCHW"
    with pytest.raises(ValueError):
        validate_layout("HHC", 3)
    with pytest.raises(ValueError):
        validate_layout("HWC", 4)
    axes, fixed = layout_to_axes("NCHW", [5])
    assert axes == (2, 3, 1) and fixed == {0: 5}
