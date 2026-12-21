"""Analysis parameters, kept apart from the analysis code so that the window can start
without loading the image-processing libraries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

ANGLE_WARN_DEG = 38.0        # warn if GFP/autofluorescence separation falls below this
STALE_DAYS = 90              # warn if the reference set is older than this


@dataclass
class Params:
    """Every analysis parameter, recorded verbatim into run_settings.txt."""
    # spectral unmixing
    reference_set: str = ""           # path of the reference-set .json
    analysed_component: str = ""      # component measured ("" = the set's main signal)
    af_source: str = "reference"      # autofluorescence spectrum: 'reference', 'controls'
                                      # (from control images without GFP) or 'per_image'
    af_control_files: list = field(default_factory=list)
    strict_settings_match: bool = False   # refuse images taken with other settings
    min_extra_bands: int = 1          # bands needed beyond the number of components
    despike_z: float = 12.0           # unmixing blow-up pixels: robust SDs above local median
    despike_size: int = 5
    angle_warn_deg: float = ANGLE_WARN_DEG
    stale_days: int = STALE_DAYS
    # what is measured
    blind_review: bool = False        # review in shuffled order without condition or file names
    z_projection: str = "max"         # 'max', 'sum' or 'slice' (one slice, chosen for each
                                      # image in the review window)
    # gut granules: left out of the outline using the autofluorescence image
    exclude_granules: bool = False
    granule_k_sigma: float = 3.0
    granule_dilate_um: float = 0.3
    granule_min_area_um2: float = 0.1
    # puncta
    puncta_k_sigma: float = 2.5
    puncta_min_area_um2: float = 0.078
    puncta_smooth_px: float = 1.0
    background_radius_um: float = 0.0
    shape_factors: bool = True
    shape_stability: bool = False
    # outline: the review window's Auto outline button (cell bodies; check it)
    auto_outline: bool = False
    auto_outline_width_um: float = 1.6
    # outputs and re-use
    save_tifs: bool = True
    save_unmixed_stack: bool = True   # unmixed/<name>_<component>.tif, 32-bit, calibrated
    save_qc: bool = True
    thresholds_file: str = ""
    classifier_file: str = ""

    def to_dict(self):
        return asdict(self)
