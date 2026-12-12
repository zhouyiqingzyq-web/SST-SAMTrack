"""Parameters for the inherited CSSTrack evaluation runner."""
from pathlib import Path
import os
from lib.test.utils import TrackerParams
from lib.test.evaluation.environment import env_settings
from lib.config.sst_samtrack.config import cfg, update_config_from_file


def parameters(yaml_name: str):
    params = TrackerParams()
    project = Path(env_settings().prj_dir)
    update_config_from_file(project / "experiments" / "sst_samtrack" / (yaml_name + ".yaml"))
    params.cfg = cfg
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE
    params.checkpoint = None
    params.device = os.environ.get("SST_TRACK_DEVICE", "auto")
    params.save_all_boxes = False
    return params
