"""Environment-driven local paths; set SST_HOT2020_TEST for evaluation."""
import os
from pathlib import Path
from .environment import EnvSettings


def local_env_settings():
    settings = EnvSettings()
    project = Path(__file__).resolve().parents[3]
    settings.prj_dir = str(project)
    settings.save_dir = os.environ.get("SST_SAVE_DIR", str(project / "output"))
    settings.results_path = str(Path(settings.save_dir) / "test" / "tracking_results")
    settings.result_plot_path = str(Path(settings.save_dir) / "test" / "result_plots")
    settings.hot2020_path = os.environ.get("SST_HOT2020_TEST", "")
    settings.imec25_path = os.environ.get("SST_IMEC25_TEST", "")
    return settings
