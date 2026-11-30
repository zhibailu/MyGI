"""Install the explicit production capability configuration in isolated projects."""
from shutil import copyfile
from mygi.config import load_settings


def install_planning_resources(project):
    (project/'config').mkdir(parents=True,exist_ok=True)
    copyfile(load_settings().project/'config/planning-resources.toml',
             project/'config/planning-resources.toml')
