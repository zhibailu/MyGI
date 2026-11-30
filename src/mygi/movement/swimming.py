"""Ordinary swimming planning parameters, independent of live execution."""
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class SwimmingModel:
    stamina_per_second: float
    evidence: str
    start_height_ratio: float = .8

    @classmethod
    def load(cls, project):
        project = Path(project)
        config = tomllib.loads((project/'config/swimming.toml').read_text(encoding='utf-8'))
        facts = json.loads((project/config['source']).read_text(encoding='utf-8'))
        policy=facts['planning'] | config.get('planning',{})
        rate=policy['ordinary_charge']/policy['ordinary_charge_interval_seconds']
        return cls(config.get('stamina_per_second',rate),config['source'],
                   facts['native_defaults']['start_swim_height_ratio'])

    def __post_init__(self):
        if not isfinite(self.stamina_per_second) or self.stamina_per_second <= 0 or not self.evidence:
            raise ValueError('Sourced positive ordinary swimming consumption required')
