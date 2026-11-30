"""Immutable route preferences, separate from physical motion parameters."""
from dataclasses import dataclass
import hashlib
import json
import math

from .contracts import NAMES, RETIRED_CODES


@dataclass(frozen=True)
class Preference:
    mode: str
    factor: float = 1.
    enabled: bool = True

    def __post_init__(self):
        if self.mode not in NAMES or NAMES.index(self.mode) in RETIRED_CODES:
            raise ValueError('Unknown active movement: '+self.mode)
        if not math.isfinite(self.factor) or self.factor < 0:
            raise ValueError('Movement factors must be finite and nonnegative')
        if type(self.enabled) is not bool:raise ValueError('enabled must be boolean')


@dataclass(frozen=True)
class RegionPreference:
    minimum: tuple[float,float,float]
    maximum: tuple[float,float,float]
    movements: tuple[Preference,...]

    def __post_init__(self):
        object.__setattr__(self,'minimum',tuple(self.minimum))
        object.__setattr__(self,'maximum',tuple(self.maximum))
        object.__setattr__(self,'movements',tuple(self.movements))
        if (len(self.minimum)!=3 or len(self.maximum)!=3 or
            not all(math.isfinite(x) for x in (*self.minimum,*self.maximum)) or
            any(a>=b for a,b in zip(self.minimum,self.maximum))):
            raise ValueError('A local preference requires finite nonempty XYZ bounds')
        if len({p.mode for p in self.movements})!=len(self.movements):
            raise ValueError('Duplicate regional movement preference')


@dataclass(frozen=True)
class CostPolicy:
    movements: tuple[Preference,...] = ()
    regions: tuple[RegionPreference,...] = ()
    connections: tuple[Preference,...] = ()

    def __post_init__(self):
        for name in ('movements','regions','connections'):object.__setattr__(self,name,tuple(getattr(self,name)))
        if len({p.mode for p in self.movements})!=len(self.movements):
            raise ValueError('Duplicate movement preference')
        if len({p.mode for p in self.connections})!=len(self.connections):
            raise ValueError('Duplicate connection preference')

    @classmethod
    def from_document(cls,document):
        if not isinstance(document,dict) or set(document)-{'movements','regions','connections'}:
            raise ValueError('Policy supports only movements, connections and regions')
        def preferences(value):
            if not isinstance(value,dict):raise ValueError('movements must be an object')
            result=[]
            for mode,setting in sorted(value.items()):
                if not isinstance(setting,dict) or set(setting)-{'factor','enabled'}:
                    raise ValueError('Movement preference supports factor and enabled')
                result.append(Preference(mode,**setting))
            return tuple(result)
        regions=[]
        for row in document.get('regions',[]):
            if set(row)!={'minimum','maximum','movements'}:raise ValueError('Invalid regional preference')
            regions.append(RegionPreference(tuple(row['minimum']),tuple(row['maximum']),preferences(row['movements'])))
        return cls(preferences(document.get('movements',{})),tuple(regions),preferences(document.get('connections',{})))

    def document(self):
        def settings(rows):return {p.mode:dict(factor=p.factor,enabled=p.enabled) for p in rows}
        return dict(movements=settings(self.movements),connections=settings(self.connections),regions=[dict(minimum=r.minimum,maximum=r.maximum,
                    movements=settings(r.movements)) for r in self.regions])

    @property
    def identity(self):
        return hashlib.sha256(json.dumps(self.document(),sort_keys=True,separators=(',',':')).encode()).hexdigest()
