"""Static planning identities. Search consumes phases, not primitive branches."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Primitive:
    name: str
    generator: str
    dependencies: tuple[str, ...]
    pairs: tuple[tuple[str, str], ...]
    uses: tuple[str, ...]
    pricing: str = 'surface'


PRIMITIVES = (
    Primitive('walk', 'ground', ('states',), (('stand','stand'),), ('walk',)),
    Primitive('climb', 'ground', ('states',), (('climb','climb'),), ('climb',)),
    Primitive('attach', 'ground', ('states',), (('stand','climb'),('climb','stand')), ('walk','climb','attach')),
    Primitive('mantle', 'ground', ('states',), (('climb','stand'),), ('walk','climb','mantle')),
    Primitive('drop', 'air', ('states', 'departures'), (('stand','stand'),), ('walk','drop')),
    Primitive('glide', 'air', ('states', 'departures', 'flight'), (('stand','stand'),), ('walk','glide')),
    Primitive('jump', 'ground', ('states',), (('stand','stand'),), ('jump',)),
    Primitive('glide_attack', 'glide_attack', ('states', 'departures', 'flight'),
              (('stand','stand'),), ('walk','glide','drop','glide_attack')),
    Primitive('swim', 'water', ('water',), (('float','float'),), ('swim',), 'water'),
    Primitive('enter_water', 'water', ('water','states'), (('stand','float'),), ('walk','swim','enter_water'), 'water'),
    Primitive('leave_water', 'water', ('water','states'), (('float','stand'),), ('walk','swim','leave_water'), 'water'),
    Primitive('glide_water', 'water', ('water','flight'), (('stand','float'),), ('walk','glide','swim','enter_water','glide_water'), 'water'),
    Primitive('drop_water', 'water', ('water','departures'), (('stand','float'),), ('walk','drop','swim','enter_water','drop_water'), 'water'),
    Primitive('glide_attack_water', 'water', ('water','flight'), (('stand','float'),),
              ('walk','glide','drop','swim','enter_water','glide_attack_water'), 'water'),
    Primitive('climb_water', 'water', ('water','states'), (('climb','float'),), ('climb','drop','swim','enter_water','climb_water'), 'water'),
)
from mygi.navigation.surface.contracts import NAMES

if len({p.name for p in PRIMITIVES}) != len(PRIMITIVES) or any(p.name not in NAMES for p in PRIMITIVES):
    raise ValueError("Primitive bindings differ from stable graph codes")

