HUD crops from the existing live run `20261123T153028-de608ceb10`, frames
20, 130, 160 and 190. Original JPEGs are under that run's `frames/` directory.
Each source was resized to 1920×1080, then cropped to x=1010:1200,
y=300:780 without retouching. Tests restore this crop at its original position.

These preserve historical depletion/hidden frames; current tests use the fixed-mask
contract and stable named live crops below. Frame 160 still has a visible depleted track. The
fractions are visual estimates, not decoded game stamina ground truth. They
do not establish recognition accuracy across characters, layouts or scenes.

Live crops in `live/` use x=990:1240, y=230:850 at 1920x1080.
Numbered crops are from `20261124T104308-ccace624f1` (appearance/recovery).
Named depletion crops are from `20261124T110410-4670913b3c` frames
315, 428, 551, 662, and `20261124T110741-4bed6876ed` frames 96, 876.
Labels are approximate visual fractions, not native game values. They cover
stable yellow fill down to about 25%; red/empty tests remain synthetic.
The depleted-80 crop has a shifted HUD arc and is outside the fixed-position
calibration; it is retained as evidence, not counted as a passing sample.
