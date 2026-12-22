# Asset generators

`models.js` and `arena.js` next to `index.html` are generated. The game itself needs none of this to run.

```
pip install bpy==5.3.1 numpy pillow   # Python 3.13
cd fighters && mkdir -p out/sensei out/shinobi
for who in sensei shinobi; do python bake.py $who 2048 && python compose.py $who; done
python finish.py && python clips.py && python pack.py

cd ../arena
for layer in far torii near ground; do python scene.py $layer; done
python pack.py
```

| Input | Where the scripts look | Source and terms |
| --- | --- | --- |
| Human body, clothes and hair | `$SVS_HUMAN_DATA`, else `fighters/data/ara3d-data/assets` | npm package `ara3d-data` 1.4.0, MakeHuman base data, CC0-1.0 |
| Motion capture (`<trial>.glb`, for example `02_05.glb`) | `$SVS_MOCAP_DATA`, else `fighters/data/mocap` | CMU Graphics Lab Motion Capture Database, GLB skeletons from `huggingface.co/datasets/codepawl/cmu-mocap-glb` |

The motion data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding
from NSF EIA-0196217. It may be used in products, but the data itself may not be resold.

The flex, the leap, the stagger and the ninja's collapse are keyed by hand in `fighters/clips.py`; the other moves
are capture clips retargeted to the game skeleton. All scenery is modelled in `arena/scene.py`.
