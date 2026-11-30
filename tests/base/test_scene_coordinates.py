"""Check the business JSON reader and preserved coordinate identities."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from mygi.world.catalog import SceneCatalog
from mygi.config import load_settings


class CatalogChecks(unittest.TestCase):
    def test_scene_identity_initial_filter_bounds_and_original_y(self):
        points = [
            dict(id=f"scene:{scene}:group:100:config:{cid}", scene_id=scene,
                 group_id=100, config_id=cid, kind="gather", item_id=100024,
                 name="test", x=1., y=198.941, z=3., initial=initial)
            for scene, initial, cid in ((3, True, 1), (3, False, 2), (4, True, 1))
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "materials.json"
            path.write_text(json.dumps(dict(points=points)), encoding="utf-8")
            catalog = SceneCatalog(path)
            selected = catalog.materials(item_id=100024)
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0]["y"], 198.941)
            self.assertEqual(len(catalog.materials("test", initial_only=False)), 2)
            self.assertEqual(len(catalog.materials(item_id=100024, scene_id=4)), 1)
            self.assertEqual(catalog.materials("test", bounds=(2, 2, 4, 4)), [])
            selected[0]["x"] = 999.
            self.assertEqual(catalog.get(points[0]["id"])["x"], 1.)
            with self.assertRaises(KeyError):
                catalog.get("not-an-instance")
            with self.assertRaises(ValueError):
                catalog.materials("test", item_id=100024)
            path.write_text(json.dumps(dict(points=[points[0], points[0]])), encoding="utf-8")
            with self.assertRaises(ValueError):
                SceneCatalog(path)

    def test_business_file_preserves_all_collectibles_and_investigations(self):
        points = json.loads((load_settings().data / "materials.json").read_text(encoding="utf-8"))["points"]
        self.assertEqual(len(points), 40080)
        self.assertEqual(len({p["id"] for p in points}), 40080)
        self.assertEqual(sum(p["kind"] == "gather" for p in points), 35125)
        self.assertEqual(sum(p["kind"] == "investigation" for p in points), 4955)
        for p in points:
            self.assertEqual(p["id"],
                             f'scene:{p["scene_id"]}:group:{p["group_id"]}:config:{p["config_id"]}')
            self.assertTrue(all(math.isfinite(p[k]) for k in "xyz"))
        catalog = SceneCatalog(load_settings().data / "materials.json")
        point = catalog.get("scene:3:group:133001807:config:3331")
        self.assertEqual([point[k] for k in "xyz"], [1980.827, 198.941, -1330.152])
        self.assertEqual(len(catalog.materials("\u98ce\u8f66\u83ca")), 82)
        self.assertEqual(len(catalog.materials("\u91d1\u9c7c\u8349")), 121)
        self.assertEqual(len(catalog.materials("\u6811\u8393")), 2483)


if __name__ == "__main__":
    unittest.main()
