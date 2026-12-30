import unittest
import tempfile
from pathlib import Path
from vision.severity_phase2 import texture_proxy_e10 as e


def group(name="one"):
    common={"split":"train","scene_group_id":name,"width":"448","height":"448"}
    clean=f"clean/{name}.png"
    return [
        {**common,"label_index":"0","image_id":name,"image_path":clean,"clean_path":clean},
        {**common,"label_index":"1","image_id":name,"image_path":f"light/{name}.png","clean_path":""},
        {**common,"label_index":"2","image_id":name+"_medium","image_path":f"medium/{name}.png","clean_path":clean},
        {**common,"label_index":"3","image_id":name,"image_path":f"heavy/{name}.png","clean_path":clean},
    ]


class E10Tests(unittest.TestCase):
    def test_reference_plan_clean_is_training_only(self):
        rows=group()+group("two")+group("incomplete")[:3]
        plan=e.reference_plan(rows)
        self.assertEqual(len(plan),8)
        self.assertEqual(set(plan.values()),{Path("datasets/clean/one.png"),Path("datasets/clean/two.png")})

    def test_refuses_validation(self):
        r=group();r[0]["split"]="validation"
        with self.assertRaisesRegex(ValueError,"training rows"):e.reference_plan(r)

    def test_refuses_mismatch(self):
        r=group();r[-1]["clean_path"]="wrong.png"
        with self.assertRaisesRegex(RuntimeError,"Ambiguous"):e.reference_plan(r)

    def test_refuses_misaligned_geometry(self):
        r=group();r[2]["height"]="449"
        with self.assertRaisesRegex(RuntimeError,"Ambiguous"):e.reference_plan(r)

    def test_refuses_wrong_light_id(self):
        r=group();r[1]["image_id"]="other"
        with self.assertRaisesRegex(RuntimeError,"Ambiguous"):e.reference_plan(r)

    def test_duplicates_excluded(self):
        r=group();r.append(dict(r[-1]))
        self.assertEqual(e.reference_plan(r),{})

    def test_residual_proxy_against_constant_reference(self):
        import numpy as np
        from PIL import Image
        mean=np.array(e.MEAN,dtype=np.float32)[None,:,None,None]
        std=np.array(e.STD,dtype=np.float32)[None,:,None,None]
        class Patches:
            def __init__(self,intensity):
                self.array=(np.full((4,3,224,224),intensity/255,dtype=np.float32)-mean)/std
            def numpy(self):return self.array
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"ref.png";Image.new("RGB",(448,448),(100,100,100)).save(p)
            low=e.patch_residual_proxy(Patches(100),p,(448,448))
            high=e.patch_residual_proxy(Patches(120),p,(448,448))
            self.assertAlmostEqual(low,0,places=4)
            self.assertAlmostEqual(high,3.044522,places=4)

    def test_feature_dimensions(self):
        self.assertEqual(e.TEXTURE_DIM,120)
        self.assertEqual(e.INPUT_DIM,1848)


if __name__=="__main__":unittest.main()
