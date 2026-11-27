import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pillow_heif import register_heif_opener

from scripts.calibrate import load_normal, thresholds
from scripts.prepare_dataset import assign
from src.detector import (common_area, distance_map, image_score, normalize, patches, prepare,
                          project, OverlapError)
from src.photo_io import file_hash, read_photo


class DetectorTests(unittest.TestCase):
    def test_mobile_formats_and_orientation(self):
        register_heif_opener()
        image = Image.new("RGB",(48,32),"black")
        ImageDraw.Draw(image).rectangle((0,0,19,14),fill="white")
        exif = Image.Exif()
        exif[274] = 6
        with tempfile.TemporaryDirectory() as root:
            for ext in ("jpg","png","webp","heic","heif"):
                with self.subTest(ext=ext):
                    path = Path(root)/("camera."+ext)
                    kwargs = {"format":"HEIF"} if ext in ("heic","heif") else {}
                    image.save(path,exif=exif.tobytes(),**kwargs)
                    original = file_hash(path)
                    with read_photo(path) as displayed:
                        self.assertEqual(displayed.size,(32,48))
                        self.assertGreater(displayed.getpixel((28,4))[0],200)
                    self.assertEqual(file_hash(path),original)

    def test_normalization_and_cosine(self):
        vecs = np.array([[[0,0],[1e-10,0],[3,4]]],np.float32)
        np.testing.assert_allclose(normalize(vecs),[[[0,0],[0,0],[0.6,0.8]]])
        mask = np.ones((1,1),bool)
        def score(x,y):
            return distance_map(np.array([[x]],np.float32),np.array([[y]],np.float32),mask,mask,"cnn").item()
        self.assertEqual(score([0,0],[0,0]),0)
        self.assertEqual(score([1,0],[0,0]),0.5)
        self.assertEqual(score([0,1],[1,0]),1)
        self.assertEqual(score([1,0],[-1,0]),2)

    def test_alpha_compositing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"alpha.png"
            Image.new("RGBA",(1,1),(255,0,0,128)).save(path)
            with read_photo(path) as image:
                self.assertEqual(image.getpixel((0,0)),(255,127,127))

    def test_radius_corners_and_invalid_candidates(self):
        mat = np.zeros((5,5,2),np.float32)
        mat[...,0]=1
        test=mat.copy()
        test[0,0]=[0,1]
        valid=np.ones((5,5),bool)
        for method in ("cnn","rgb"):
            ref=mat.copy()
            ref[2,2]=[0,1]   # Outside the query's 3 by 3 neighborhood.
            self.assertGreater(distance_map(ref,test,valid,valid,method)[0,0],0)
            ref[1,1]=[0,1]
            self.assertEqual(distance_map(ref,test,valid,valid,method)[0,0],0)
            eligible=valid.copy()
            eligible[1,1]=False
            self.assertGreater(distance_map(ref,test,eligible,valid,method)[0,0],0)

    def test_shared_geometry_and_rejection(self):
        ref=prepare(Image.new("RGB",(310,150)))
        query=prepare(Image.new("RGB",(320,160)))
        self.assertEqual(query.box,(0,96,384,192))
        valid=common_area(ref.valid,query.valid)
        self.assertTrue(np.all(~valid | query.valid))
        cnn=np.zeros((48,48,128),np.float32)
        for a,b,method in ((cnn,cnn,"cnn"),(patches(ref),patches(query),"rgb")):
            scores=distance_map(a,b,ref.valid,valid,method)
            np.testing.assert_array_equal(np.isfinite(scores),valid)
            self.assertEqual(image_score(scores,valid),0)
        thin=prepare(Image.new("RGB",(1000,10)))
        with self.assertRaises(OverlapError):
            common_area(query.valid,thin.valid)
        with self.assertRaises(OverlapError):
            common_area(np.zeros_like(valid),valid)
        half=np.ones((48,48),bool)
        half[:12]=False
        ok=common_area(half,np.ones_like(half))
        self.assertFalse(ok[10,15])
        self.assertTrue(ok[11,15])

    def test_resized_patch_rgb_mean(self):
        test=prepare(Image.new("RGB",(384,384),"red"))
        ref=prepare(Image.new("RGB",(384,384),"black"))
        score=distance_map(patches(ref),patches(test),ref.valid,test.valid,"rgb")
        np.testing.assert_allclose(score,1/3,rtol=1e-6)

    def test_top_one_percent_and_ties(self):
        values=np.arange(2304,dtype=np.float32).reshape(48,48)
        valid=np.ones_like(values,bool)
        self.assertEqual(image_score(values,valid),np.mean(values.ravel()[-24:]))
        valid[:]=False
        with self.assertRaises(OverlapError):
            image_score(values,valid)
        valid[7,7]=True
        self.assertEqual(image_score(values,valid),values[7,7])
        for vector,count in [(list(range(40)),2),([1.0]*40,0)]:
            t=thresholds(vector,[np.arange(1000)])
            self.assertEqual(t["image_threshold"],sorted(vector)[37])
            self.assertEqual(t["validation_false_alarms"],count)
            self.assertEqual(t["spatial_threshold"],994)
            self.assertEqual(t["display_max"],998)

    def test_native_map_and_invalid_edges(self):
        frame=prepare(Image.new("RGB",(320,160)))
        grid=np.zeros((48,48),np.float32)
        grid[30,36]=1
        valid=frame.valid.copy()
        valid[:,0]=False
        grid[~valid]=np.nan
        back=project(grid,valid,frame)
        self.assertEqual(back.shape,(160,320))
        self.assertTrue(np.isnan(back[:,0]).all())
        y,x=np.unravel_index(np.nanargmax(back),back.shape)
        self.assertLess(abs(x-243),2)
        self.assertLess(abs(y-123),2)

    def test_split_selection_and_test_guard(self):
        rows=[dict(image_id=f"board/{i}",pixel_sha256=str(i),official_split="train" if i<50 else "test",
                   partition="reserve" if i<50 else "test") for i in range(52)]
        thumbs=np.tile(np.arange(52,dtype=np.int16)[:,None]*4,(1,1024))
        thumbs[0]=thumbs[50]
        rows[0]["pixel_sha256"]=rows[50]["pixel_sha256"]
        assign(rows,thumbs)
        self.assertEqual(rows[0]["partition"],"reserve")
        self.assertEqual(sum(r["partition"]=="reference" for r in rows),1)
        self.assertEqual(sum(r["partition"]=="validation" for r in rows),40)
        for label in ("normal","anomaly"):
            with self.assertRaises(ValueError):
                load_normal(dict(official_split="test",label=label,partition="test"))
