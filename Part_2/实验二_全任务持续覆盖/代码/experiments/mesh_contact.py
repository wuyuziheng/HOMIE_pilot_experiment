"""Geometry guard for G1 torso/tray and palms/ball at each measured control step."""
from functools import lru_cache
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from tray_asset import SOURCE, TRAY, hand_links


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory(prefix="g1_geometry_") as tmp:
        library = Path(tmp)/"contact.so"
        compiler = os.environ.get('CXX', 'g++')
        subprocess.run([compiler, "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp",
                        str(source), "-o", str(library)], check=True)
        return ctypes.CDLL(str(library))


class MeshContact:
    def __init__(self, radius):
        self.radius = radius
        self.lib = _library()
        self.lib.create_scene.restype = ctypes.c_void_p
        self.lib.create_scene.argtypes = [ctypes.c_char_p] * 3
        self.lib.free_scene.argtypes = [ctypes.c_void_p]
        self.lib.free_scene.restype = None
        self.lib.query_scene.argtypes = [ctypes.c_void_p, np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
                                         ctypes.c_int] + [ctypes.c_double]*4 + [
                                             np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")]
        self.lib.query_scene.restype = None
        robot = ET.parse(SOURCE)
        paths = []
        for name in ("torso_link", "left_hand_palm_link", "right_hand_palm_link"):
            visual = robot.find(f".//link[@name='{name}']/visual")
            assert all(float(x)==0 for key in ("xyz", "rpy") for x in visual.find("origin").get(key).split())
            mesh = visual.find("geometry/mesh")
            assert all(float(x)==1 for x in mesh.get("scale", "1 1 1").split())
            paths.append(os.fsencode(SOURCE.parent/mesh.get("filename")))
        self.scene = self.lib.create_scene(*paths)
        if not self.scene:
            raise ValueError("Unable to load G1 torso/palm STL meshes")

    def __del__(self):
        if getattr(self, "scene", None):
            self.lib.free_scene(self.scene)

    def query(self, frames):
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        if frames.ndim != 2 or frames.shape[1] != 31:
            raise ValueError("Expected tray, torso and hand poses followed by ball center")
        output = np.empty((len(frames), 3), dtype=np.uint8)
        self.lib.query_scene(self.scene, frames, len(frames), *(s/2 for s in TRAY), self.radius, output)
        return output.astype(bool)


class HandContact:
    # Allow touching the surface. Only a mesh that reaches this interior box fails.
    tolerance = .001

    def __init__(self):
        robot = ET.parse(SOURCE).getroot()
        links = hand_links(robot)
        self.names = [link.get('name') for link in links]
        self.left = np.array([name.startswith('left_') for name in self.names])
        paths = []
        for link in links:
            visual, = link.findall('visual')
            mesh = visual.find('geometry/mesh')
            origin = visual.find('origin')
            assert all(float(v)==0 for key in ('xyz','rpy') for v in origin.get(key).split())
            assert all(float(v)==1 for v in mesh.get('scale','1 1 1').split())
            paths.append(os.fsencode(SOURCE.parent / mesh.get('filename')))
        self.lib = _library()
        self.lib.create_hands.restype = ctypes.c_void_p
        self.lib.create_hands.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int]
        self.lib.free_hands.argtypes = [ctypes.c_void_p]
        self.lib.free_hands.restype = None
        self.lib.query_hands.restype = None
        self.lib.query_hands.argtypes = [ctypes.c_void_p,np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS'),
                                         ctypes.c_int]+[ctypes.c_double]*4+[np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')]
        self.scene = self.lib.create_hands((ctypes.c_char_p*len(paths))(*paths),len(paths))
        if not self.scene:
            raise ValueError('Unable to load wrist, palm or finger mesh')

    def __del__(self):
        if getattr(self,'scene',None):
            self.lib.free_hands(self.scene)

    def query(self, frames, radius, tolerance=None):
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        if frames.ndim != 2 or frames.shape[1] != 10+7*len(self.names):
            raise ValueError('Expected tray and hand link poses followed by ball center')
        margin = self.tolerance if tolerance is None else tolerance
        if not 0 <= margin < min(TRAY)/2:
            raise ValueError('Invalid tray penetration tolerance')
        hits = np.empty((len(frames),len(self.names),2),dtype=np.uint8)
        self.lib.query_hands(self.scene,frames,len(frames),*(v/2-margin for v in TRAY),radius,hits)
        return hits.astype(bool)
