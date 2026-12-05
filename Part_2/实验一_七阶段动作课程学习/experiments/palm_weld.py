"""Create the right-palm fixed joint in the PhysX build bundled with Isaac Gym Preview 4."""
import ctypes as C
from pathlib import Path
import isaacgym

P,U=C.c_void_p,C.c_uint32
class Transform(C.Structure):
    _fields_=[('q',C.c_float*4),('p',C.c_float*3)]


def install(env, position, quaternion):
    plugin=Path(isaacgym.__file__).parent/'_bindings/linux-x86_64/libcarb.gym.plugin.so'
    lib=C.CDLL(str(plugin))
    def bind(name, result, *args):
        fn=getattr(lib,name);fn.restype=result;fn.argtypes=list(args)
        return fn
    physics=bind('PxGetPhysics',P)()
    def objects(owner,count_symbol,list_symbol):
        n=bind(count_symbol,U,P)(owner)
        objects=(P*n)()
        assert bind(list_symbol,U,P,C.POINTER(P),U,U)(owner,objects,n,0)==n
        return objects
    scenes=objects(physics,'_ZNK5physx9NpPhysics11getNbScenesEv','_ZNK5physx9NpPhysics9getScenesEPPNS_7PxSceneEjj')
    if len(scenes)!=1: raise RuntimeError('Expected one PhysX scene')
    arts=objects(scenes[0],'_ZNK5physx7NpScene18getNbArticulationsEv','_ZNK5physx7NpScene16getArticulationsEPPNS_31PxArticulationReducedCoordinateEjj')
    if len(arts)!=env.num_envs:raise RuntimeError(f'Expected {env.num_envs} G1 articulations, got {len(arts)}')
    name=bind('_ZNK5physx15NpActorTemplateINS_18PxArticulationLinkEE7getNameEv',C.c_char_p,P)
    create=bind('_ZN5physx18PxFixedJointCreateERNS_9PxPhysicsEPNS_12PxRigidActorERKNS_11PxTransformES3_S6_',P,P,P,C.POINTER(Transform),P,C.POINTER(Transform))
    # Pose of the palm origin in the tray frame. The new constraint is internal
    # to each individual G1. Neither of its bodies is anchored to the world.
    right=Transform((0,0,0,1),(.0415,-.003,0));tray=Transform(tuple(quaternion),tuple(position))
    joints=[]
    for art in arts:
        links=objects(art,'_ZNK5physx31NpArticulationReducedCoordinate10getNbLinksEv','_ZNK5physx31NpArticulationReducedCoordinate8getLinksEPPNS_18PxArticulationLinkEjj')
        named={name(ptr):ptr for ptr in links}
        if not {b'right_hand_palm_link',b'right_wrist_yaw_link',b'carrying_tray'} <= named.keys():
            raise RuntimeError(f'Unexpected PhysX link names: {list(named)[:65]}')
        joint=create(physics,named[b'right_wrist_yaw_link'],C.byref(right),named[b'carrying_tray'],C.byref(tray))
        if not joint:raise RuntimeError('PhysX failed to create the bimanual closure')
        joints.append(joint)
    print('PhysX right-palm fixed joints:',len(joints),flush=True)
    return joints
