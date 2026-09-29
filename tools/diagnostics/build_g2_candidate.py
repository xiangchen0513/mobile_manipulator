"""Diagnostic-only official xArm6/G2 generation and import. Never writes assets/.

ROS environment: /usr/bin/python3 ... --generate
Isaac environment: python ... --import-usd
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

MOBILE_MANIPULATOR_ROOT = next(p for p in Path(__file__).resolve().parents
                             if (p/'mobile_manipulator/project_paths.py').is_file())
OUT = MOBILE_MANIPULATOR_ROOT/'generated/beta3b/g2_candidate'
OFFICIAL = Path.home()/'isaac/reference/xarm_ros2/xarm_description'
FORMAL = MOBILE_MANIPULATOR_ROOT/'assets/mobile_manipulator_v02_collisionfix.usd'

def write(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str)+'\n')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def generate():
    import xml.etree.ElementTree as ET
    import xacro
    import xacro.substitution_args as subs
    original = subs._eval_find
    subs._eval_find = lambda pkg: str(OFFICIAL) if pkg == 'xarm_description' else original(pkg)
    wrapper = OUT/'official_candidate_wrapper.xacro'
    wrapper.write_text('''<robot xmlns:xacro="http://ros.org/wiki/xacro" name="official_g2_candidate">
  <xacro:arg name="gripper_version" default="G2"/>
  <xacro:include filename="$(find xarm_description)/urdf/xarm_device_macro.xacro"/>
  <xacro:xarm_device prefix="xarm_" dof="6" robot_type="xarm"
    add_gripper="true" gripper_version="$(arg gripper_version)" mesh_suffix="stl"
    add_realsense_d435i="true" add_d435i_links="true"
    ros2_control_plugin="uf_robot_hardware/UFRobotFakeSystemHardware"
    load_gazebo_plugin="false"/>
</robot>\n''')
    variants = {}
    for version in ['G1','G2']:
        doc = xacro.process_file(str(wrapper), mappings={'gripper_version':version})
        root = ET.fromstring(doc.toxml())
        for mesh in root.findall('.//mesh'):
            uri = mesh.get('filename')
            if uri.startswith('package://xarm_description/'):
                path = OFFICIAL/uri.split('package://xarm_description/')[1]
                assert path.is_file(), path
                mesh.set('filename', str(path))
        target = OUT/('official_g2_candidate.urdf' if version=='G2' else 'official_g1_reference.urdf')
        ET.indent(root); ET.ElementTree(root).write(target, encoding='utf-8', xml_declaration=True)
        variants[version] = root
    names = ['xarm_xarm_gripper_base_link']+[f'xarm_{side}_{part}' for side in ['left','right'] for part in ['outer_knuckle','inner_knuckle','finger']]
    def inertial(root,n):
        i = root.find(f"link[@name='{n}']/inertial")
        return dict(mass=float(i.find('mass').get('value')),
                    origin={k:[float(v) for v in i.find('origin').get(k).split()] for k in ['xyz','rpy']},
                    inertia={k:float(v) for k,v in i.find('inertia').attrib.items()})
    rows = [dict(link=n,G1=inertial(variants['G1'],n),G2=inertial(variants['G2'],n)) for n in names]
    for row in rows: row['same']=row['G1']==row['G2']
    (OUT.parent/'inertial_comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
    write('generation_metadata.json',dict(source=str(OFFICIAL),wrapper=str(wrapper),
          args=dict(dof=6,robot_type='xarm',add_gripper=True,gripper_version='G2',mesh_suffix='stl',add_realsense_d435i=True),
          formal_source_modified=False,formal_usd_sha256=digest(FORMAL),
          expected_total_urdf_mass=sum(float(i.get('value')) for i in variants['G2'].findall('link/inertial/mass')),
          inertial_all_same=all(row['same'] for row in rows)))
    print('CANDIDATE_URDF_GENERATED', flush=True)

def import_usd():
    from isaacsim import SimulationApp
    app = SimulationApp({'headless':True,'multi_gpu':False})
    try:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('isaacsim.asset.importer.urdf')
        import omni.kit.commands
        from pxr import Usd, UsdGeom, UsdPhysics
        ok,cfg = omni.kit.commands.execute('URDFCreateImportConfig'); assert ok
        for key,value in dict(merge_fixed_joints=True,fix_base=False,self_collision=False,
                import_inertia_tensor=True,collision_from_visuals=False,replace_cylinders_with_capsules=False,
                distance_scale=1.,make_default_prim=True,create_physics_scene=False).items():
            getattr(cfg,'set_'+key)(value)
        path=OUT/'official_g2_candidate.usd'
        if path.exists():raise FileExistsError(f'Will not overwrite diagnostic asset: {path}')
        ok,result=omni.kit.commands.execute('URDFParseAndImportFile',
                 urdf_path=str(OUT/'official_g2_candidate.urdf'),import_config=cfg,dest_path=str(path))
        assert ok and path.is_file(),result
        st=Usd.Stage.Open(str(path));assert st and st.GetDefaultPrim()
        ps=list(Usd.PrimRange.Stage(st,Usd.TraverseInstanceProxies()))
        write('import_metadata.json',dict(result=str(result),output=str(path),usd_sha256=digest(path),
              import_settings='Same importer options as formal merge-fixed tool; no postprocess/tuning',
              masses=[dict(path=str(p.GetPath()),mass=UsdPhysics.MassAPI(p).GetMassAttr().Get()) for p in ps if p.HasAPI(UsdPhysics.RigidBodyAPI)],
              joints=[dict(path=str(p.GetPath()),schemas=p.GetAppliedSchemas(),attributes={a.GetName():a.Get() for a in p.GetAttributes()},relationships={r.GetName():r.GetTargets() for r in p.GetRelationships()}) for p in ps if p.IsA(UsdPhysics.Joint)],
              mesh_paths=[str(p.GetPath()) for p in ps if p.IsA(UsdGeom.Mesh)]))
        print('CANDIDATE_IMPORT_COMPLETE',flush=True)
    except BaseException:
        import traceback
        traceback.print_exc();raise
    finally:app.close(wait_for_replicator=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--generate',action='store_true');group.add_argument('--import-usd',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    before=digest(FORMAL)
    try:
        generate() if args.generate else import_usd()
    finally:
        assert digest(FORMAL)==before,'FORMAL ASSET CHANGED'
