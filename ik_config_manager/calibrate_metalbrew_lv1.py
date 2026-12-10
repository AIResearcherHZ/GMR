"""Transfer source-skeleton frame calibration through the actual target neutral FK."""
import json
from pathlib import Path

import mujoco
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'general_motion_retargeting' / 'ik_configs'


def neutral(name):
    model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets' / name / f'{name}.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return data


def generate(name, source):
    data = neutral(name)
    reference = neutral('Semi_Taks_LV1')
    config = json.loads((CONFIG / f'{source}_to_semi_taks_lv1.json').read_text())
    dual = name == 'MetalBrew_LV1_Dual_Arm'
    mount = Rotation.from_quat([0, 1, 0, 0], scalar_first=True) if dual else Rotation.identity()
    if dual:
        config['fixed_base_mount_quat'] = mount.as_quat(scalar_first=True).tolist()
    for table in ('ik_match_table1', 'ik_match_table2'):
        calibrated = {}
        for old, entry in config[table].items():
            if dual and old.startswith(('waist_', 'head_')):
                continue
            target = {'waist_roll_link': 'waist_pitch_link', 'head_yaw_link': 'head_pitch_link'}.get(old, old)
            if old != 'base_link':
                old_frame = Rotation.from_matrix(reference.body(old).xmat.reshape(3, 3))
                new_frame = Rotation.from_matrix(data.body(target).xmat.reshape(3, 3))
                correction = old_frame.inv() * mount.inv() * new_frame
                offset = Rotation.from_quat(entry[4], scalar_first=True) * correction
                entry[4] = offset.as_quat(scalar_first=True).tolist()
                # These skeleton calibrations constrain orientation, not limb length.
                assert entry[1] == 0
                entry[3] = [0, 0, 0]
            calibrated[target] = entry
        config[table] = calibrated
    used = {entry[0] for entry in config['ik_match_table1'].values()}
    config['human_scale_table'] = {k: v for k, v in config['human_scale_table'].items() if k in used}
    (CONFIG / f'{source}_to_{name}.json').write_text(json.dumps(config, indent=2) + '\n')


if __name__ == '__main__':
    for target in ('Semi_MetalBrew_LV1', 'MetalBrew_LV1_Dual_Arm'):
        for skeleton in ('smplx', 'bvh_lafan1', 'bvh_mixamo'):
            generate(target, skeleton)
