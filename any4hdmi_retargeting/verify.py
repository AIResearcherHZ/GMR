"""Audit source coverage, timing, FK model identity, DOF order and limits."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np


def check(robot, source, output):
    xml = Path(__file__).resolve().parents[1] / 'assets' / robot / f'{robot}.xml'
    model = mujoco.MjModel.from_xml_path(str(xml))
    digest = hashlib.sha256(xml.read_bytes()).hexdigest()
    names = [model.joint(i).name for i in range(model.njnt)]
    expected = {}
    for manifest in sorted(source.rglob('manifest.json')):
        config = json.loads(manifest.read_text())
        folder = manifest.parent / config['motions_subdir']
        paths = list(folder.rglob('*.npz'))
        if len(paths) != config['num_motions']:
            raise ValueError(f'Source count mismatch: {manifest}')
        for path in paths:
            key = manifest.parent.relative_to(source) / path.relative_to(folder)
            expected[key] = (path, 1 / config['timestep'])
    oak = source / 'oakink2'
    if oak.is_dir():
        config = json.loads((oak / 'dataset.json').read_text())
        paths = list((oak / 'motions').glob('*/robot.npz'))
        if len(paths) != config['segments']:
            raise ValueError(f'Source segment count mismatch: {oak}')
        for path in paths:
            expected[Path('oakink2') / path.relative_to(oak / 'motions')] = (path, config['fps'])
    root = output / robot
    actual = {f.relative_to(root) for f in root.rglob('*.npz')}
    if not expected or actual != expected.keys():
        raise ValueError(f'{robot}: missing={len(expected.keys()-actual)} unexpected={len(actual-expected.keys())}')
    frames = Counter()
    for key, (source_path, fps) in expected.items():
        with np.load(source_path, allow_pickle=False) as src, np.load(root / key, allow_pickle=False) as out:
            q = out['qpos']
            if (q.shape != (len(src['qpos']), model.nq) or not len(q)
                    or not np.isfinite(q).all() or out['fps'].item() != fps
                    or out['model_sha256'].item() != digest or out['joint_names'].tolist() != names
                    or np.any(q < model.jnt_range[:, 0] - 1e-5) or np.any(q > model.jnt_range[:, 1] + 1e-5)):
                raise ValueError(f'Invalid motion: {root / key}')
            frames[key.parts[0]] += len(q)
    print(f'{robot}: {len(frames)} groups, {len(expected)} motions, {sum(frames.values())} frames, sha256={digest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('robot', choices=('MetalBrew_LV1_Dual_Arm', 'Semi_MetalBrew_LV1'))
    parser.add_argument('--source', type=Path, default=Path.home() / 'Desktop/any4hdmi/G1')
    parser.add_argument('--output', type=Path, default=Path.home() / 'Desktop/any4hdmi/GMR')
    args = parser.parse_args()
    check(args.robot, args.source, args.output)
