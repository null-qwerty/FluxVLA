# Copyright 2026 Limx Dynamics
"""Wuji hand forward kinematics and per-finger IK retargeting.

EgoDex provides 25 hand joints per hand in an ARKit-style skeleton.  This
module turns those landmarks into the 20 finger joints of the HandsOn Wuji
hand (EgoDex -> HandsOn offline conversion) so both datasets share the same
52D EEF space:

    [R xyz(3), R rotvec(3), R_hand20, L xyz(3), L rotvec(3), L_hand20]

hand20 is finger-major in the same order as the HandsOn parquet files:

    thumb : cmc_flex, cmc_abd, mcp, ip
    index : mcp_flex, mcp_abd, pip, dip
    middle: mcp_flex, mcp_abd, pip, dip
    ring  : mcp_flex, mcp_abd, pip, dip
    pinky : mcp_flex, mcp_abd, pip, dip

Retargeting pipeline (per frame, per hand):

1. Canonical palm frame from the four MCP landmarks (index/middle/ring/little
   FingerKnuckle) plus the wrist (Hand) landmark: a similarity transform
   (scale + rotation + translation, Kabsch/Procrustes) maps the human five
   points onto the same five points of the robot (MCP cloud computed from the
   MJCF at q=0 plus the palm origin).  The four MCPs alone are almost
   collinear, which leaves the palm orientation about the knuckle row
   ill-conditioned (measured: ~40% of frames ended up with the abduction
   joints pinned at their limits); adding the wrist fixes that and halves the
   IK residual.  The rotation is the palm frame; the scale s is the
   robot/human hand size ratio (a 5-point Kabsch scale).
2. Per finger, the human (PIP, DIP, tip) offsets relative to that finger's
   Knuckle are scaled by s and rotated into the robot palm frame.  They are
   matched by a 4-DOF IK over the finger chain (MJCF joint ranges), so the
   robot fingertip follows the human fingertip.  The thumb uses exactly the
   same construction: the human ThumbKnuckle (CMC) is the chain anchor, Wuji
   joint1/joint2 are the CMC, joint3 the MCP and joint4 the IP.
3. The distal phalanx length is not the MJCF one but s times the human distal
   length (|tip - intermediate tip|), so a human hand that is relatively
   short- or long-fingered is not penalised by the robot geometry.

FK follows the MJCF exactly, including the root joint of every finger chain
(the *_link1 body carries joint1 - omitting it introduces a ~2cm bias).
Body pos/quat are parent-relative and the joint rotates about the body-local
axis at the body origin.
"""
from __future__ import annotations
import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares

DEFAULT_XML_DIR = (
    '/mnt/data/cpfs/datasets/dexterous_hand/handson_eval/source/HandsOn/'
    'handson/handson/sim/envs/xmls')

FINGER_NAMES = ('thumb', 'index', 'middle', 'ring', 'little')
MJCF_FINGERS = ('finger1', 'finger2', 'finger3', 'finger4', 'finger5')

#: Human landmark names (ARKit skeleton in EgoDex) used per finger.  The first
#: entry of every finger is the chain anchor: the Knuckle (MCP for the four
#: fingers, CMC for the thumb); the remaining three are the IK targets.
HUMAN_LANDMARKS = {
    'thumb': ('ThumbKnuckle', 'ThumbIntermediateBase', 'ThumbIntermediateTip',
              'ThumbTip'),
    'index': ('IndexFingerKnuckle', 'IndexFingerIntermediateBase',
              'IndexFingerIntermediateTip', 'IndexFingerTip'),
    'middle': ('MiddleFingerKnuckle', 'MiddleFingerIntermediateBase',
               'MiddleFingerIntermediateTip', 'MiddleFingerTip'),
    'ring': ('RingFingerKnuckle', 'RingFingerIntermediateBase',
             'RingFingerIntermediateTip', 'RingFingerTip'),
    'little': ('LittleFingerKnuckle', 'LittleFingerIntermediateBase',
               'LittleFingerIntermediateTip', 'LittleFingerTip'),
}

#: The 25 EgoDex hand joints, in the order used by the landmark arrays.
HUMAN_JOINTS = (
    'Hand',
    'ThumbKnuckle',
    'ThumbIntermediateBase',
    'ThumbIntermediateTip',
    'ThumbTip',
    'IndexFingerMetacarpal',
    'IndexFingerKnuckle',
    'IndexFingerIntermediateBase',
    'IndexFingerIntermediateTip',
    'IndexFingerTip',
    'MiddleFingerMetacarpal',
    'MiddleFingerKnuckle',
    'MiddleFingerIntermediateBase',
    'MiddleFingerIntermediateTip',
    'MiddleFingerTip',
    'RingFingerMetacarpal',
    'RingFingerKnuckle',
    'RingFingerIntermediateBase',
    'RingFingerIntermediateTip',
    'RingFingerTip',
    'LittleFingerMetacarpal',
    'LittleFingerKnuckle',
    'LittleFingerIntermediateBase',
    'LittleFingerIntermediateTip',
    'LittleFingerTip',
)

#: The 20 Wuji joints in the HandsOn schema order (finger-major).
JOINT_NAMES = tuple(
    '{}_{}'.format(finger, joint) for finger in FINGER_NAMES
    for joint in (('cmc_flex', 'cmc_abd', 'mcp',
                   'ip') if finger == 'thumb' else ('mcp_flex', 'mcp_abd',
                                                    'pip', 'dip')))


def quat_wxyz_to_mat(quat):
    """MuJoCo (w, x, y, z) quaternion -> rotation matrix."""
    q = np.asarray(quat, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle_mat(axis, angle):
    """Rotation matrix of angle radians about a unit axis."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [
            c + x * x * (1 - c), x * y * (1 - c) - z * s,
            x * z * (1 - c) + y * s
        ],
        [
            y * x * (1 - c) + z * s, c + y * y * (1 - c),
            y * z * (1 - c) - x * s
        ],
        [
            z * x * (1 - c) - y * s, z * y * (1 - c) + x * s,
            c + z * z * (1 - c)
        ],
    ])


def similarity_transform(source, target):
    """Scale + rotation + translation mapping source points onto target points.

    Solves min_{s,R,t} sum_i ||s R source_i + t - target_i||^2 (Kabsch with a
    scale factor).  Used to align the human MCP cloud with the robot MCP
    cloud; returns (s, R, mu_source, mu_target) so that
    target_est = s * R @ (point - mu_source) + mu_target.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mu_s = source.mean(axis=0)
    mu_t = target.mean(axis=0)
    centred_s = source - mu_s
    centred_t = target - mu_t
    u, singular, vt = np.linalg.svd(centred_s.T @ centred_t)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    if sign == 0:
        sign = 1.0
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    variance = float((centred_s**2).sum())
    if variance < 1e-18:
        scale = 1.0
    else:
        scale = float((singular * np.array([1.0, 1.0, sign])).sum() / variance)
    return scale, rotation, mu_s, mu_t


def _parse_vector(text, size):
    values = [float(value) for value in text.split()]
    if len(values) != size:
        raise ValueError('expected {} values, got {!r}'.format(size, text))
    return np.asarray(values, dtype=np.float64)


class FingerChain:
    """One finger chain of the MJCF: four parent-relative bodies + joints."""

    def __init__(self, name, bodies):
        self.name = name
        self.positions = np.stack([body['pos'] for body in bodies])
        self.rotations = [body['rotation'] for body in bodies]
        self.axes = np.stack([body['axis'] for body in bodies])
        self.lower = np.array([body['lower'] for body in bodies],
                              dtype=np.float64)
        self.upper = np.array([body['upper'] for body in bodies],
                              dtype=np.float64)
        tip_offsets = [
            body['tip'] for body in bodies if body['tip'] is not None
        ]
        if not tip_offsets:
            raise ValueError('{}: no *_tip_link geom found'.format(name))
        tip = np.asarray(tip_offsets[0], dtype=np.float64)
        self.tip_length = float(np.linalg.norm(tip))
        self.tip_offset = tip / max(self.tip_length, 1e-12)
        self.num_joints = len(bodies)

    def forward(self, angles, distal_length=None):
        """FK at angles (rad) in the palm frame.

        Returns (joint_positions, tip_position) where joint_positions holds
        the four body origins (MCP / PIP / DIP for a non-thumb finger) and
        tip_position is the fingertip.  distal_length overrides the MJCF
        distal phalanx length (the converter scales it from the human hand).
        """
        rotation = np.eye(3)
        translation = np.zeros(3)
        positions = []
        for index in range(self.num_joints):
            translation = translation + rotation @ self.positions[index]
            rotation = rotation @ self.rotations[index]
            positions.append(translation.copy())
            rotation = rotation @ axis_angle_mat(self.axes[index],
                                                 angles[index])
        if distal_length is None:
            distal_length = self.tip_length
        tip = positions[-1] + distal_length * (rotation @ self.tip_offset)
        return positions, tip


class WujiHandRetargeter:
    """Retarget ARKit-style hand landmarks onto the Wuji hand of one side.

    Args:
        side: right or left (selects the MJCF).
        xml_path: MJCF path; defaults to rokae_wuji1_<side>.xml from HandsOn.
        max_nfev: maximum IK function evaluations per finger and frame.
        xtol/ftol/gtol: least-squares tolerances.  The defaults are loose on
            purpose: the target residuals are ~5-10 mm, so a 1e-6 rad step is
            far below the noise while being ~2x cheaper than 1e-9 (validated
            on EgoDex: identical residual percentiles).
    """

    def __init__(self,
                 side,
                 xml_path=None,
                 max_nfev=40,
                 xtol=1e-6,
                 ftol=1e-6,
                 gtol=1e-6):
        if side not in ('right', 'left'):
            raise ValueError('side must be right/left, got {!r}'.format(side))
        self.side = side
        self.xml_path = xml_path or os.path.join(
            DEFAULT_XML_DIR, 'rokae_wuji1_{}.xml'.format(side))
        self.max_nfev = int(max_nfev)
        self.xtol = float(xtol)
        self.ftol = float(ftol)
        self.gtol = float(gtol)
        self.chains = self._parse(self.xml_path)
        zero = np.zeros(20)
        self._robot_mcps = self._mcps(zero)
        self.mcp_span = float(
            np.linalg.norm(self._robot_mcps[0] - self._robot_mcps[3]))
        # The similarity fit uses the palm origin as a fifth correspondence
        # point (human: Hand landmark, robot: palm_link origin).
        self._robot_reference = np.vstack([self._robot_mcps, np.zeros((1, 3))])

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _parse(xml_path):
        root = ET.parse(xml_path).getroot()
        palm = None
        for body in root.iter('body'):
            if body.attrib.get('name', '').endswith('palm_link'):
                palm = body
                break
        if palm is None:
            raise ValueError('{}: no *_palm_link body found'.format(xml_path))
        chains = {}
        for child in palm.findall('body'):
            name = child.attrib.get('name', '')
            parts = name.split('_')
            if len(parts) < 2 or parts[1] not in MJCF_FINGERS:
                continue
            stem = parts[1]
            bodies = []
            node = child
            while node is not None and node.tag == 'body':
                joint = node.find('joint')
                if joint is None:
                    break
                body_pos = _parse_vector(node.attrib.get('pos', '0 0 0'), 3)
                body_quat = _parse_vector(
                    node.attrib.get('quat', '1 0 0 0'), 4)
                joint_range = _parse_vector(joint.attrib['range'], 2)
                axis = _parse_vector(joint.attrib.get('axis', '0 0 1'), 3)
                axis = axis / max(np.linalg.norm(axis), 1e-12)
                tip = None
                for geom in node.findall('geom'):
                    if geom.attrib.get('mesh', '').endswith('_tip_link'):
                        tip = _parse_vector(geom.attrib.get('pos', '0 0 0'), 3)
                        break
                bodies.append({
                    'pos': body_pos,
                    'rotation': quat_wxyz_to_mat(body_quat),
                    'axis': axis,
                    'lower': float(joint_range[0]),
                    'upper': float(joint_range[1]),
                    'tip': tip,
                })
                next_bodies = node.findall('body')
                node = next_bodies[0] if next_bodies else None
            if len(bodies) != 4:
                raise ValueError('{}: {} has {} joints'.format(
                    xml_path, name, len(bodies)))
            chains[MJCF_FINGERS.index(stem)] = FingerChain(name, bodies)
        if len(chains) != 5:
            raise ValueError('{}: expected 5 finger chains, got {}'.format(
                xml_path, sorted(chains)))
        return [chains[index] for index in range(5)]

    def _mcps(self, joint_values):
        mcps = []
        for index in range(1, 5):
            angles = joint_values[4 * index:4 * (index + 1)]
            positions, _ = self.chains[index].forward(angles, 0.0)
            mcps.append(positions[0])
        return np.stack(mcps)

    # ------------------------------------------------------------------ API
    def retarget_frame(self, landmarks, previous=None):
        """Retarget one frame.

        Args:
            landmarks: (25, 4, 4) hand joint poses (positions are used)
                ordered like HUMAN_JOINTS.
            previous: optional (20,) joint angles of the previous frame
                (warm start).

        Returns:
            (angles, stats) with angles the (20,) robot joint angles clipped
            to the MJCF ranges and stats the (5, 3) IK residual per finger.
        """
        positions = self._positions(landmarks)
        source = np.vstack([self._human_mcps(positions), positions['Hand']])
        scale, rotation, _, _ = similarity_transform(source,
                                                     self._robot_reference)
        joint_values = np.zeros(20, dtype=np.float64)
        stats = np.zeros((5, 3), dtype=np.float64)
        for index, name in enumerate(FINGER_NAMES):
            landmark_names = HUMAN_LANDMARKS[name]
            anchor = positions[landmark_names[0]]
            offset = slice(4 * index, 4 * (index + 1))
            warm = (
                np.zeros(4) if previous is None else np.asarray(
                    previous, dtype=np.float64)[offset])
            target_vectors = [
                scale * (rotation @ (positions[target] - anchor))
                for target in landmark_names[1:]
            ]
            distal_length = scale * float(
                np.linalg.norm(positions[landmark_names[3]] -
                               positions[landmark_names[2]]))
            angles, residuals = self._solve(self.chains[index], target_vectors,
                                            distal_length, warm)
            joint_values[offset] = angles
            stats[index] = residuals
        return joint_values, stats

    def retarget_sequence(self, landmarks, initial=None):
        """Retarget a whole episode.

        Args:
            landmarks: (T, 25, 4, 4) hand landmarks of one hand.
            initial: optional (20,) warm start for the first frame.

        Returns:
            (angles, stats): angles (T, 20) and stats (T, 5, 3) with the IK
            residual (metres) of the PIP-like / DIP-like / tip target of every
            finger.
        """
        landmarks = np.asarray(landmarks, dtype=np.float64)
        if landmarks.ndim != 4 or landmarks.shape[1] != len(HUMAN_JOINTS):
            raise ValueError('landmarks must be (T, {}, 4, 4), got {}'.format(
                len(HUMAN_JOINTS), landmarks.shape))
        angles = np.zeros((len(landmarks), 20), dtype=np.float64)
        stats = np.zeros((len(landmarks), 5, 3), dtype=np.float64)
        previous = None if initial is None else np.asarray(initial, np.float64)
        for frame in range(len(landmarks)):
            previous, stats[frame] = self.retarget_frame(
                landmarks[frame], previous)
            angles[frame] = previous
        return angles, stats

    def joint_ranges(self):
        """(20, 2) lower/upper joint limits in schema order."""
        limits = np.stack([
            np.stack([chain.lower, chain.upper], axis=1)
            for chain in self.chains
        ],
                          axis=0)
        return limits.reshape(20, 2)

    # ------------------------------------------------------------- internals
    @staticmethod
    def _positions(landmarks):
        landmarks = np.asarray(landmarks, dtype=np.float64)
        if landmarks.shape == (len(HUMAN_JOINTS), 4, 4):
            return {
                name: landmarks[index, :3, 3]
                for index, name in enumerate(HUMAN_JOINTS)
            }
        if landmarks.shape == (len(HUMAN_JOINTS), 3, 4):
            return {
                name: landmarks[index, :3, 3]
                for index, name in enumerate(HUMAN_JOINTS)
            }
        raise ValueError('unsupported landmark shape {}'.format(
            landmarks.shape))

    @staticmethod
    def _human_mcps(positions):
        return np.stack(
            [positions[HUMAN_LANDMARKS[name][0]] for name in FINGER_NAMES[1:]])

    def _solve(self, chain, targets, distal_length, warm):
        lower = chain.lower
        upper = chain.upper
        start = np.clip(np.asarray(warm, dtype=np.float64), lower, upper)
        target_stack = np.concatenate(targets)

        def residual(angles):
            positions, tip = chain.forward(angles, distal_length)
            base = positions[0]
            achieved = np.concatenate(
                [positions[2] - base, positions[3] - base, tip - base])
            return achieved - target_stack

        solution = least_squares(
            residual,
            start,
            bounds=(lower, upper),
            method='trf',
            xtol=self.xtol,
            ftol=self.ftol,
            gtol=self.gtol,
            max_nfev=self.max_nfev)
        positions, tip = chain.forward(solution.x, distal_length)
        base = positions[0]
        achieved = np.stack(
            [positions[2] - base, positions[3] - base, tip - base])
        residuals = np.linalg.norm(achieved - np.stack(targets), axis=1)
        return solution.x, residuals


def hand_joint_vector(angles_by_finger):
    """Stack per-finger (4,) angles into the 20D schema order."""
    return np.concatenate([angles_by_finger[name] for name in FINGER_NAMES])


def retarget_episode(side,
                     landmarks,
                     xml_path=None,
                     max_nfev=60,
                     initial=None):
    """Convenience wrapper: one hand, one episode -> (angles, stats)."""
    retargeter = WujiHandRetargeter(side, xml_path=xml_path, max_nfev=max_nfev)
    return retargeter.retarget_sequence(landmarks, initial=initial)
