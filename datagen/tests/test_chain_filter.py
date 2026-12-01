"""Properties of the chain filter (lac_datagen.chain_filter).

Run with ``python -m pytest datagen/tests`` or ``python datagen/tests/test_chain_filter.py``.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from lac_robots import ROBOT_NAMES

from lac_datagen.chain_filter import chain_rotation, chain_rotations
from lac_datagen.ik import torque_external_at_com_world
from lac_datagen.robot_model import RobotModel

Z3 = np.zeros(3)


class Setup:
    """A robot in a standing pose with bent arms (well-conditioned hand Jacobians)."""

    def __init__(self, robot_name: str):
        self.robot = RobotModel(robot_name)
        r = self.robot
        model = r.model
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.jacp = np.zeros((3, int(model.nv)))
        self.jacr = np.zeros((3, int(model.nv)))
        q = np.array(model.qpos0, dtype=np.float64).copy()
        q[:3] = [0.0, 0.0, 0.78]
        q[3:7] = [1.0, 0.0, 0.0, 0.0]
        bent = {
            "left_shoulder_pitch_joint": 0.35, "left_shoulder_roll_joint": 0.20, "left_elbow_joint": -0.90,
            "right_shoulder_pitch_joint": 0.35, "right_shoulder_roll_joint": -0.20, "right_elbow_joint": -0.90,
        }
        for name, val in bent.items():
            q[int(model.jnt_qposadr[int(model.joint(name).id)])] = val
        self.qpos = q
        lh, rh = r.hand_slots
        self.l_hand = r.force_point_body_ids[lh]
        self.r_hand = r.force_point_body_ids[rh]
        self.l_com = r.com_locals[lh]
        self.r_com = r.com_locals[rh]
        self.p0 = self.l_com + np.array([0.03, 0.01, 0.0])
        elbow = r.force_point_names.index("l_elbow")
        self.elbow = r.force_point_body_ids[elbow]
        self.e_com = r.com_locals[elbow]

    def one(self, p_app, F, c=None, q_eval=None):
        r = self.robot
        return chain_rotation(
            self.model, self.scratch, self.l_hand, np.asarray(p_app, float), np.asarray(F, float), self.qpos,
            r.chain_dof_idx, r.chain_qpos_idx, r.chain_kq_inv, self.jacp, qpos_eval=q_eval,
            c_world=None if c is None else np.asarray(c, float), jacr_buf=self.jacr,
        )

    def many(self, contacts, q_eval=None):
        r = self.robot
        return chain_rotations(
            self.model, self.scratch, contacts, self.qpos,
            r.chain_dof_idx, r.chain_qpos_idx, r.chain_kq_inv, self.jacp, qpos_eval=q_eval, jacr_buf=self.jacr,
        )

    def link_quat(self, body_id, qpos=None):
        self.scratch.qpos[:] = self.qpos if qpos is None else qpos
        mujoco.mj_kinematics(self.model, self.scratch)
        return self.scratch.xquat[body_id].copy()

    def world_to_link(self, vec_world, body_id, qpos=None):
        q = self.link_quat(body_id, qpos)
        out = np.zeros(3)
        mujoco.mju_rotVecQuat(out, np.asarray(vec_world, float), np.array([q[0], -q[1], -q[2], -q[3]]))
        return out

    def yielded_qpos(self, F):
        """Configuration after one passive yield under ``F`` at the left hand."""
        r = self.robot
        self.scratch.qpos[:] = self.qpos
        mujoco.mj_kinematics(self.model, self.scratch)
        mujoco.mj_comPos(self.model, self.scratch)
        p_w = np.zeros(3)
        mujoco.mju_rotVecQuat(p_w, self.p0.astype(np.float64), self.scratch.xquat[self.l_hand].copy())
        p_w += self.scratch.xpos[self.l_hand]
        mujoco.mj_jac(self.model, self.scratch, self.jacp, None, p_w, self.l_hand)
        q = self.qpos.copy()
        q[r.chain_qpos_idx] += r.chain_kq_inv * (self.jacp[:, r.chain_dof_idx].T @ F)
        return q


@pytest.fixture(scope="module", params=ROBOT_NAMES)
def s(request):
    return Setup(request.param)


F_DOWN = np.array([0.0, 0.0, -20.0])
F_FORWARD = np.array([20.0, 0.0, 0.0])


def test_same_line_of_action(s):
    """Moving the application point along the line of the force does not change the rotation."""
    shift = s.world_to_link(0.07 * F_DOWN / np.linalg.norm(F_DOWN), s.l_hand)
    assert np.linalg.norm(s.one(s.p0, F_DOWN) - s.one(s.p0 + shift, F_DOWN)) < 1e-6


def test_linear_in_small_force(s):
    small = np.array([0.0, 0.0, -0.5])
    a, b = s.one(s.p0, small), s.one(s.p0, 3.0 * small)
    assert np.linalg.norm(b - 3.0 * a) / np.linalg.norm(3.0 * a) < 1e-2


def test_same_sign_on_both_sides_of_the_com(s):
    """The arm yields the same way wherever on the hand the force acts; the moment about the
    CoM, in contrast, changes sign across the CoM."""
    off = np.array([0.05, 0.0, 0.0])
    near, far = s.l_com - off, s.l_com + off
    assert np.dot(s.one(near, F_DOWN), s.one(far, F_DOWN)) > 0.0
    q = s.link_quat(s.l_hand)
    assert np.dot(
        torque_external_at_com_world(q, near, s.l_com, F_DOWN),
        torque_external_at_com_world(q, far, s.l_com, F_DOWN),
    ) < 0.0


def test_zero_force_contact_changes_nothing(s):
    solo = s.many([(s.l_hand, s.p0, F_FORWARD)])
    pair = s.many([(s.l_hand, s.p0, F_FORWARD), (s.r_hand, s.r_com, Z3)])
    assert np.array_equal(solo[0], pair[0])


def test_additive_for_small_forces(s):
    c1 = (s.l_hand, s.p0, np.array([0.0, 0.0, -0.5]))
    c2 = (s.r_hand, s.r_com, np.array([0.0, -0.5, 0.0]))
    alone1 = s.many([c1, (s.r_hand, s.r_com, Z3)])
    alone2 = s.many([(s.l_hand, s.p0, Z3), c2])
    both = s.many([c1, c2])
    assert np.linalg.norm(both - (alone1 + alone2)) / np.linalg.norm(both) < 1e-2


def test_arms_couple_through_the_waist(s):
    """A force on the left hand rotates the right hand only through the waist joints."""
    d = s.many([(s.l_hand, s.p0, F_FORWARD), (s.r_hand, s.r_com, Z3)])[1]
    assert np.linalg.norm(d) > 1e-6
    if len(s.robot.spec.waist_joint_names) == 1:
        # A single waist joint (yaw): the rotation is about the vertical axis.
        assert abs(d[2]) / np.linalg.norm(d) > 0.999


def test_elbow_force_rotates_the_hand(s):
    d = s.many([(s.elbow, s.e_com, F_DOWN), (s.l_hand, s.p0, Z3)])[1]
    assert np.linalg.norm(d) > 1e-4


def test_explicit_eval_configuration_equals_default(s):
    assert np.array_equal(s.one(s.p0, F_DOWN), s.one(s.p0, F_DOWN, q_eval=s.qpos.copy()))
    contacts = [(s.l_hand, s.p0, F_FORWARD), (s.r_hand, s.r_com, Z3)]
    assert np.array_equal(s.many(contacts), s.many(contacts, q_eval=s.qpos.copy()))


def test_load_evaluated_at_a_yielded_configuration(s):
    q_y = s.yielded_qpos(F_DOWN)
    at_ref, at_yield = s.one(s.p0, F_DOWN), s.one(s.p0, F_DOWN, q_eval=q_y)
    assert np.dot(at_ref, at_yield) > 0.0
    assert 0.3 < np.linalg.norm(at_yield) / np.linalg.norm(at_ref) < 3.0
    a = s.one(s.p0, np.array([0.0, 0.0, -0.5]), q_eval=q_y)
    b = s.one(s.p0, np.array([0.0, 0.0, -1.5]), q_eval=q_y)
    assert np.linalg.norm(b - 3.0 * a) / np.linalg.norm(3.0 * a) < 1e-2
    # line of action, expressed in the link frame at the configuration where the load acts
    shift = s.world_to_link(0.07 * F_DOWN / np.linalg.norm(F_DOWN), s.l_hand, q_y)
    assert np.linalg.norm(at_yield - s.one(s.p0 + shift, F_DOWN, q_eval=q_y)) < 1e-6


def test_couple_rotates_with_the_couple(s):
    """The rotational compliance J_r K^-1 J_r^T is positive semi-definite."""
    for axis in np.eye(3):
        d1, d2 = s.one(s.p0, Z3, c=1.0 * axis), s.one(s.p0, Z3, c=2.0 * axis)
        assert np.dot(d1, axis) > 0.0
        assert np.linalg.norm(d2) > np.linalg.norm(d1)


def test_couples_are_additive_when_small(s):
    ca, cb = np.array([0.1, 0.0, 0.0]), np.array([0.0, 0.075, -0.05])
    both = s.one(s.p0, Z3, c=ca + cb)
    assert np.linalg.norm(both - (s.one(s.p0, Z3, c=ca) + s.one(s.p0, Z3, c=cb))) / np.linalg.norm(both) < 1e-2


def test_zero_couple_equals_no_couple(s):
    assert np.array_equal(s.one(s.p0, F_DOWN), s.one(s.p0, F_DOWN, c=Z3))
    three = s.many([(s.l_hand, s.p0, F_FORWARD), (s.r_hand, s.r_com, Z3)])
    four = s.many([(s.l_hand, s.p0, F_FORWARD, Z3), (s.r_hand, s.r_com, Z3, Z3)])
    assert np.array_equal(three, four)


def test_couple_at_a_yielded_configuration(s):
    q_y = s.yielded_qpos(F_DOWN)
    c = np.array([0.0, 0.0, 1.5])
    assert np.array_equal(s.one(s.p0, Z3, c=c), s.one(s.p0, Z3, c=c, q_eval=s.qpos.copy()))
    assert np.dot(s.one(s.p0, Z3, c=c), s.one(s.p0, Z3, c=c, q_eval=q_y)) > 0.0
    a = s.one(s.p0, Z3, c=np.array([0.0, 0.0, 0.1]), q_eval=q_y)
    b = s.one(s.p0, Z3, c=np.array([0.0, 0.0, 0.3]), q_eval=q_y)
    assert np.linalg.norm(b - 3.0 * a) / np.linalg.norm(3.0 * a) < 1e-2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
