import json

import mink
import mujoco as mj
import numpy as np
from rich import print
from scipy.spatial.transform import Rotation as R

from .fixed_base_targets import FixedBaseTargets
from .params import IK_CONFIG_DICT, ROBOT_XML_DICT


class FrameIK:
    def __init__(self, configuration, limits, damping, solver="mju_QP"):
        self.configuration = configuration
        self.limits = limits
        self.damping = damping
        self.solver = solver
        if solver == "mju_QP":
            n = configuration.model.nv
            dt = configuration.model.opt.timestep
            rows = 0
            for limit in limits:
                bounds = limit.compute_qp_inequalities(configuration, dt)
                if bounds.h is not None:
                    rows += bounds.h.size
            constraints = n + rows
            self.delta = np.empty(n)
            self.active = np.zeros(constraints, dtype=np.intc)
            self.work = np.empty(n * n + constraints * (n + constraints + 13))

    def solve(self, tasks, iterations):
        configuration = self.configuration
        dt = configuration.model.opt.timestep
        if iterations > 1:
            error = np.linalg.norm(
                np.concatenate([task.compute_error(configuration) for task in tasks])
            )
        for step in range(iterations):
            if self.solver == "mju_QP":
                configuration.check_limits(safety_break=False)
                problem = mink.build_ik(
                    configuration, tasks, dt, self.damping, limits=self.limits
                )
                status = mj.mju_QP(
                    self.delta,
                    None,
                    self.active,
                    self.work,
                    problem.P,
                    problem.q,
                    None,
                    None,
                    problem.G,
                    None,
                    problem.h,
                    None,
                    None,
                )
                if status < 0:
                    self.active.fill(0)
                    raise mink.NoSolutionFound(f"mju_QP ({status})")
                self.delta /= dt
                velocity = self.delta
            else:
                velocity = mink.solve_ik(
                    configuration,
                    tasks,
                    dt,
                    self.solver,
                    self.damping,
                    limits=self.limits,
                )
            configuration.integrate_inplace(velocity, dt)
            if step + 1 < iterations:
                next_error = np.linalg.norm(
                    np.concatenate(
                        [task.compute_error(configuration) for task in tasks]
                    )
                )
                if error - next_error <= 0.001:
                    break
                error = next_error


class GeneralMotionRetargeting:
    """General Motion Retargeting (GMR)."""

    def __init__(
        self,
        src_human: str,
        tgt_robot: str,
        actual_human_height: float = None,
        solver: str = "mju_QP",
        damping: float = 5e-1,
        verbose: bool = True,
        use_velocity_limit: bool = False,
    ) -> None:
        self.xml_file = str(ROBOT_XML_DICT[tgt_robot])
        if verbose:
            print("Use robot model: ", self.xml_file)
        self.model = mj.MjModel.from_xml_path(self.xml_file)

        self.robot_dof_names = {}
        for i in range(self.model.nv):
            dof_name = mj.mj_id2name(
                self.model, mj.mjtObj.mjOBJ_JOINT, self.model.dof_jntid[i]
            )
            self.robot_dof_names[dof_name] = i

        if verbose:
            print("[GMR] Robot Degrees of Freedom (DoF) names and their order:")
            for dof_name, i in self.robot_dof_names.items():
                print(f"DoF {i}: {dof_name}")

        self.robot_body_names = {}
        for i in range(self.model.nbody):
            body_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, i)
            self.robot_body_names[body_name] = i

        if verbose:
            print("[GMR] Robot Body names and their IDs:")
            for body_name, i in self.robot_body_names.items():
                print(f"Body ID {i}: {body_name}")

        self.robot_motor_names = {}
        for i in range(self.model.nu):
            motor_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_ACTUATOR, i)
            self.robot_motor_names[motor_name] = i

        if verbose:
            print("[GMR] Robot Motor (Actuator) names and their IDs:")
            for motor_name, i in self.robot_motor_names.items():
                print(f"Motor ID {i}: {motor_name}")

        with open(IK_CONFIG_DICT[src_human][tgt_robot]) as f:
            ik_config = json.load(f)
        if verbose:
            print("Use IK config: ", IK_CONFIG_DICT[src_human][tgt_robot])

        if actual_human_height is not None:
            ratio = actual_human_height / ik_config["human_height_assumption"]
        else:
            ratio = 1.0

        for key in ik_config["human_scale_table"].keys():
            ik_config["human_scale_table"][key] = (
                ik_config["human_scale_table"][key] * ratio
            )

        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]
        self.human_root_name = ik_config["human_root_name"]
        self.robot_root_name = ik_config["robot_root_name"]
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.human_scale_table = ik_config["human_scale_table"]
        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])

        src_frame_rot = ik_config.get("src_frame_rot")
        self.src_frame_rot = (
            R.from_quat(src_frame_rot, scalar_first=True)
            if src_frame_rot is not None
            else None
        )

        self.max_iter = 10

        self.solver = solver
        self.damping = damping

        self.human_body_to_task1 = {}
        self.human_body_to_task2 = {}
        self.pos_offsets1 = {}
        self.rot_offsets1 = {}
        self.pos_offsets2 = {}
        self.rot_offsets2 = {}

        self.task_errors1 = {}
        self.task_errors2 = {}

        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        if use_velocity_limit:
            VELOCITY_LIMITS = {k: 3 * np.pi for k in self.robot_motor_names.keys()}
            self.ik_limits.append(mink.VelocityLimit(self.model, VELOCITY_LIMITS))

        self.setup_retarget_configuration()

        self.ground_offset = 0.0

        self._robot_root_fixed = not (
            self.model.njnt > 0
            and int(self.model.jnt_type[0]) == int(mj.mjtJoint.mjJNT_FREE)
        )
        if self._robot_root_fixed:
            rid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, self.robot_root_name)
            self._robot_root_world_pos = self.configuration.data.xpos[rid].copy()
        else:
            self._robot_root_world_pos = None

        self._is_mobile_base = False
        self._base_qadrs = None
        self._wheel_qadrs = None
        self._wheel_info = None
        self._wheel_radius = None
        self._prev_base = None
        self._wheel_angles = None

        joint_id_by_name = {}
        for j in range(self.model.njnt):
            joint_id_by_name[mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, j)] = j

        if all(n in joint_id_by_name for n in ("base_x", "base_y", "base_yaw")):
            wheel_names = sorted(
                n
                for n in joint_id_by_name
                if n.startswith("wheel_") and n.endswith("_joint")
            )
            if len(wheel_names) == 4:
                self._is_mobile_base = True
                self._base_qadrs = np.array(
                    [
                        self.model.jnt_qposadr[joint_id_by_name[n]]
                        for n in ("base_x", "base_y", "base_yaw")
                    ],
                    dtype=int,
                )
                self._wheel_qadrs = np.array(
                    [self.model.jnt_qposadr[joint_id_by_name[n]] for n in wheel_names],
                    dtype=int,
                )
                wheel_body_map = {
                    "wheel_fl_joint": "wheel_fl",
                    "wheel_fr_joint": "wheel_fr",
                    "wheel_rl_joint": "wheel_rl",
                    "wheel_rr_joint": "wheel_rr",
                }
                s45 = np.pi / 4.0
                gamma_map = {
                    "wheel_fl_joint": s45,
                    "wheel_fr_joint": -s45,
                    "wheel_rl_joint": -s45,
                    "wheel_rr_joint": s45,
                }
                info = []
                for wn in wheel_names:
                    bid = mj.mj_name2id(
                        self.model, mj.mjtObj.mjOBJ_BODY, wheel_body_map[wn]
                    )
                    x = float(self.model.body_pos[bid][0])
                    y = float(self.model.body_pos[bid][1])
                    info.append((x, y, gamma_map[wn]))
                self._wheel_info = info
                wheel_bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "wheel_fl")
                for g in range(self.model.ngeom):
                    if self.model.geom_bodyid[g] == wheel_bid:
                        self._wheel_radius = float(self.model.geom_size[g][0])
                        break
                if self._wheel_radius is None:
                    self._wheel_radius = 0.0762
                bl_bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "base_link")
                if bl_bid >= 0:
                    _d = mj.MjData(self.model)
                    mj.mj_forward(self.model, _d)
                    self._base_link_z0 = float(_d.xpos[bl_bid][2])
                else:
                    self._base_link_z0 = (
                        float(self._robot_root_world_pos[2])
                        if self._robot_root_world_pos is not None
                        else 0.0
                    )
                self._mobile_first_hips = None
                self._mobile_base_target = np.zeros(3)
                if "chassis" in self.human_body_to_task1:
                    t = self.human_body_to_task1.pop("chassis")
                    if t in self.tasks1:
                        self.tasks1.remove(t)
                    self.task_errors1.pop(t, None)
                if verbose:
                    print(
                        f"[GMR] mobile base: r={self._wheel_radius:.4f} wheels={wheel_names} openloop=chassis<-Hips"
                    )

        if self._robot_root_fixed and not self._is_mobile_base:
            self._fixed_base_targets = FixedBaseTargets(
                self.human_root_name,
                self._robot_root_world_pos,
                self.configuration.data.xquat[rid],
                ik_config.get("fixed_base_heading_offset", 0.0),
                ik_config.get("fixed_base_mount_quat"),
            )

        if self._is_mobile_base or tgt_robot in (
            "taks_t1",
            "semi_taks_t1",
            "semi_taks_lv1",
            "semi_taks_lv1_chassis",
            "Semi_MetalBrew_LV1",
            "MetalBrew_LV1_Dual_Arm",
        ):
            damping_task = mink.DampingTask(
                self.model, cost=100.0 if self._is_mobile_base else 5.0
            )
            self.tasks1.append(damping_task)
            self.tasks2.append(damping_task)

    def setup_retarget_configuration(self):
        self.configuration = mink.Configuration(self.model)
        self.ik = FrameIK(self.configuration, self.ik_limits, self.damping, self.solver)

        self.tasks1 = []
        self.tasks2 = []

        for frame_name, entry in self.ik_match_table1.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry

            pos_offset = np.array(pos_offset) - self.ground
            rot_offset = R.from_quat(rot_offset, scalar_first=True)
            self.pos_offsets1.setdefault(body_name, pos_offset)
            self.rot_offsets1.setdefault(body_name, rot_offset)
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task1[body_name] = task
                self.pos_offsets1[body_name] = pos_offset
                self.rot_offsets1[body_name] = rot_offset
                self.tasks1.append(task)
                self.task_errors1[task] = []

        for frame_name, entry in self.ik_match_table2.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            pos_offset = np.array(pos_offset) - self.ground
            rot_offset = R.from_quat(rot_offset, scalar_first=True)
            self.pos_offsets2.setdefault(body_name, pos_offset)
            self.rot_offsets2.setdefault(body_name, rot_offset)
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task2[body_name] = task
                self.pos_offsets2[body_name] = pos_offset
                self.rot_offsets2[body_name] = rot_offset
                self.tasks2.append(task)
                self.task_errors2[task] = []

    def apply_src_frame_rot(self, human_data):
        if self.src_frame_rot is None:
            return human_data
        root_pos = np.asarray(human_data[self.human_root_name][0], dtype=np.float64)
        out = {}
        for name, (pos, quat) in human_data.items():
            new_pos = (
                self.src_frame_rot.apply(np.asarray(pos, dtype=np.float64) - root_pos)
                + root_pos
            )
            new_rot = self.src_frame_rot * R.from_quat(quat, scalar_first=True)
            out[name] = [new_pos, new_rot.as_quat(scalar_first=True)]
        return out

    def update_targets(self, human_data, offset_to_ground=False):
        human_data = self.to_numpy(human_data)
        human_data = self.apply_src_frame_rot(human_data)
        human_data = self.scale_human_data(
            human_data, self.human_root_name, self.human_scale_table
        )
        human_data = self.offset_human_data(
            human_data, self.pos_offsets1, self.rot_offsets1
        )
        human_data = self.apply_ground_offset(human_data)
        if offset_to_ground:
            human_data = self.offset_human_data_to_ground(human_data)
        if self._is_mobile_base:
            human_data = self.snap_human_root_z_only(human_data)
        elif self._robot_root_fixed:
            human_data = self._fixed_base_targets.apply(human_data)
        self.scaled_human_data = human_data

        if self.use_ik_match_table1:
            for body_name in self.human_body_to_task1.keys():
                task = self.human_body_to_task1[body_name]
                pos, rot = human_data[body_name]
                task.set_target(
                    mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos)
                )

        if self.use_ik_match_table2:
            for body_name in self.human_body_to_task2.keys():
                task = self.human_body_to_task2[body_name]
                pos, rot = human_data[body_name]
                task.set_target(
                    mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos)
                )

    def retarget(self, human_data, offset_to_ground=False):
        self.update_targets(human_data, offset_to_ground)
        if self._is_mobile_base:
            self._set_mobile_base_openloop()

        for enabled, tasks in (
            (self.use_ik_match_table1, self.tasks1),
            (self.use_ik_match_table2, self.tasks2),
        ):
            if enabled:
                self.ik.solve(tasks, self.max_iter + 1)

        qpos = self.configuration.data.qpos.copy()
        if self._is_mobile_base:
            qpos[self._base_qadrs] = self._mobile_base_target
            qpos = self._apply_wheel_kinematics(qpos)
        return qpos

    def _set_mobile_base_openloop(self):
        hips = self.scaled_human_data[self.human_root_name]
        xy = np.asarray(hips[0][:2], dtype=np.float64)
        q = hips[1]
        rot = R.from_quat([q[1], q[2], q[3], q[0]])
        yaw = float(rot.as_euler("zyx")[0])
        self._mobile_base_target = np.array([xy[0], xy[1], yaw], dtype=np.float64)
        self.configuration.data.qpos[self._base_qadrs] = self._mobile_base_target

    def _apply_wheel_kinematics(self, qpos):
        if not self._is_mobile_base:
            return qpos
        base = np.asarray(qpos[self._base_qadrs], dtype=np.float64).copy()
        if self._prev_base is None:
            self._prev_base = base
            self._wheel_angles = np.asarray(
                qpos[self._wheel_qadrs], dtype=np.float64
            ).copy()
            return qpos
        d = base - self._prev_base
        dx = float(d[0])
        dy = float(d[1])
        dyaw = float((d[2] + np.pi) % (2.0 * np.pi) - np.pi)
        r = self._wheel_radius
        dw = np.zeros(4, dtype=np.float64)
        for i, (xi, yi, gam) in enumerate(self._wheel_info):
            cot = np.cos(gam) / np.sin(gam)
            dw[i] = ((dx - dyaw * yi) - (dy + dyaw * xi) * cot) / r
        self._wheel_angles = self._wheel_angles + dw
        self._prev_base = base
        qpos = qpos.copy()
        qpos[self._wheel_qadrs] = self._wheel_angles
        return qpos

    def to_numpy(self, human_data):
        for body_name in human_data.keys():
            human_data[body_name] = [
                np.asarray(human_data[body_name][0]),
                np.asarray(human_data[body_name][1]),
            ]
        return human_data

    def scale_human_data(self, human_data, human_root_name, human_scale_table):
        human_data_local = {}
        root_pos, root_quat = human_data[human_root_name]

        scaled_root_pos = human_scale_table[human_root_name] * root_pos

        for body_name in human_data.keys():
            if body_name not in human_scale_table:
                continue
            if body_name == human_root_name:
                continue
            else:
                human_data_local[body_name] = (
                    human_data[body_name][0] - root_pos
                ) * human_scale_table[body_name]

        human_data_global = {human_root_name: (scaled_root_pos, root_quat)}
        for body_name in human_data_local.keys():
            human_data_global[body_name] = (
                human_data_local[body_name] + scaled_root_pos,
                human_data[body_name][1],
            )

        return human_data_global

    def offset_human_data(self, human_data, pos_offsets, rot_offsets):
        """the pos offsets are applied in the local frame"""
        offset_human_data = {}
        for body_name, (pos, quat) in human_data.items():
            updated_rot = R.from_quat(quat, scalar_first=True) * rot_offsets[body_name]
            offset_human_data[body_name] = [
                pos + updated_rot.apply(pos_offsets[body_name]),
                updated_rot.as_quat(scalar_first=True),
            ]

        return offset_human_data

    def offset_human_data_to_ground(self, human_data):
        """find the lowest point of the human data and offset the human data to the ground"""
        offset_human_data = {}
        ground_offset = 0.1
        lowest_pos = np.inf

        for body_name in human_data.keys():
            if "Foot" not in body_name and "foot" not in body_name:
                continue
            pos, quat = human_data[body_name]
            if pos[2] < lowest_pos:
                lowest_pos = pos[2]
                lowest_body_name = body_name
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            offset_human_data[body_name][0] = (
                pos - np.array([0, 0, lowest_pos]) + np.array([0, 0, ground_offset])
            )
        return offset_human_data

    def set_ground_offset(self, ground_offset):
        self.ground_offset = ground_offset

    def snap_human_root_z_only(self, human_data):
        human_root_pos = human_data[self.human_root_name][0]
        if self._mobile_first_hips is None:
            self._mobile_first_hips = np.asarray(
                human_root_pos[:2], dtype=np.float64
            ).copy()
        delta = np.zeros(3)
        delta[0] = -float(self._mobile_first_hips[0])
        delta[1] = -float(self._mobile_first_hips[1])
        delta[2] = float(self._base_link_z0) - float(human_root_pos[2])
        out = {}
        for name, (pos, quat) in human_data.items():
            out[name] = [pos + delta, quat]
        return out

    def apply_ground_offset(self, human_data):
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            human_data[body_name][0] = pos - np.array([0, 0, self.ground_offset])
        return human_data
