import time
import mujoco
import mujoco.viewer
from threading import Thread
import threading

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py_bridge import UnitreeSdk2Bridge, ElasticBand

import config


locker = threading.Lock()

mj_model = mujoco.MjModel.from_xml_path(config.ROBOT_SCENE)
mj_data = mujoco.MjData(mj_model)

# ---- Contact-solver friction-constraint calibration (sim2sim foot-slip fix) ----
# MuJoCo's raw default is a PYRAMIDAL friction cone with impratio=1.0 (the ratio of
# frictional-to-normal constraint impedance). At impratio=1 the tangential (friction)
# constraint is as "soft" as the normal one, so a heavy standing robot's planted foot
# CREEPS continuously under sub-muN shear instead of statically sticking (IsaacLab/PhysX
# and the real robot both enforce a rigid Coulomb static hold, so they stay planted even
# at friction 0.3 while raw-default MuJoCo slides at 0.8).
#
# Calibrated default: ELLIPTIC cone + impratio=30. Elliptic is the true round Coulomb
# cone (matches PhysX/real); impratio only works cleanly with elliptic (high impratio
# with pyramidal is diluted because the pyramid mixes the normal + frictional
# dimensions). impratio=30 is the lowest value that fully eliminates foot creep at every
# commanded height with no solver jitter. This makes the sim contact faithful to
# training and the real robot — do not remove if you care about heavy-interaction tests.
mj_model.opt.impratio = 30.0
mj_model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

if config.ENABLE_ELASTIC_BAND:
    elastic_band = ElasticBand()
    if config.ROBOT == "h1" or config.ROBOT == "g1":
        band_attached_link = mj_model.body("torso_link").id
    else:
        band_attached_link = mj_model.body("base_link").id
    viewer = mujoco.viewer.launch_passive(
        mj_model, mj_data, key_callback=elastic_band.MujuocoKeyCallback
    )
else:
    viewer = mujoco.viewer.launch_passive(mj_model, mj_data)

mj_model.opt.timestep = config.SIMULATE_DT
num_motor_ = mj_model.nu
dim_motor_sensor_ = 3 * num_motor_

time.sleep(0.2)


def SimulationThread():
    global mj_data, mj_model

    ChannelFactoryInitialize(config.DOMAIN_ID, config.INTERFACE)
    unitree = UnitreeSdk2Bridge(mj_model, mj_data)

    if config.USE_JOYSTICK:
        unitree.SetupJoystick(device_id=0, js_type=config.JOYSTICK_TYPE)
    if config.PRINT_SCENE_INFORMATION:
        unitree.PrintSceneInformation()

    while viewer.is_running():
        step_start = time.perf_counter()

        locker.acquire()

        if config.ENABLE_ELASTIC_BAND:
            if elastic_band.enable:
                mj_data.xfrc_applied[band_attached_link, :3] = elastic_band.Advance(
                    mj_data.qpos[:3], mj_data.qvel[:3]
                )
        mujoco.mj_step(mj_model, mj_data)

        locker.release()

        time_until_next_step = mj_model.opt.timestep - (
            time.perf_counter() - step_start
        )
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)


def PhysicsViewerThread():
    while viewer.is_running():
        locker.acquire()
        viewer.sync()
        locker.release()
        time.sleep(config.VIEWER_DT)


if __name__ == "__main__":
    viewer_thread = Thread(target=PhysicsViewerThread)
    sim_thread = Thread(target=SimulationThread)

    viewer_thread.start()
    sim_thread.start()
