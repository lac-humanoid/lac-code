# Isaac Lab patch

`isaaclab_v2.3.0_contact_sensor.patch` applies to Isaac Lab **v2.3.0** (commit `3c6e67bb5c`):

```bash
cd /path/to/IsaacLab        # at tag v2.3.0
git apply /path/to/lac-code/training/isaaclab_patches/isaaclab_v2.3.0_contact_sensor.patch
```

It changes two files. The released policy was trained with both changes in place.

| File | Change | Effect |
|---|---|---|
| `source/isaaclab/isaaclab/sim/utils.py` | `schemas.activate_contact_sensors(prim_paths[0], cfg.activate_contact_sensors)` becomes `schemas.activate_contact_sensors(prim_paths[0])` | In v2.3.0 the boolean flag `activate_contact_sensors` is passed on as the contact-report *threshold*, i.e. as 1.0 N, so PhysX does not report contact forces below 1 N. With the fix the threshold is 0 and all contacts reach the contact sensor. This changes the contact data that the feet rewards and the air-time bookkeeping of the contact sensor see. The same fix is in the main branch of Isaac Lab (pull request #3498) but not in v2.3.0. |
| `source/isaaclab/isaaclab/sensors/contact_sensor/contact_sensor.py` | default `abs_tol` of `compute_first_contact` / `compute_first_air` from `1e-8` to `1e-4` | The test `contact_time < dt + abs_tol` is done in float32, where the contact time accumulated over the physics sub-steps of one control step can exceed `dt` by more than `1e-8`; first contacts are then missed. None of the reward terms in this repository calls these two functions, so this change does not affect the released task. It is included to keep the environment identical to the one the policy was trained in, and because any reward that uses first-contact detection needs it. |
