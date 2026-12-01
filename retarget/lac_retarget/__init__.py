"""Retargeting extensions for LAC on top of holosoma (amazon-far/holosoma).

* OMOMO: single robot with an object, wrist keypoints tracked at the palm
  (``lac_retarget.omomo``), on convex-decomposed object scenes (``lac_retarget.models.objects``).
* InterX: two robots; each person is first retargeted alone, then the first robot is
  retargeted again with the second one as the interaction partner (``lac_retarget.interx``).

The results carry per-frame contact logs, from which ``lac_contact`` builds contact libraries.
"""
