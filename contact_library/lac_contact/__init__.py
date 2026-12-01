"""Contact libraries for LAC: robot-body contacts extracted from retargeted human motion.

A contact library is a set of entries, one per (clip, frame) with at least one contact on an
upper-body force point. Data generation samples entries from it: the upper-body pose becomes
the reference pose and the contact points and normals become the application points and
directions of the sampled external forces and couples.

Build one with ``python -m lac_contact build`` (see ``contact_library/README.md``).
"""

__all__ = ["schema", "health", "extract", "prescreen", "select"]
