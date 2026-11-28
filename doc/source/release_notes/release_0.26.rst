:orphan:

scikit-image 0.26.0 (2026-XX-XX)
================================

We're happy to announce the release of scikit-image 0.26.0!

New Features
------------

- Add ``skimage.morphology.skeleton_graph`` and the
  ``skimage.morphology.SkeletonGraph`` data structure to organize a 2D
  skeleton into ordered paths between endpoint and junction nodes. Touching
  junction pixels are merged into a single node, closed loops and isolated
  pixels are preserved, and the result maps back to the input skeleton without
  modifying it.

Improvements
------------


API Changes
-----------


Bug Fixes
--------


Deprecations
------------


Contributors to this release
----------------------------
