import sys
from pathlib import Path

import numpy as np

# Let this file find the armlab package when it's run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
np.set_printoptions(precision=4, suppress=True)

from armlab.jacobian import geometric_jacobian

for elbow in [-1.288, -1.0, -0.5, 0.0]:
    J = geometric_jacobian([0, 0, elbow, 0.033, 0])
    print(elbow, np.linalg.svd(J, compute_uv=False))
