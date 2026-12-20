"""D1-1 reference EB frame and SO(3) kinematics; not a nonlinear equilibrium element.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from structdesignpy.elements.frame3d import (
    ORIENTATION_SIN_MIN as ORIENTATION_SIN_MIN,
)
from structdesignpy.elements.frame3d import (
    ElasticSection3D as ElasticSection3D,
)
from structdesignpy.elements.frame3d import (
    ReferenceFrame3D as ReferenceFrame3D,
)
from structdesignpy.elements.frame3d import (
    basis_from_xz as basis_from_xz,
)
from structdesignpy.elements.frame3d import (
    global_reference_tangent as global_reference_tangent,
)
from structdesignpy.elements.frame3d import (
    local_reference_tangent as local_reference_tangent,
)
from structdesignpy.elements.frame3d import (
    norm3 as norm3,
)
from structdesignpy.elements.frame3d import (
    reference_transform as reference_transform,
)
from structdesignpy.elements.frame3d import (
    unit as unit,
)
from structdesignpy.elements.frame3d import (
    vector3 as vector3,
)
from structdesignpy.core.kinematics.spatial import (
    NodePose3D as NodePose3D,
)
from structdesignpy.core.kinematics.spatial import (
    _use_reference_chord_increment as _use_reference_chord_increment,
)
from structdesignpy.core.kinematics.spatial import (
    corotating_kinematics as corotating_kinematics,
)

DOFS = ("UX", "UY", "UZ", "RX", "RY", "RZ")
