"""The TET10 element library: shape functions, assembly, loads, supports, stress recovery, error estimate,
heat conduction, geometric stiffness, rigid-body checks and matrix-free operators.

Names load on first use. GPU assembly is the subpackage ``fea.fem.gpu``.
"""

from fea._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    # shape functions, quadrature and element geometry
    "INTEGRATION_RULES": "shape", "integration_rule": "shape", "tet10_grad": "shape", "tet10_shape": "shape",
    "tet_rule": "shape", "tet_rule_degree": "shape", "tri6_grad": "shape", "tri6_shape": "shape",
    "tri_rule_degree": "shape",
    "tet_geometry": "elemgeom", "tet_jacobian_det": "elemgeom", "tri_geometry": "elemgeom",
    # elasticity and assembly
    "b_matrix": "elasticity", "d_matrix": "elasticity",
    "Pattern": "assembly", "assemble_mass": "assembly", "assemble_on_pattern": "assembly",
    "assemble_stiffness": "assembly", "csr_pattern": "assembly", "element_mass": "assembly",
    "element_stiffness": "assembly",
    # loads and supports
    "amplitude_factor": "loads", "assemble_loads": "loads", "face_area": "loads", "force_vector": "loads",
    "gravity_vector": "loads", "pressure_vector": "loads", "resultant": "loads", "thermal_load_vector": "loads",
    "traction_vector": "loads",
    "Constraints": "constraints", "build_constraints": "constraints", "face_reactions": "constraints",
    "plane_normal": "constraints", "reaction_total": "constraints",
    # constraints that couple several nodes, and ties between separate meshes
    "DofRelation": "mpc", "NodeRelation": "mpc", "ScalarReduction": "mpc", "TiedConstraints": "mpc",
    "compose": "mpc", "joint_conductance": "mpc",
    "TieOptions": "ties", "TiePlan": "ties", "TieProblem": "ties", "TieReport": "ties",
    "build_tied_constraints": "ties", "collocation_weights": "ties", "mortar_weights": "ties",
    "plan_ties": "ties", "tie_options": "ties", "tie_relation": "ties", "tie_report": "ties",
    "TiePairing": "ties", "tie_pairing": "ties",
    # stress recovery and error estimate
    "BodyNodalField": "recovery", "element_strain_energy": "recovery", "extrapolate_by_body": "recovery",
    "extrapolate_to_nodes": "recovery", "nodal_stress": "recovery", "patch_recover": "recovery",
    "strain_energy": "recovery", "strain_stress_ip": "recovery",
    "ErrorEstimate": "error", "SingularitySuspects": "error", "reentrant_edge_nodes": "error",
    "refinement_indicator": "error", "singularity_suspects": "error", "zz_estimate": "error",
    # heat conduction
    "HeatBalance": "thermal", "ThermalSystem": "thermal", "TransientResult": "thermal",
    "assemble_capacity": "thermal", "assemble_conductivity": "thermal", "assemble_thermal": "thermal",
    "heat_balance": "thermal", "heat_flux_ip": "thermal", "heat_flux_nodal": "thermal",
    "solve_steady": "thermal", "solve_transient": "thermal",
    # buckling and rigid-body checks
    "assemble_geometric_stiffness": "geometric", "element_geometric_stiffness": "geometric",
    "stress_tensor": "geometric",
    "constrained_rigid_modes": "rigid", "count_rigid_modes": "rigid", "rigid_body_modes": "rigid",
    "total_mass_and_inertia": "rigid",
    # matrix-free operators (GPU)
    "ConductivityOperator": "matfree", "StiffnessOperator": "matfree", "color_elements": "matfree",
})
