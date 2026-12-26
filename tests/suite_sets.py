"""The short test sets: smoke (every package once), smoke_gpu (the card) and T0 (the per-commit verification tier).

One list for the whole suite, so no test file has to carry a marker. ``tests/conftest.py`` puts the markers
``smoke`` and ``t0`` on the listed tests at collection, except on tests that need a CUDA device: both sets run
without the card. ``smoke_gpu`` goes only on tests that need one, and when that set is asked for, a test of it that
skips is a failure. ``tests/test_suite_rules.py`` fails when a listed test no longer exists.

An entry is a file or ``file::function``, relative to the project folder. Run a set with::

    scripts/test.ps1 -Smoke
    scripts/test.ps1 -Card
    scripts/test.ps1 -T0

``python tests/suite_sets.py smoke t0`` prints the entries, one per line: the script hands them to pytest, because
collecting only these files is much faster than collecting the whole suite and dropping most of it.
"""

import sys

#: At least one entry per package under src/fea.
SMOKE_BY_PACKAGE: dict[str, tuple[str, ...]] = {
    "ccx": ("tests/ccx/test_solve_linear.py",),
    "commands": ("tests/commands/test_materials_commands.py",
                 "tests/commands/test_pipeline_cases.py::test_static_cantilever_from_a_step_file_to_a_checked_result",
                 "tests/commands/test_job_commands.py",
                 "tests/commands/test_render_animation.py::test_what_it_refuses_by_name",
                 "tests/commands/test_render_colours.py::test_the_names_and_limits_are_those_of_the_renderer",
                 "tests/commands/test_render_colours.py::test_an_unknown_map_is_refused_with_the_known_ones",
                 "tests/commands/test_render_flat_colours.py::test_a_command_refuses_a_picture_that_does_not_fit_on_the_card",
                 "tests/commands/test_study_mesh_series.py::test_registered_as_a_job_with_limits_in_its_schema"),
    "cooling": ("tests/cooling/test_cooling_correlations.py", "tests/cooling/test_cooling_study.py"),
    "core": ("tests/core/test_contracts.py", "tests/core/test_exports.py", "tests/core/test_seams.py"),
    "engine": ("tests/engine/test_registry.py", "tests/engine/test_local_engine.py",
               "tests/engine/test_gpu_loss.py::test_the_errors_of_the_cuda_layers", "tests/engine/test_spawn_in_job.py"),
    "explicit": ("tests/explicit/test_explicit_setup.py", "tests/explicit/test_contact_search.py"),
    "fem": ("tests/fem/test_elasticity.py", "tests/fem/test_constraints_patch.py"),
    "geometry": ("tests/geometry/test_importer.py", "tests/geometry/test_face_name_rules.py"),
    "interfaces": ("tests/interfaces/test_http_schema.py", "tests/interfaces/test_mcp_support.py", "tests/interfaces/test_broken_build.py",
                   "tests/interfaces/test_plan_documents.py"),
    "mesh": ("tests/mesh/test_gmsh_mesh.py", "tests/mesh/test_point_sizes.py::test_the_stored_meshes_are_of_the_installed_meshers",
             "tests/mesh/test_recipes.py::test_every_module_reads_the_numbers_through_a_wall_from_one_table",
             "tests/mesh/test_generate_convert.py::test_more_nodes_than_32_bits_count_are_refused_by_name",
             "tests/mesh/test_generate_convert.py::test_the_fallback_mesher_refuses_too_many_nodes_too"),
    "nonlinear": ("tests/nonlinear/test_linear_limit.py",),
    "results": ("tests/results/test_store.py", "tests/results/test_singular_smooth_limit.py"),
    "solvers": ("tests/solvers/test_cpu_solvers.py::test_contract_types",
                "tests/solvers/test_cpu_solvers.py::test_superlu_and_amg_reach_tolerance_and_agree"),
    "studies": ("tests/studies/test_run_static.py", "tests/studies/test_input_table.py", "tests/studies/test_name_refusals.py",
                "tests/studies/test_setup_statements.py", "tests/studies/test_working_values.py",
                "tests/studies/test_silent_unit_and_restart.py",
                "tests/studies/test_card_zero_stress.py::test_a_curved_part_held_on_every_face_and_heated_does_not_fail",
                "tests/studies/test_card_zero_stress.py::test_a_real_peak_is_judged_as_before",
                "tests/studies/test_card_measured_gates.py::test_the_planes_of_symmetry_are_found_from_the_part_and_everything_on_it",
                "tests/studies/test_card_measured_gates.py::test_a_symmetric_answer_passes_and_a_load_on_the_wrong_side_is_found"),
    "verify": ("tests/verify/test_convergence.py",),
    "viz": ("tests/viz/test_render.py", "tests/viz/test_units.py", "tests/viz/test_card_memory.py::test_fewer_samples_when_little_is_free",
            "tests/viz/test_card_memory.py::test_every_kind_of_picture_is_refused_before_a_window_opens",
            "tests/viz/test_setup_symbols.py::test_a_moment_stands_on_its_face_and_points_along_its_axis",
            "tests/viz/test_setup_symbols.py::test_the_curved_arrow_turns_by_the_right_hand_rule",
            "tests/viz/test_render_steps.py::test_each_frame_has_the_colour_and_the_shape_of_its_step"),
}

SMOKE: tuple[str, ...] = (
    "tests/test_suite_rules.py::test_a_library_the_project_uses_can_be_imported",
    "tests/test_suite_rules.py::test_no_test_skips_for_a_declared_library",
    *(entry for entries in SMOKE_BY_PACKAGE.values() for entry in entries),
)

#: For a new machine: the card starts, and one small solve on it per engine.
SMOKE_GPU: tuple[str, ...] = (
    "tests/core/test_gpu_startup.py::test_engine_runs_on_the_configured_card",
    "tests/solvers_gpu/test_gpu_double.py::test_plate_deflection_matches_plate_theory",
    "tests/studies/test_run_static.py::test_gpu_assembly_and_solver_match_cpu",
    "tests/fem_matfree/test_matfree_cantilever.py::test_cantilever_cg_matches_direct",
    "tests/nonlinear/test_gpu_element.py::test_a_run_gives_the_cpu_answer_with_either_linear_solver",
    "tests/explicit/test_explicit_study.py::test_a_slow_event_gives_the_static_answer_and_says_what_it_did_to_the_mass",
)

#: The benchmark cases that ``fea.verify`` assigns to tier T0. Written out, so that collecting the tests does not load
#: the CAD kernel; test_suite_rules.py compares it with the registry.
T0_CASES: tuple[str, ...] = (
    "patch_uniaxial", "cantilever_static", "lame_cylinder", "euler_column", "free_free_block", "cantilever_modal",
    "slab_1d_convection", "slab_1d_generation", "free_expansion", "restrained_bar",
)

#: What the plan puts in T0: patch tests, manufactured solutions on coarse meshes, a small CalculiX set, the ten
#: analytic cases, the schema and contract tests, and the invariants (rigid motion, symmetry, balance),
#: with the gates of the confidence card that rest on them.
T0: tuple[str, ...] = (
    "tests/test_suite_rules.py::test_a_t0_case_meets_its_targets",
    "tests/verify/test_cases.py",
    "tests/verify/test_targets.py",
    "tests/verify/test_convergence.py",
    "tests/verify/test_mms.py",
    "tests/verify/test_verify_harness_logic.py",
    "tests/verify/test_harness_reuse.py",
    "tests/verify/test_harness_manufactured.py",
    "tests/verify/test_tier.py",
    "tests/studies/test_card_measured_gates.py",
    "tests/studies/test_card_zero_stress.py",
    "tests/studies/test_card_solver_error.py",
    "tests/commands/test_study_mesh_series.py::test_three_meshes_give_the_finest_result_the_bands_of_a_series_that_hold_the_truth",
    "tests/commands/test_study_mesh_series.py::test_meshes_that_come_out_too_alike_are_refused_before_a_solve",
    "tests/commands/test_study_mesh_series.py::test_a_run_that_fails_on_a_finer_mesh_keeps_and_names_the_results_before_it",
    "tests/fem/test_constraints_patch.py",
    "tests/fem/test_elasticity.py",
    "tests/fem/test_error_fe.py",
    "tests/fem/test_rigid.py",
    "tests/fem/test_thermal.py",
    "tests/nonlinear/test_linear_limit.py",
    "tests/ccx/test_solve_linear.py",
    "tests/core/test_contracts.py",
    "tests/core/test_exports.py",
    "tests/interfaces/test_http_schema.py",
    "tests/interfaces/test_mcp.py",
    "tests/interfaces/test_mcp_session.py",
)

SETS: dict[str, tuple[str, ...]] = {"smoke": SMOKE, "smoke_gpu": SMOKE_GPU, "t0": T0}


def sets_of(nodeid: str) -> list[str]:
    """Names of the sets that hold the test with this id (``file::function[parameters]``)."""
    parts = nodeid.split("[", 1)[0].split("::")
    ids = {"::".join(parts[:n]) for n in range(1, len(parts) + 1)}
    return [name for name, entries in SETS.items() if ids.intersection(entries)]


if __name__ == "__main__":
    unknown = [name for name in sys.argv[1:] if name not in SETS]
    if unknown or not sys.argv[1:]:
        sys.exit(f"give one or more of: {', '.join(SETS)}")
    print("\n".join(dict.fromkeys(entry for name in sys.argv[1:] for entry in SETS[name])))
