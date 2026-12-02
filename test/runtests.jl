# Carina: Copyright 2026 National Technology & Engineering Solutions of
# Sandia, LLC (NTESS). Under the terms of Contract DE-NA0003525 with NTESS,
# the U.S. Government retains certain rights in this software. This software
# is released under the BSD license detailed in the file LICENSE.md in the
# top-level Carina.jl directory.

using Adapt
using Statistics
using Test

include("../src/Carina.jl")
include("helpers.jl")

# Suppress per-input .log files during the test suite.
Carina.CARINA_WRITE_LOG_FILE[] = false

# ---------------------------------------------------------------------------
# Test registry — add new tests here in order.
# ---------------------------------------------------------------------------

const indexed_test_files = [
    (0, "termination-parsing.jl"),
    (21, "input-validation.jl"),
    (22, "amg-staleness.jl"),
    (23, "material-models.jl"),
    (24, "explicit-cfl.jl"),
    (25, "internal-variables-output.jl"),
    (26, "per-block-materials.jl"),
    (27, "status-tests.jl"),
    (28, "adaptive-stepping.jl"),
    (29, "matrix-free-operators.jl"),
    (30, "mechanics-quasistatic-cube-sd.jl"),
    (31, "logging-format.jl"),
    (32, "solver-branches.jl"),
    (33, "gpu-amg-vcycle.jl"),
    (34, "output-interval.jl"),
    (35, "inexact-newton.jl"),
    (36, "spelling.jl"),
    (37, "element-types-tet.jl"),
    (38, "projected-element.jl"),
    (39, "projected-general.jl"),
    (40, "quasistatic-predictor.jl"),
    (41, "amg-compressible-operator.jl"),
    (42, "recovery-vertex-space.jl"),
    (43, "tet15-consistent-mass.jl"),
    (44, "linear-solver-tolerances.jl"),
    (1, "mechanics-quasistatic-cube.jl"),
    (2, "mechanics-implicit-dynamic-cube.jl"),
    (3, "mechanics-explicit-dynamic-cube.jl"),
    (4, "mechanics-quasistatic-cube-linear-elastic.jl"),
    (5, "mechanics-implicit-dynamic-cube-lbfgs.jl"),
    (6, "mechanics-quasistatic-cube-lbfgs.jl"),
    (7, "mechanics-torsion.jl"),
    (8, "mechanics-sphere.jl"),
    (9, "mechanics-quasistatic-cube-neumann-bc.jl"),
    (16, "mechanics-quasistatic-cube-point-load.jl"),
    (10, "mechanics-clamped-wave.jl"),
    (17, "mechanics-clamped-wave-bc.jl"),
    (11, "mechanics-quasistatic-cube-gravity.jl"),
    (12, "mechanics-quasistatic-cube-nlcg.jl"),
    (13, "mechanics-implicit-dynamic-cube-nlcg.jl"),
    (14, "mechanics-gpu-device.jl"),
    (15, "mechanics-quasistatic-cube-chebyshev.jl"),
    (18, "initial-conditions-traveling-wave.jl"),
    (19, "element-char-length.jl"),
    (20, "mechanics-implicit-dynamic-cube-amg.jl"),
]

# ---------------------------------------------------------------------------
# Argument parsing  (same flags as Norma: --list, --filter, --quick, indices)
# ---------------------------------------------------------------------------

function print_available_tests()
    Carina._carina_log(0, :setup, "Available tests:")
    for (i, file) in indexed_test_files
        Carina._carina_log(0, :setup, rpad("[$i]", 5) * file)
    end
end

function parse_args(args)
    if "--list" in args
        print_available_tests()
        exit(0)
    end

    filter_idx  = findfirst(isequal("--filter"), args)
    name_filter = filter_idx !== nothing && filter_idx < length(args) ?
                  lowercase(args[filter_idx + 1]) : ""

    quick_only = "--quick" in args

    selected_indices = try
        parse.(Int, filter(x -> occursin(r"^\d+$", x), args))
    catch
        Carina._carina_log(0, :warn, "Invalid test index.")
        exit(1)
    end

    candidate_tests = if !isempty(selected_indices)
        valid = Set(i for (i, _) in indexed_test_files)
        for i in selected_indices
            if i ∉ valid
                Carina._carina_log(0, :warn, "Invalid test index: $i")
                exit(1)
            end
        end
        filter(t -> t[1] in selected_indices, indexed_test_files)
    else
        indexed_test_files
    end

    if !isempty(name_filter)
        candidate_tests = filter(t -> occursin(name_filter, lowercase(t[2])), candidate_tests)
        if isempty(candidate_tests)
            Carina._carina_log(0, :warn, "No tests match filter \"$name_filter\".")
            exit(1)
        end
    end

    return candidate_tests
end

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

tests_to_run = parse_args(ARGS)

start_time = time()
Carina._carina_log(0, :carina, "BEGIN TESTS")

@testset verbose=true "Carina.jl Test Suite" begin
    for (i, file) in tests_to_run
        Carina._carina_log(0, :setup, "[$i] $file")
        t0 = time()
        include(file)
        Carina._carina_log(0, :time, "[$i] wall = $(Carina.format_time(time() - t0))")
    end
end

Carina._carina_log(0, :time, "Total wall time = $(Carina.format_time(time() - start_time))")
Carina._carina_log(0, :carina, "END TESTS")
