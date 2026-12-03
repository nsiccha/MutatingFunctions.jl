# Optional target-first release check. Run in an environment developing this
# package plus ReactiveKernels before its dense arithmetic adapters are removed:
#   julia --project=<compat-env> test/old_reactivekernels_compat.jl
# ReactiveKernels is deliberately not a dependency of the standalone test suite.
using MutatingFunctions, Test

const generic_before_rk = which(apply!!, Tuple{Any,Any,Vararg{Any}})
const mf_arithmetic_methods = Set(
    which(apply!!, Tuple{Vector{Float64},typeof(op),ntuple(_ -> Vector{Float64}, n)...})
    for (op, n) in ((+, 2), (-, 2), (+, 3), (+, 4), (+, 9)))

using ReactiveKernels

@testset "Target coexists with old ReactiveKernels arithmetic" begin
    ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
    @test ext !== nothing
    @test length(mf_arithmetic_methods) == 2
    @test all(m -> m.module === MutatingFunctions, mf_arithmetic_methods)
    @test all(m -> m in methods(apply!!), mf_arithmetic_methods)
    @test which(apply!!, Tuple{Any,Any,Vararg{Any}}) === generic_before_rk
    @test ext._GENERIC_APPLY === generic_before_rk

    ambiguities = Test.detect_ambiguities(MutatingFunctions, ext)
    @test isempty(filter(pair -> any(m -> m in mf_arithmetic_methods, pair), ambiguities))

    for dims in ((), (3,), (2, 3), (2, 1, 3), (0,), (2, 0), (0, 2, 3)),
            (op, n) in ((+, 2), (-, 2), (+, 3), (+, 4), (+, 9))
        args = ntuple(i -> fill(Float64(i), dims), n)
        cache = fill(-1.0, dims)
        signature = Tuple{typeof(cache),typeof(op),map(typeof, args)...}
        # The source registrations still win until its separate release
        # removes them. No source method has been replaced by the target.
        @test which(apply!!, signature).module === ext
        @test apply!!(cache, op, args...) === cache
        @test isequal(cache, op(args...))
        @test all(i -> all(==(Float64(i)), args[i]), 1:n)
        if !isempty(dims)
            wrong = fill(-1.0, (dims[1] + 1, dims[2:end]...))
            before = copy(wrong)
            @test isequal(apply!!(wrong, op, args...), op(args...))
            @test wrong == before
        end
    end
end
