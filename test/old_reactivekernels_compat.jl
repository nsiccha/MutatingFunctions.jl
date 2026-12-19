# Optional release check: ReactiveKernels versions that still define methods this
# package now has must load beside it. Run in an environment developing both:
#   julia --project=<compat-env> test/old_reactivekernels_compat.jl
# ReactiveKernels is deliberately not a dependency of the standalone test suite.
using MutatingFunctions, Test

const generic_before_rk = which(apply!!, Tuple{Any,Any,Vararg{Any}})
const mf_arithmetic_methods = Set(
    which(apply!!, Tuple{Vector{Float64},typeof(op),ntuple(_ -> Vector{Float64}, n)...})
    for (op, n) in ((+, 2), (-, 2), (+, 3), (+, 4), (+, 9)))

# The calls ReactiveKernels up to 0.2.144 has a method of its own for.
using LinearAlgebra
const former_rk_calls = let p = collect(1.0:6.0), A = [1.0 2.0; 3.0 4.0]
    [(zeros(2, 2), +, (A, 2.5I)), (zeros(2, 2), -, (A,)), (zeros(2, 2), permutedims, (A,)),
     (zeros(3, 2), permutedims, (reshape(view(p, 1:6), 2, 3),)), (zeros(3), copy, (view(p, 2:4),))]
end
call_method((cache, op, args)) = which(apply!!, Tuple{typeof(cache),typeof(op),map(typeof, args)...})
const mf_call_methods = map(call_method, former_rk_calls)

using ReactiveKernels

@testset "Calls that ReactiveKernels used to register" begin
    ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
    @test all(m -> m.module === MutatingFunctions && m in methods(apply!!), mf_call_methods)
    ambiguities = Test.detect_ambiguities(MutatingFunctions, ext)
    @test isempty(filter(pair -> any(m -> m in mf_call_methods, pair), ambiguities))
    for (call, mf_method) in zip(former_rk_calls, mf_call_methods), g in (apply!!, apply_fixed!!)
        cache, op, args = call
        @test call_method(call) === mf_method || call_method(call).module === ext
        fill!(cache, -1.0)
        @test g(cache, op, args...) === cache && cache == op(args...)
    end
    println("COMPAT ReactiveKernels ", pkgversion(ReactiveKernels), ": its own method wins for ",
            count(c -> call_method(c).module === ext, former_rk_calls), " of ", length(former_rk_calls), " calls")
end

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
        # ReactiveKernels' own method wins in the versions that still have one.
        @test which(apply!!, signature).module in (ext, MutatingFunctions)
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
