@testitem "Unary minus, A + λI and permutedims reuse a matching dense cache" begin
    using MutatingFunctions, LinearAlgebra, Test

    generic = which(apply!!, Tuple{Any,Any,Vararg{Any}})
    A = [1.0 2.0; 3.0 4.0]
    R = [1.0 2.0 3.0; 4.0 5.0 6.0]
    p = collect(0.0:7.0)
    block = reshape(view(p, 2:7), 2, 3)      # a matrix read in place from a vector
    calls = [
        (-, (A,)), (-, (R,)), (-, (p,)), (-, (fill(2.0),)), (-, (zeros(2, 0),)), (-, (ones(2, 1, 3),)),
        (+, (A, 2.5I)), (+, (A, 3I)), (+, (A, true * I)), (+, (zeros(0, 0), I)), (+, ([1 2; 3 4], 2I)),
        (permutedims, (A,)), (permutedims, (R,)), (permutedims, (block,)), (permutedims, (zeros(2, 0),)),
        (permutedims, (["a" "b"; "c" "d"; "e" "f"],)),
    ]

    @testset "$op $(map(summary, args)) through $g" for (op, args) in calls, g in (apply!!, apply_fixed!!)
        expected = op(args...)
        before = deepcopy(args)
        @test which(apply!!, Tuple{typeof(expected),typeof(op),map(typeof, args)...}) !== generic
        cache = similar(expected)
        got = @inferred g(cache, op, args...)
        @test got === cache && isequal(got, expected)
        @test isequal(args, before)
        # Another size: the ordinary result, and the cache stays as it was.
        wrong = fill(one(eltype(expected)), size(expected) .+ 1)      # `one(String)` is ""
        if ndims(expected) > 0
            kept = copy(wrong)
            got = @inferred g(wrong, op, args...)
            @test got !== wrong && isequal(got, expected) && typeof(got) === typeof(expected)
            @test wrong == kept
        end
    end

    @testset "another element type" begin
        for g in (apply!!, apply_fixed!!)
            # `-true` is -1, and `1 + 0.5` is a float: neither fits the input's type.
            c = [true, false]
            @test g(c, -, [true, false]) == [-1, 0] && c == [true, false]
            c = zeros(Int, 2, 2)
            @test g(c, +, [1 2; 3 4], 0.5I) == [1.5 2.0; 3.0 4.5] && c == zeros(Int, 2, 2)
            c = zeros(Float32, 2, 2)
            @test g(c, permutedims, A) == [1.0 3.0; 2.0 4.0] && c == zeros(Float32, 2, 2)
            @test g(c, permutedims, A) isa Matrix{Float64}
            c = Number[0, 0]
            @test g(c, -, Number[1, 2.0]) == [-1, -2.0] && c == [0, 0]
        end
    end

    @testset "shared memory" begin
        for g in (apply!!, apply_fixed!!)
            c = copy(A)
            @test g(c, -, c) == -A
            c = copy(A)
            @test g(c, +, c, 2I) == A + 2I && c == A
            c = copy(A)
            @test g(c, permutedims, c) == permutedims(A) && c == A
            q = collect(1.0:4.0)
            c = reshape(q, 2, 2)
            @test g(c, permutedims, reshape(view(q, 1:4), 2, 2)) == [1.0 2.0; 3.0 4.0] && q == 1.0:4.0
        end
    end

    @testset "left to Base" begin
        @test_throws DimensionMismatch apply!!(zeros(2, 3), +, R, I)
        @test_throws DimensionMismatch apply_fixed!!(zeros(2, 3), +, R, I)
        # Base returns the vector itself, reshaped, so it must not become a cache.
        @test which(apply!!, Tuple{Matrix{Float64},typeof(permutedims),Vector{Float64}}) === generic
        @test apply!!(zeros(1, 8), permutedims, p) == permutedims(p)
    end

    @testset "no allocation when the result fits" begin
        bytes(g::G, c, f::F, args::Vararg{Any,N}) where {G,F,N} = @allocated g(c, f, args...)
        J = 2.5I
        for g in (apply!!, apply_fixed!!), (c, args) in
                ((zeros(2, 2), (-, A)), (zeros(2, 2), (+, A, J)), (zeros(3, 2), (permutedims, R)),
                 (zeros(3, 2), (permutedims, block)), (zeros(2), (copy, view(p, 2:3))))
            bytes(g, c, args...)
            @test bytes(g, c, args...) == 0
        end
    end
end

@testitem "copy of a contiguous vector view" begin
    using MutatingFunctions, Test

    p = collect(1.0:6.0)
    for (n, r) in ((0, 1:0), (1, 4:4), (3, 2:4)), len in (0, 1, 3, 5)
        src = view(p, r)
        c = fill(-7.0, len)
        @test (@inferred apply!!(c, copy, src)) === c && c == p[r]      # grows or shrinks
        c = fill(-7.0, len)
        got = @inferred apply_fixed!!(c, copy, src)
        @test got == p[r] && length(c) == len && (got === c) == (len == n)
        @test p == 1.0:6.0
    end
    # As for any vector, the result has the cache's element type.
    @test apply!!(zeros(Float32, 2), copy, view(p, 2:3)) isa Vector{Float32}
    @test apply_fixed!!(zeros(Float32, 1), copy, view(p, 2:3))::Vector{Float32} == [2, 3]
    # A cache that is itself a view, and one that shares memory with the source.
    flat = zeros(4)
    v = view(flat, 2:3)
    @test apply!!(v, copy, view(p, 5:6)) === v && flat == [0, 5, 6, 0]
    for r in (1:6, 2:4, 4:6, 3:2)
        c = copy(p)
        @test apply!!(c, copy, view(c, r)) === c && c == p[r]
        c = copy(p)
        got = apply_fixed!!(c, copy, view(c, r))
        @test got == p[r] && c == p
    end
end

@testitem "copy of a matrix or of an array of another rank" begin
    using MutatingFunctions, Test

    generic = which(apply!!, Tuple{Any,Any,Vararg{Any}})
    bytes(g::G, c, A) where {G} = @allocated g(c, copy, A)
    X, T, p = reshape(collect(1.0:12.0), 4, 3), reshape(collect(1.0:24.0), 2, 3, 4), collect(1.0:12.0)
    sources = [X, T, fill(2.0), zeros(2, 0), ["a" "b"; "c" "d"],
               view(X, :, 2:3), view(X, 2:3, :), view(X, [3, 1], :), view(T, :, :, 2), view(p, 3),
               reshape(view(p, 2:7), 2, 3), reshape(view(p, 1:2:12), 3, 2)]
    @testset "$(summary(A)) through $g" for A in sources, g in (apply!!, apply_fixed!!)
        before, expected = deepcopy(A), copy(A)
        # ReactiveKernels keeps a buffer only for a call with a method of its own.
        @test which(apply!!, Tuple{typeof(expected),typeof(copy),typeof(A)}) !== generic
        c = similar(expected)
        @test (@inferred g(c, copy, A)) === c && c == expected && A == before
        bytes(g, c, A)
        @test bytes(g, c, A) == 0
        ndims(A) == 0 && continue
        # Another size: the ordinary result, and the cache stays as it was.
        wrong = fill(one(eltype(A)), size(A) .+ 1)      # `one(String)` is ""
        kept = copy(wrong)
        got = @inferred g(wrong, copy, A)
        @test got == expected && typeof(got) === typeof(expected) && wrong == kept
    end

    for g in (apply!!, apply_fixed!!)
        # The same number of elements in another shape, and another element type.
        c = zeros(3, 4)
        @test g(c, copy, X) == X && c == zeros(3, 4)
        c = zeros(Float32, 4, 3)
        @test g(c, copy, X)::Matrix{Float64} == X && c == zeros(Float32, 4, 3)
        # An entry that is not defined stays so, as in Base.
        c = ["a" "b"]
        @test g(c, copy, Matrix{String}(undef, 1, 2)) === c && !isassigned(c, 1)
        # A source that shares memory with the cache.
        for source in (c -> c, c -> view(c, 4:-1:1, :), c -> reshape(view(c, 12:-1:1), 4, 3))
            c = copy(X)
            expected = copy(source(c))
            @test g(c, copy, source(c)) == expected && c == X
        end
        # What `copy` does not turn into an `Array`, and a lazy transpose.
        for A in (X .> 2, X')
            got = g(zeros(size(A)), copy, A)
            @test got == A && typeof(got) === typeof(copy(A))
        end
    end
end
