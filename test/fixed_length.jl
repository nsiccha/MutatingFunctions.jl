@testitem "apply_fixed!! never changes the cache's length" begin
    using MutatingFunctions, Test
    using Random: Xoshiro
    using Statistics: quantile

    # One call per registered vector form, by the length of its result.
    calls = [
        ("zeros", n -> (zeros, n)), ("ones", n -> (ones, n)), ("fill", n -> (fill, 2.5, n)),
        ("map", n -> (map, +, collect(1.0:n), collect(1.0:n+1))),
        ("map over a range and an iterator", n -> (map, x -> 2x, (Float64(i) for i in 1:n))),
        ("sort", n -> (sort, collect(float(n):-1:1))),
        ("sortperm", n -> (sortperm, collect(float(n):-1:1))),
        ("reverse", n -> (reverse, collect(1.0:n))),
        ("cumsum", n -> (cumsum, collect(1.0:n))),
        ("cumprod", n -> (cumprod, collect(1.0:n))),
        ("accumulate", n -> (accumulate, max, collect(1.0:n))),
        ("collect", n -> (collect, 1.0:n)),
        ("collect of unknown length", n -> (collect, Iterators.filter(>(0), 1.0:n))),
        ("copy", n -> (copy, collect(1.0:n))),
        ("broadcast", n -> (broadcast, muladd, collect(1.0:n), 2.0, 1.0)),
        ("gather", n -> (getindex, collect(1.0:9), collect(n:-1:1))),
        ("mask gather", n -> (getindex, collect(1.0:9), collect(1:9) .<= n)),
        ("row gather", n -> (getindex, reshape(collect(1.0:18), 2, 9), 2, collect(n:-1:1))),
        ("row mask gather", n -> (getindex, reshape(collect(1.0:18), 2, 9), 2, collect(1:9) .<= n)),
        ("quantile", n -> (quantile, collect(1.0:9), collect(1.0:n) ./ 9)),
        ("unregistered function", n -> (x -> x .+ 1, collect(1.0:n))),
    ]
    random = [("rand", n -> (rand, n)), ("randn", n -> (randn, n))]

    @testset "$name" for (name, call) in [calls; random]
        for n in (0, 1, 3, 5), len in (0, 1, 3, 5)
            f, args... = call(n)
            inputs = deepcopy(args)
            c = fill(-7.0, len)
            got = @inferred apply_fixed!!(c, f, args...)
            @test got isa Vector{Float64} && length(got) == n
            f in (rand, randn) || @test got == f(args...)
            @test length(c) == len
            @test n == len ? got === c : (got !== c && all(==(-7.0), c))
            all(a -> a isa AbstractArray, args) && @test isequal(args, inputs)
            # The same rule for a view, which has no `resize!` at all.
            flat = fill(-7.0, len + 2)
            v = view(flat, 2:len+1)
            got = apply_fixed!!(v, f, args...)
            @test length(got) == n && (got === v) == (n == len)
            f in (rand, randn) || @test got == f(args...)
            @test flat[1] == flat[end] == -7.0
        end
    end

    @testset "every fixed vector method is exercised" begin
        # Compare actual dispatch, so each gather signature counts separately.
        # The unregistered call exercises the generic forwarding method.
        fixed = MutatingFunctions._Fixed(Float64[])
        listed = Set(which(apply!!, Base.typesof(fixed, call(1)...)) for (_, call) in [calls; random])
        registered = methods(apply!!, Tuple{typeof(fixed),Any,Vararg{Any}})
        @test listed == Set(m for m in registered if m.module === MutatingFunctions)

        # General vector forms must accept the marker too. Products and solves
        # take pre-sized vector or matrix destinations and have their own policy.
        for m in methods(apply!!)
            m.module === MutatingFunctions || continue
            dest = Base.unwrap_unionall(m.sig).parameters[2]
            AbstractVector <: dest && dest !== AbstractVecOrMat || continue
            @test m in listed
        end
    end

    @testset "keywords, scalars, other caches" begin
        c = fill(-7.0, 3)
        @test apply_fixed!!(c, sort, [1.0, 3.0, 2.0]; rev=true) === c && c == [3.0, 2.0, 1.0]
        @test apply_fixed!!(c, cumsum, [1.0, 2.0]; dims=1) == [1.0, 3.0] && length(c) == 3
        @test apply_fixed!!(c, (x; s) -> s .* x, [1.0, 2.0]; s=3) == [3.0, 6.0] && length(c) == 3
        @test apply_fixed!!(c, sum, 1:5) === 15
        @test apply_fixed!!(nothing, zeros, 2) == zeros(2)
        @test apply_fixed!!(nothing, sort, [1, 2]; rev=true) == [2, 1]
        @test c == [3.0, 2.0, 1.0]
        # vector results keep the cache's element type, as with `apply!!`
        @test apply_fixed!!(Float32[], fill, 1, 2) isa Vector{Float32}
        @test apply_fixed!!(falses(1), fill, true, 2) == trues(2)
        # broadcasts into a matrix, dense arithmetic
        M = zeros(2, 2)
        @test apply_fixed!!(M, broadcast, +, [1 2; 3 4], 1) === M && M == [2 3; 4 5]
        @test apply_fixed!!(M, broadcast, +, [1 2 3], 1) == [2 3 4] && M == [2 3; 4 5]
        @test apply_fixed!!(c, +, [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]) === c && c == [2.0, 3.0, 4.0]
        @test apply_fixed!!(c, +, [1.0, 2.0], [1.0, 1.0]) == [2.0, 3.0] && c == [2.0, 3.0, 4.0]
        @test apply_fixed!!(c, broadcast, +, [1 2; 3 4], 1) == [2 3; 4 5] && c == [2.0, 3.0, 4.0]
    end

    @testset "a cache that overlaps the inputs" begin
        for (f, args) in ((getindex, c -> (c, [3, 1])), (getindex, c -> (c, [false, true, true])),
                          (map, c -> (-, view(c, 2:3))), (broadcast, c -> (-, view(c, 2:3))),
                          (getindex, c -> (c, [3, 1, 2])), (map, c -> (-, view(c, 3:-1:1))),
                          (broadcast, c -> (-, view(c, 3:-1:1))), (sort, c -> (c,)))
            c = [10.0, 20.0, 5.0]
            expected = f(args(copy(c))...)
            got = apply_fixed!!(c, f, args(c)...)
            @test got == expected && length(c) == 3
            @test length(expected) == 3 ? got === c : c == [10.0, 20.0, 5.0]
        end
    end

    @testset "products and solves" begin
        S, R = [2.0 1.0; 1.0 3.0], [1.0 2.0; 3.0 4.0; 5.0 7.0]
        v, w = [1.0, 2.0], [1.0, 2.0, 3.0]
        for (op, A, B) in ((*, S, v), (*, R, v), (*, R, S), (*, v, [1.0 2.0]), (*, v', S), (*, 2.0, v),
                           (\, S, v), (\, S, S), (\, R, w), (\, 2.0, v), (/, R, S), (/, S, S), (/, v, 2.0))
            expected = op(A, B)
            for cache in (fill(-7.0, size(expected)), fill(-7.0, size(expected) .+ 1), [-7.0], [-7.0;;])
                dims = size(cache)
                got = apply_fixed!!(cache, op, A, B)
                @test got ≈ expected && size(got) == size(expected)
                @test size(cache) == dims
                @test got === cache || all(==(-7.0), cache)
            end
        end
        for (op, A, B) in ((*, S, v), (*, R, S), (\, S, v), (/, R, S))
            cache = fill(-7.0, size(op(A, B)))
            @test apply_fixed!!(cache, op, A, B) === cache
        end
        @test apply_fixed!!([-7.0], *, v', v) === 5.0
        @test_throws DimensionMismatch apply_fixed!!(zeros(2), *, S, w)
    end

    @testset "no allocation when the result fits" begin
        bytes(c, f::F, args::Vararg{Any,N}) where {F,N} = @allocated apply_fixed!!(c, f, args...)
        c, x, A = zeros(3), [3.0, 1.0, 2.0], [1.0 2.0 3.0; 4.0 5.0 6.0]
        for args in ((fill, 1.0, 3), (zeros, 3), (copy, x), (cumsum, x), (map, +, x, x),
                     (broadcast, +, x, x), (getindex, x, [2, 1, 3]), (getindex, A, 1, [2, 1, 3]),
                     (reverse, x), (+, x, x))
            bytes(c, args...)
            @test bytes(c, args...) == 0
        end
    end
end

@testitem "The copy fallback keeps the cache's length" begin
    using MutatingFunctions, Test

    c = [1.0, 2.0]
    @test apply!!(c, x -> x .+ 1, [1.0, 2.0]) === c && c == [2.0, 3.0]
    got = apply!!(c, x -> x .+ 1, [1.0, 2.0, 3.0])
    @test got == [2.0, 3.0, 4.0] && got !== c && c == [2.0, 3.0]
    @test apply!!(c, x -> [1, 2, 3], 0) isa Vector{Float64}    # the cache's element type
    # A function can return its own argument. The result must not be that array:
    # a caller that keeps it as the next cache would overwrite its input.
    x = [1.0, 2.0, 3.0]
    @test apply!!(c, identity, x) == x && apply!!(c, identity, x) !== x
    @test apply_fixed!!(c, identity, x) !== x
    # A view has no `resize!`, and used to throw here.
    @test apply!!(view(zeros(4), 1:2), x -> x .+ 1, x) == [2.0, 3.0, 4.0]
end

@testitem "apply_fixed!! hands other packages' forms the cache itself" begin
    using MutatingFunctions, Test

    struct Doubled end
    (::Doubled)(x) = 2 .* x
    seen = Ref{Any}()
    MutatingFunctions.apply!!(cache::AbstractArray, ::Doubled, x) =
        (seen[] = cache; axes(cache) == axes(x) ? (cache .= 2 .* x) : 2 .* x)
    c = zeros(2)
    @test apply_fixed!!(c, Doubled(), [1.0, 2.0]) === c && seen[] === c && c == [2.0, 4.0]
    @test apply_fixed!!(c, Doubled(), [1.0, 2.0, 3.0]) == [2.0, 4.0, 6.0] && c == [2.0, 4.0]
end
