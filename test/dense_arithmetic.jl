@testitem "Dense arithmetic destination reuse and Base parity" begin
    using MutatingFunctions, Test, Dates

    @testset "rank, arity, empties and ownership" begin
        for dims in ((), (3,), (2, 3), (2, 1, 3), (0,), (2, 0), (0, 2, 3)),
                T in (Int, Float64, ComplexF64),
                (op, n) in ((+, 2), (-, 2), (+, 3), (+, 4), (+, 9))
            args = ntuple(i -> fill(T(i), dims), n)
            before = map(copy, args)
            expected = op(args...)
            cache = fill(T(-1), dims)
            @test apply!!(cache, op, args...) === cache
            @test isequal(cache, expected)
            @test all(isequal.(args, before))
            @test isequal(apply!!(nothing, op, args...), expected)

            # Zero-dimensional Arrays have only one shape. For other ranks,
            # a wrong-size destination must retain both its shape and contents.
            if !isempty(dims)
                wrong = fill(T(-1), (dims[1] + 1, dims[2:end]...))
                untouched = copy(wrong)
                result = apply!!(wrong, op, args...)
                @test result !== wrong
                @test isequal(result, expected)
                @test isequal(wrong, untouched)
                @test all(isequal.(args, before))
            end
        end
    end

    @testset "ordinary arithmetic shape errors, without broadcasting expansion" begin
        for (op, n) in ((+, 2), (-, 2), (+, 3), (+, 4), (+, 9))
            # These operands broadcast, but ordinary array arithmetic rejects
            # their different shapes. The destination must remain untouched.
            args = ntuple(i -> ones(2, i == n ? 3 : 1), n)
            cache = fill(-1.0, 2, 3)
            before = copy(cache)
            @test_throws DimensionMismatch op(args...)
            @test_throws DimensionMismatch apply!!(cache, op, args...)
            @test cache == before
            @test all(a -> all(isone, a), args)
        end
    end

    @testset "floating-point evaluation order" begin
        args = ([1e16, -0.0, Inf, NaN], [1.0, 0.0, -Inf, 1.0],
                [-1e16, -0.0, 1.0, 2.0], [1.0, -0.0, 2.0, 3.0])
        for n in (2, 3, 4, 9)
            operands = ntuple(i -> args[mod1(i, 4)], n)
            @test isequal(apply!!(zeros(4), +, operands...), +(operands...))
        end
        @test isequal(apply!!(zeros(4), -, args[1:2]...), -(args[1:2]...))
    end

    @testset "matching input types can produce a different element type" begin
        for dims in ((), (3,), (2, 1), (2, 1, 2), (2, 0)),
                (op, values, sentinel) in ((-, (Date(2026), Date(2025)), Date(1998)),
                                          (-, ('b', 'a'), 'x'),
                                          (+, (true, true), false),
                                          (+, (true, true, true, true), false))
            args = map(x -> fill(x, dims), values)
            cache = fill(sentinel, dims)
            expected = op(args...)
            result = apply!!(cache, op, args...)
            @test typeof(result) === typeof(expected)
            @test isequal(result, expected)
            @test result !== cache
            @test cache == fill(sentinel, dims)
        end

        # Abstract element types need not identify the concrete result type.
        cache = Number[-1, -1]
        a = Number[1, 2]
        result = apply!!(cache, +, a, a)
        @test result !== cache
        @test result == a + a
        @test typeof(result) === typeof(a + a)
        @test cache == Number[-1, -1]

        alloc_add(c, a, b) = @allocated apply!!(c, +, a, b)
        c, a, b = zeros(8), ones(8), ones(8)
        alloc_add(c, a, b)
        @test alloc_add(c, a, b) == 0
    end

    @testset "promotion and conversion stay on the existing fallback" begin
        generic = which(apply!!, Tuple{Any,Any,Vararg{Any}})
        for (op, n) in ((+, 2), (-, 2), (+, 3), (+, 4), (+, 9))
            args = ntuple(i -> i == 1 ? [1, 2] : [0.5, 1.5], n)
            before = map(copy, args)
            cache = [-1.0, -1.0]
            @test which(apply!!, Tuple{typeof(cache),typeof(op),map(typeof, args)...}) === generic
            @test apply!!(cache, op, args...) === cache
            @test cache == op(args...)
            # The copy fallback does not grow a cache that does not fit.
            empty_cache = Float64[]
            result = apply!!(empty_cache, op, args...)
            @test result isa Vector{Float64} && result == op(args...) && isempty(empty_cache)
            @test all(isequal.(args, before))
        end
        @test_throws InexactError apply!!(Int[], +, [1, 2], [0.5, 1.5])
        @test_throws MethodError apply!!(zeros(2), -, ones(2), ones(2), ones(2))

        view_input = view(ones(3), 1:2)
        @test which(apply!!, Tuple{Vector{Float64},typeof(+),typeof(view_input),Vector{Float64}}) === generic
        @test which(apply!!, Tuple{Matrix{Float64},typeof(+),Vector{Float64},Matrix{Float64}}) === generic
    end
end
