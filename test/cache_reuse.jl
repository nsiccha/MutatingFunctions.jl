@testitem "Cache reuse preserves result shape" begin
    using MutatingFunctions, Test

    @testset "copy and map with a vector cache" begin
        generic = which(apply!!, Tuple{Any,Any,Vararg{Any}})
        @test which(apply!!, Tuple{Vector{Int},typeof(copy),Matrix{Int}}) === generic
        for cache in (Int[], fill(-1, 4))
            before = copy(cache)
            a = [1 2; 3 4]
            b = reshape(1:4, 4, 1)
            @test_throws DimensionMismatch map(+, a, b)
            @test_throws DimensionMismatch apply!!(cache, map, +, a, b)
            @test cache == before
            for m in (a, view(a, :, 1:1), zeros(Int, 2, 0))
                result = apply!!(cache, copy, m)
                @test result == copy(m)
                @test !Base.mightalias(m, result)
                @test apply!!(cache, map, identity, m) == map(identity, m)
                @test apply!!(cache, map, +, m, m) == map(+, m, m)
                @test cache == before
            end
            @test apply!!(cache, map, +, a, 1:4) === cache
            @test cache == map(+, a, 1:4)
            for source in (vec(a), view(a, :, 2), Int[])
                @test apply!!(cache, copy, source) === cache
                @test cache == copy(source)
                @test !Base.mightalias(cache, source)
            end
        end
        alloc_copy(c, a) = @allocated apply!!(c, copy, a)
        c, a = zeros(8), ones(8)
        alloc_copy(c, a)
        @test alloc_copy(c, a) == 0
    end

    @testset "broadcast uses the expression's own axes" begin
        cache = apply!!(nothing, broadcast, +, ones(2, 3), 1)
        for a in (fill(9., 2, 1), zeros(2, 0), zeros(1, 3), ones(2, 3, 1), 1:3)
            before = copy(cache)
            result = apply!!(cache, broadcast, +, a, 1)
            expected = broadcast(+, a, 1)
            @test typeof(result) === typeof(expected)
            @test result == expected
            @test cache == before
        end
        @test_throws DimensionMismatch apply!!(cache, broadcast, +, ones(2, 2), ones(2, 3))
        @test cache == fill(2., 2, 3)
        for cols in (3, 1, 0)
            visits = Ref(0)
            data = ((visits[] += 1; i) for i in 1:2)
            result = apply!!(cache, broadcast, +, data, ones(1, cols))
            @test visits[] == 2
            @test result == broadcast(+, [1, 2], ones(1, cols))
            @test (result === cache) == (cols == 3)
            @test cache == [2 2 2; 3 3 3]
        end
        vec_cache = [-1, -1]
        @test apply!!(vec_cache, broadcast, +, ones(2, 1), 1) == fill(2., 2, 1)
        @test vec_cache == [-1, -1]
        alloc_broadcast(c, a) = @allocated apply!!(c, broadcast, +, a, 1)
        a = ones(2, 3)
        alloc_broadcast(cache, a)
        @test alloc_broadcast(cache, a) == 0
    end
end

@testitem "Right division checks both input and output dimensions before writing" begin
    using MutatingFunctions, Test, LinearAlgebra
    B = Matrix{Float64}(I, 2, 2)
    A = [2. 4.]
    for divisor in (B, lu(B))
        cache = apply!!(nothing, /, [8. 9.; 10. 11.], divisor)
        before = copy(cache)
        @test_throws DimensionMismatch apply!!(cache, /, A, divisor)
        @test cache == before
        for sentinel in (-7., 13.)
            for dims in ((2, 1), (2,), (1, 1), (2, 2))
                wrong = fill(sentinel, dims)
                @test_throws DimensionMismatch apply!!(wrong, /, A, divisor)
                @test wrong == fill(sentinel, dims)
            end
            valid = fill(sentinel, 1, 2)
            @test_throws DimensionMismatch ones(1, 1) / divisor
            @test_throws DimensionMismatch apply!!(valid, /, ones(1, 1), divisor)
            @test valid == fill(sentinel, 1, 2)
            @test apply!!(valid, /, A, divisor) === valid
            @test valid ≈ A / divisor
        end
    end
    alloc_div(c, a, factors) = @allocated apply!!(c, /, a, factors)
    c, factors = similar(A), lu(B)
    alloc_div(c, A, factors)
    @test alloc_div(c, A, factors) == 0
end

@testitem "Vector writes preserve reads from overlapping storage" begin
    using MutatingFunctions, Test

    struct EagerTail end
    Broadcast.broadcasted(::EagerTail, a::Vector) = view(a, 2:length(a))

    @testset "broadcast protects prepared inputs before resizing" begin
        for tail in (100, -40)
            c = [10, tail]
            resize!(c, 1)
            @test apply!!(c, broadcast, +, c, [1, 2]) === c
            @test c == [11, 12]
        end
        c = [10]
        visits = Ref(0)
        nested = Broadcast.broadcasted(+, c, 2)
        data = ((visits[] += 1; i) for i in 1:3)
        @test apply!!(c, broadcast, *, data, nested) === c
        @test c == [12, 24, 36]
        @test visits[] == 3
        @test apply!!(c, broadcast, +, Ref(c, 1), [1, 2, 3]) === c
        @test c == [13, 14, 15]
        @test apply!!(c, broadcast, getindex, Ref(c), [3, 2, 1]) === c
        @test c == [15, 14, 13]
        @test apply!!(c, broadcast, +, view(c, 2:3), 1) === c
        @test c == [15, 14]
        @test apply!!(c, broadcast, EagerTail(), c) === c
        @test c == [14]
    end

    @testset "shifted and disjoint views" begin
        for op in (map, broadcast), (from, to) in ((1:3, 2:4), (2:4, 1:3), (1:3, 4:6))
            a = collect(1:6)
            src, dst = view(a, from), view(a, to)
            expected = copy(src)
            @test apply!!(dst, op, identity, src) === dst
            @test dst == expected
        end
        c = [10, 20, 30]
        @test apply!!(c, map, +, [1, 2], view(c, 2:3)) === c
        @test c == [21, 32]
        alloc_inplace(c, op) = @allocated apply!!(c, op, abs, c)
        for op in (map, broadcast), input in (c, trues(3))
            alloc_inplace(input, op)
            @test alloc_inplace(input, op) == 0
        end
    end

    @testset "gather sources, indices and masks" begin
        for idx in ([3, 2, 1], [3, 1], [3, 3, 1, 2], Bool[false, true, true])
            c = [10, 20, 30]
            expected = c[idx]
            @test apply!!(c, getindex, c, idx) === c
            @test c == expected
        end
        for idx in ([3, 1, 2], Bool[false, true, false])
            a = [10 20 30; 40 50 60]
            expected = a[1, idx]
            dst = view(a, 1, 1:length(expected))
            @test apply!!(dst, getindex, a, 1, idx) === dst
            @test dst == expected
        end
        for row in (false, true)
            data = [1, 2, 3, 4]
            idx, dst = view(data, 1:3), view(data, 2:4)
            a = [30, 20, 10]
            args = row ? (reshape(a, 1, :), 1, idx) : (a, idx)
            @test apply!!(dst, getindex, args...) === dst
            @test dst == a
            mask = Bool[false, true, true]
            a = Bool[false, true, false]
            args = row ? (reshape(a, 1, :), 1, mask) : (a, mask)
            @test apply!!(mask, getindex, args...) === mask
            @test mask == [true, false]
        end
    end

    @testset "linear and row gathers from a view" begin
        alloc_gather(g::G, c, args::Vararg{Any,N}) where {G,N} = @allocated g(c, getindex, args...)
        a = view(collect(1.0:12.0), 2:11)
        m = reshape(a, 2, 5)
        for g in (apply!!, apply_fixed!!), source in ((a,), (m, 2))
            n = length(source) == 1 ? length(a) : size(m, 2)
            mask = isodd.(1:n)
            for idx in ([3, 1, 3], mask, Vector{Bool}(mask), falses(n))
                expected = getindex(source..., idx)
                c = zeros(length(expected))
                @test g(c, getindex, source..., idx) === c
                @test c == expected
                alloc_gather(g, c, source..., idx)
                @test alloc_gather(g, c, source..., idx) == 0
            end
        end
    end
end
