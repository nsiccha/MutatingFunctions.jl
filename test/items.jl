@testitem "MutatingFunctions" begin
    using MutatingFunctions, Test
    using LinearAlgebra
    using Random
    using Statistics: quantile

    @testset "nothing cache = allocating" begin
        @test apply!!(nothing, zeros, 3) == zeros(3)
        @test apply!!(nothing, map, x -> x^2, 1:3) == [1, 4, 9]
    end

    @testset "cache reuse (Base forms)" begin
        c = Float64[]
        @test apply!!(c, zeros, 3) === c
        @test c == zeros(3)
        @test apply!!(c, ones, 2) === c && c == ones(2)
        @test apply!!(c, fill, 7.0, 4) === c && c == fill(7.0, 4)
        d = Int[]
        @test apply!!(d, map, x -> 2x, 1:3) === d && d == [2, 4, 6]
    end

    @testset "generic fallback" begin
        myalloc(n) = collect(1:n) .+ 0.0        # unregistered, returns a Vector
        c = zeros(3)
        @test apply!!(c, myalloc, 3) === c && c == [1.0, 2.0, 3.0]
        @test apply!!(c, sum, 1:5) == 15         # scalar result → passthrough
    end

    @testset "Statistics quantile" begin
        c = Float64[]
        p = [0.25, 0.5, 0.75]
        @test apply!!(c, quantile, collect(1.0:4.0), p) === c
        @test c == quantile(1.0:4.0, p)
    end

    @testset "obvious Base functions" begin
        c = Float64[]
        @test apply!!(c, sort, [3.0, 1.0, 2.0]) === c && c == [1.0, 2.0, 3.0]
        @test apply!!(c, sort, [3.0, 1.0, 2.0]; rev=true) === c && c == [3.0, 2.0, 1.0]
        @test apply!!(c, reverse, [1.0, 2.0, 3.0]) === c && c == [3.0, 2.0, 1.0]
        @test apply!!(c, cumsum, [1.0, 2.0, 3.0]) === c && c == [1.0, 3.0, 6.0]
        @test apply!!(c, cumprod, [1.0, 2.0, 3.0]) === c && c == [1.0, 2.0, 6.0]
        @test apply!!(c, accumulate, +, [1.0, 2.0, 3.0]) === c && c == [1.0, 3.0, 6.0]
        @test apply!!(c, collect, 1.0:3.0) === c && c == [1.0, 2.0, 3.0]
        @test apply!!(c, copy, [4.0, 5.0]) === c && c == [4.0, 5.0]
        @test apply!!(c, broadcast, +, [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) === c &&
              c == [11.0, 22.0, 33.0]
    end

    @testset "LinearAlgebra" begin
        A = [2.0 0.0; 0.0 3.0]
        b = [1.0, 2.0]
        c = zeros(2)
        @test apply!!(c, *, A, b) === c && c == A * b

        c2 = zeros(2)
        @test apply!!(c2, \, A, b) === c2 && c2 ≈ A \ b

        C = [4.0 0.0; 0.0 6.0]
        D = [2.0 0.0; 0.0 3.0]
        c3 = zeros(2, 2)
        @test apply!!(c3, /, C, D) === c3 && c3 ≈ C / D
    end

    @testset "Random" begin
        c = Float64[]
        @test apply!!(c, rand, 5) === c && length(c) == 5 && all(0 .<= c .<= 1)
        @test apply!!(c, randn, 3) === c && length(c) == 3
    end

    @testset "N-D broadcast fills any-rank cache in place" begin
        # Matrix cache: the generic fallback used to ignore it and allocate;
        # now it fills in place.
        tau = [2.0, 3.0]
        M = reshape(collect(1.0:10.0), 2, 5)
        cm = zeros(2, 5)
        @test apply!!(cm, broadcast, *, tau, M) === cm && cm == tau .* M
        # 3-arg fused vector broadcast fills the same buffer
        cv = zeros(4)
        @test apply!!(cv, broadcast, (x, y, z) -> x*y + z,
                      [1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0],
                      [1.0, 1.0, 1.0, 1.0]) === cv && cv == [11.0, 41.0, 91.0, 161.0]
        # vector resize-to-fit convenience is preserved
        c = Float64[]
        @test apply!!(c, broadcast, +, [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) === c &&
              c == [11.0, 22.0, 33.0]
    end

    @testset "vector broadcast sizes the cache as broadcast does" begin
        v2 = [1.0, 2.0]
        # A leading `Int` used to be taken for the running length (cache sized 5).
        @test apply!!(Float64[], broadcast, +, 5, v2) == [6.0, 7.0]
        c = zeros(2)
        @test apply!!(c, broadcast, +, 5, v2) === c && c == [6.0, 7.0]
        backing = zeros(4); cv = @view backing[2:3]
        @test apply!!(cv, broadcast, +, 5, v2) === cv && backing == [0.0, 6.0, 7.0, 0.0]
        # A length-1 argument stretches, so a length-0 one sets the length; it
        # used to be the longest argument's length.
        c = [1.0, 2.0]
        @test apply!!(c, broadcast, +, Float64[], 1.0) === c && isempty(c)
        @test apply!!(Float64[], broadcast, +, [1.0], Float64[]) == Float64[]
        # A tuple mixed with a vector still produces a vector.
        @test apply!!(c, broadcast, +, (1.0, 2.0), v2) === c && c == [2.0, 4.0]
        @test apply!!(Float64[], broadcast, +, (x for x in v2), 1.0) == [2.0, 3.0]
        @test apply!!(Float64[], broadcast, (g, x) -> g(x), abs, [-1.0, 2.0]) == [1.0, 2.0]
        @test apply!!(Float64[], broadcast, (T, x) -> T(x), Float64, [1, 2]) == [1.0, 2.0]
        @test apply!!(Float64[], broadcast, (s, x) -> length(s) * x, "ab", v2) == [2.0, 4.0]
        @test apply!!(Float64[], broadcast, +, fill(3.0), v2) == [4.0, 5.0]
        @test_throws DimensionMismatch apply!!(Float64[], broadcast, +, [1.0, 2.0, 3.0], v2)
        # The pre-sized hot path allocates nothing (measured inside a function).
        add!(c, a, b) = apply!!(c, broadcast, +, a, b)
        fused!(c, a, b) = apply!!(c, broadcast, (x, y, z) -> x * y + z, a, 2.0, b)
        shift!(c, a) = apply!!(c, broadcast, +, 5, a)
        alloc_add(c, a, b) = @allocated add!(c, a, b)
        alloc_fused(c, a, b) = @allocated fused!(c, a, b)
        alloc_shift(c, a) = @allocated shift!(c, a)
        a = randn(8); b = randn(8); c = zeros(8)
        alloc_add(c, a, b); alloc_fused(c, a, b); alloc_shift(c, a)
        @test alloc_add(c, a, b) == 0
        @test alloc_fused(c, a, b) == 0
        @test alloc_shift(c, a) == 0
    end

    @testset "gather (getindex) fills cache in place" begin
        A = collect(10.0:2.0:30.0)          # 11 elements
        c = Float64[]
        @test apply!!(c, getindex, A, [3, 1, 5, 2]) === c && c == A[[3, 1, 5, 2]]
        # range and boolean-mask indices size the cache correctly
        @test apply!!(c, getindex, A, 2:4) === c && c == A[2:4]
        mask = falses(length(A)); mask[[1, 6, 11]] .= true
        @test apply!!(c, getindex, A, mask) === c && c == A[mask]

        # SubArray source — the load-bearing PPL case `b = @view θ[lo:hi]; b[group]`.
        # A composed view-of-a-view used to make plain `AutoEnzyme` throw
        # `EnzymeRuntimeActivityError`; the elementwise gather reads scalars and
        # differentiates cleanly. Cover integer, range and boolean-mask indices.
        v = @view A[2:8]                    # 7-element SubArray into A
        @test apply!!(c, getindex, v, [3, 1, 5, 2]) === c && c == v[[3, 1, 5, 2]]
        @test apply!!(c, getindex, v, 2:4) === c && c == v[2:4]
        vmask = falses(length(v)); vmask[[1, 4, 7]] .= true
        @test apply!!(c, getindex, v, vmask) === c && c == v[vmask]
        # BitVector and Vector{Bool} masks both dispatch to the mask form
        @test apply!!(c, getindex, A, Bool[i in (1, 6, 11) for i in 1:length(A)]) === c &&
              c == A[mask]
        # a wrong-length mask is a DimensionMismatch, not a silent bad gather
        @test_throws DimensionMismatch apply!!(c, getindex, A, falses(length(A) - 1))
    end
end

@testitem "Caches preserve scalar and tuple broadcast results" begin
    using MutatingFunctions, Test

    struct EagerTuple end
    Broadcast.broadcasted(::EagerTuple, x::Vector) = Tuple(x)

    for g in (apply!!, apply_fixed!!), n in (0, 1, 2, 4)
        c = fill(-9.0, n)
        for x in (2.0, Ref(2.0), fill(2.0), (), (1.0,), (1.0, 2.0))
            @test g(c, broadcast, +, x, 1.0) === broadcast(+, x, 1.0)
            @test c == fill(-9.0, n)
        end
    end

    for g in (apply!!, apply_fixed!!)
        scalar_cache = fill(-9.0)
        for x in (2.0, Ref(2.0), fill(2.0))
            @test g(scalar_cache, broadcast, +, x, 1.0) === broadcast(+, x, 1.0)
            @test scalar_cache[] == -9.0
        end
        c = [10, 20]
        @test g(view(c, 1:1), broadcast, EagerTuple(), c) === (10, 20)
        @test g(c, broadcast, +, Ref(c, 2), 1) === 21
        @test g(c, broadcast, getindex, Ref(c), (2, 1)) === (20, 10)
        @test c == [10, 20]
        @test g(c, broadcast, +, (1, 2), [1, 1]) === c && c == [2, 3]
    end
end

@testitem "MutatingFunctions broadcast prepares inputs once" begin
    using MutatingFunctions, Test, Random

    # Single-pass iterators must be consumed just as they are by Base. Exercise
    # either argument position, singleton expansion and empty results.
    for data in (Int[], [2], [1, 2, 3]), prefix in ((), (10,), ([10],))
        expected = broadcast(+, prefix..., Iterators.Stateful(data))
        for cache in (Int[], fill(-999, 5), view(fill(-999, length(data) + 2), 2:length(data)+1))
            @test apply!!(cache, broadcast, +, prefix..., Iterators.Stateful(data)) === cache
            @test cache == expected
        end
    end

    # A reusable generator can return wrong values as well as perform extra
    # work if it is collected once for sizing and again for filling.
    visits = Ref(0)
    generated = ((visits[] += 1) for _ in 1:3)
    @test apply!!(Int[], broadcast, +, generated, 10) == [11, 12, 13]
    @test visits[] == 3

    # Preserve the RNG state after evaluating an iterator with random values.
    expected_rng = Xoshiro(42)
    actual_rng = Xoshiro(42)
    expected = broadcast(abs, (randn(expected_rng) for _ in 1:4))
    @test apply!!(Float64[], broadcast, abs, (randn(actual_rng) for _ in 1:4)) == expected
    @test rand(actual_rng) == rand(expected_rng)

    struct CountedBroadcastable{T}
        data::T
        calls::Base.RefValue{Int}
    end
    function Base.Broadcast.broadcastable(x::CountedBroadcastable)
        x.calls[] += 1
        x.data
    end
    data = [1, 2, 3]
    calls = Ref(0)
    @test apply!!(Int[], broadcast, +, CountedBroadcastable(data, calls), 10) == [11, 12, 13]
    @test calls[] == 1
    @test data == [1, 2, 3]

    # The prepared input determines the result, even for a custom wrapper.
    for g in (apply!!, apply_fixed!!)
        calls[] = 0
        c = [-1, -1]
        @test g(c, broadcast, +, CountedBroadcastable((1, 2), calls), 10) === (11, 12)
        @test calls[] == 1
        @test c == [-1, -1]
    end

    # Base may optimize a broadcast into an eager range instead of Broadcasted.
    cache = Int[]
    @test apply!!(cache, broadcast, +, 1:4, 10) === cache
    @test cache == broadcast(+, 1:4, 10)
    @test apply!!(cache, broadcast, +, 1:0, 10) === cache
    @test isempty(cache)
    nested = Base.Broadcast.broadcasted(+, data, 10)
    @test apply!!(cache, broadcast, *, nested, 2) === cache
    @test cache == broadcast(*, nested, 2)
end

@testitem "MutatingFunctions map and empty gather semantics" begin
    using MutatingFunctions, Test

    @testset "map follows the allocating call" begin
        for inputs in ((1:4, 10:11), (1:2, 10:13), (1:4, Int[]),
                       (Int[], 1:4), (1:4, 10:11, 20:22), (1:4,))
            expected = map(+, inputs...)
            for cache in (fill(-999, 5), Int[], view(fill(-999, length(expected) + 2), 2:length(expected)+1))
                @test apply!!(cache, map, +, inputs...) === cache
                @test cache == expected
            end
        end
        a = [1, 2, 3]; b = [10]
        @test apply!!(Int[], map, +, a, b) == map(+, a, b)
        @test a == [1, 2, 3] && b == [10]
        for itr in ((x for x in 1:3), Iterators.filter(isodd, 1:5))
            cache = Int[]
            @test apply!!(cache, map, x -> 2x, itr) === cache
            @test cache == map(x -> 2x, itr)
        end
        @test apply!!(Int[], map, x -> 2x, (1, 2, 3)) === map(x -> 2x, (1, 2, 3))
        # Julia 1.11 removed Base's `map(f)`. `apply!!` forwards to Base, so it
        # returns Base's value where the method exists and Base's error elsewhere.
        thrown(call) = try call(); nothing catch err; err end
        for f in (() -> 7, () -> [1, 2])
            if hasmethod(map, Tuple{typeof(f)})
                @test apply!!(Int[], map, f) == map(f)
                @test typeof(apply!!(Int[], map, f)) === typeof(map(f))
            else
                for err in (thrown(() -> map(f)), thrown(() -> apply!!(Int[], map, f)))
                    @test err isa MethodError
                    @test err.f === map && err.args === (f,)
                end
            end
        end
        A = reshape(1:4, 2, 2)
        @test apply!!(Int[], map, +, A, 1:4) == map(+, A, 1:4)

        mapped!(c, a, b) = apply!!(c, map, +, a, b)
        alloc_map(c, a, b) = @allocated mapped!(c, a, b)
        c = zeros(2); a = ones(4); b = ones(2)
        alloc_map(c, a, b)
        @test alloc_map(c, a, b) == 0
    end

    @testset "empty gathers still validate the scalar row" begin
        A = reshape(collect(1:6), 2, 3)
        for source in (A, view(A, :, :), reshape(1:6, 2, 3)),
            idx in (Int[], falses(3), fill(false, 3))
            cache = [-999]
            @test apply!!(cache, getindex, source, 1, idx) === cache
            @test cache == source[1, idx]
            for row in (0, 3)
                cache = [-999]
                @test_throws BoundsError source[row, idx]
                @test_throws BoundsError apply!!(cache, getindex, source, row, idx)
                @test cache == [-999]
            end
            @test_throws ArgumentError apply!!(Int[], getindex, source, true, idx)
        end
        @test apply!!(Int[], getindex, zeros(Int, 2, 0), 1, Int[]) == Int[]
        @test_throws BoundsError apply!!(Int[], getindex, zeros(Int, 0, 3), 1, Int[])

        gathered!(c, A, idx) = apply!!(c, getindex, A, 1, idx)
        alloc_gather(c, A, idx) = @allocated gathered!(c, A, idx)
        c = zeros(Int, 2); idx = [3, 1]
        alloc_gather(c, A, idx)
        @test alloc_gather(c, A, idx) == 0
    end
end

@testitem "MutatingFunctions quantile input ownership" begin
    using MutatingFunctions, Test
    using Statistics: quantile

    p = [0.75, 0.25, 0.5]
    data = [4.0, 1.0, 3.0, 2.0]
    for source in (data, view(data, 1:4), 1.0:4.0, (x for x in data)),
        cache in (Float64[], fill(-999.0, 3), view(fill(-999.0, 5), 2:4))
        expected = quantile(source, p)
        @test apply!!(cache, quantile, source, p) === cache
        @test cache == expected
        @test data == [4.0, 1.0, 3.0, 2.0]
        @test p == [0.75, 0.25, 0.5]
    end
    # Scalar probabilities and keyword calls use the existing generic fallback.
    @test apply!!(Float64[], quantile, data, 0.5) == quantile(data, 0.5)
    @test apply!!(Float64[], quantile, data, p; alpha=0.5, beta=0.5) ==
          quantile(data, p; alpha=0.5, beta=0.5)
    @test apply!!(Float64[], quantile, data, Float64[]) == Float64[]
    @test_throws ArgumentError apply!!(Float64[], quantile, Float64[], p)
    @test_throws ArgumentError apply!!(Float64[], quantile, data, [-0.1])
    @test data == [4.0, 1.0, 3.0, 2.0]
end

@testitem "MutatingFunctions iterator collection and division" begin
    using MutatingFunctions, Test, LinearAlgebra

    @testset "collect respects iterator size traits" begin
        for itr in (Iterators.filter(isodd, 1:5), (x for x in 1:5 if isodd(x)),
                    Iterators.filter(x -> false, 1:5), 1:3, (1, 2, 3))
            expected = collect(itr)
            for cache in (Int[], fill(-999, 5), view(zeros(Int, length(expected)), :))
                @test apply!!(cache, collect, itr) === cache
                @test cache == expected
            end
        end
        @test apply!!(Int[], collect, reshape(1:4, 2, 2)) == collect(reshape(1:4, 2, 2))
        collected!(c, itr) = apply!!(c, collect, itr)
        alloc_collect(c, itr) = @allocated collected!(c, itr)
        cache = zeros(Int, 3); itr = 1:3
        alloc_collect(cache, itr)
        @test alloc_collect(cache, itr) == 0
    end

    @testset "division delegates non-LU domains to Base" begin
        tall = [1.0 0.0; 0.0 1.0; 1.0 1.0]
        wide = copy(transpose(tall))
        square = [2.0 1.0; 1.0 3.0]
        for A in (tall, wide, square, lu(square), qr(tall), cholesky(square), Diagonal([2.0, 3.0]))
            for B in (ones(size(A, 1)), ones(size(A, 1), 2))
                expected = A \ B
                before_B = copy(B)
                cache = zeros(size(expected))
                @test apply!!(cache, \, A, B) === cache
                @test cache ≈ expected
                @test B == before_B
            end
        end
        for B in (tall, wide, square, lu(square), Diagonal([2.0, 3.0]))
            A = ones(2, size(B, 2))
            expected = A / B
            cache = zeros(size(expected))
            @test apply!!(cache, /, A, B) === cache
            @test cache ≈ expected
            @test A == ones(2, size(B, 2))
        end
        @test tall == [1.0 0.0; 0.0 1.0; 1.0 1.0]
        @test square == [2.0 1.0; 1.0 3.0]
        for a in (2.0, I)
            cache = zeros(2, 2)
            @test apply!!(cache, \, a, square) === cache
            @test cache == a \ square
            @test apply!!(cache, /, square, a) === cache
            @test cache == square / a
        end
        # A vector left operand has a scalar solution, which passes through.
        @test apply!!(Float64[], \, [1.0, 2.0], [3.0, 4.0]) ≈ [1.0, 2.0] \ [3.0, 4.0]
        flat = zeros(4); cache = view(flat, 2:3)
        @test apply!!(cache, \, tall, ones(3)) === cache
        @test cache ≈ tall \ ones(3)
        wrong = fill(-999.0, 4)
        @test_throws DimensionMismatch apply!!(wrong, \, tall, ones(3))
        @test wrong == fill(-999.0, 4)
        @test_throws DimensionMismatch apply!!(zeros(3, 3), /, ones(2, 3), wide)
    end
end

@testitem "MutatingFunctions multi-dim gather" begin
    using MutatingFunctions, Test
    using LinearAlgebra
    using Random
    using Statistics: quantile

        @testset "multi-dim gather (getindex A[i, idx]) fills cache in place" begin
            # scalar row index + vector column index — the `b[k, group]` per-row
            # gather that dominates a grouped hierarchical model. Cover the three
            # PPL source types: dense Matrix, ReshapedArray (reshaped pool vector),
            # SubArray view.
            Mat  = reshape(collect(1.0:30.0), 3, 10)
            Resh = reshape(1.0:30.0, 3, 10)                  # Base.ReshapedArray
            Sub  = @view Mat[:, 2:9]                          # SubArray, 3 x 8
            idx  = [3, 1, 5, 2, 4]
            c = Float64[]
            @test apply!!(c, getindex, Mat, 2, idx) === c && c == Mat[2, idx]
            @test apply!!(c, getindex, Resh, 3, idx) === c && c == Resh[3, idx]
            sidx = [1, 4, 2, 8]
            @test apply!!(c, getindex, Sub, 2, sidx) === c && c == Sub[2, sidx]
            # range column index sizes the cache correctly
            @test apply!!(c, getindex, Mat, 1, 2:5) === c && c == Mat[1, 2:5]
            # boolean column mask: output length is count(mask), sized from size(A, 2)
            mask = falses(size(Mat, 2)); mask[[1, 5, 10]] .= true
            @test apply!!(c, getindex, Mat, 3, mask) === c && c == Mat[3, mask]
            @test apply!!(c, getindex, Resh, 2, mask) === c && c == Resh[2, mask]
            # a wrong-length column mask is a DimensionMismatch (checked vs size(A, 2))
            @test_throws DimensionMismatch apply!!(c, getindex, Mat, 1, falses(size(Mat, 2) - 1))
            # an already-sized view destination fills in place (no resize! on a SubArray)
            flat = zeros(20)
            cv = @view flat[1:5]
            @test apply!!(cv, getindex, Mat, 2, idx) === cv && cv == Mat[2, idx]
        end
end

@testitem "MutatingFunctions sized-view destinations" begin
    using MutatingFunctions, Test
    using LinearAlgebra
    using Random
    using Statistics: quantile

        @testset "already-sized view destination fills in place (no resize!)" begin
            # A `SubArray`/`@view` has no `resize!` method, so every resize-to-fit
            # form used to throw `MethodError: resize!(::SubArray, ::Int)` even when
            # the view was ALREADY the right length. It must now fill in place — the
            # load-bearing case is a single flat backing array handing out contiguous
            # views as pooled buffers (one Enzyme shadow array instead of N).
            flat = zeros(20)
            v(lo, hi) = @view flat[lo:hi]   # a correctly-sized view into the backing array

            # generic fallback (unregistered f returning a Vector)
            myf(x) = x .+ 1
            c = v(1, 3); @test apply!!(c, myf, [1.0, 2.0, 3.0]) === c && c == [2.0, 3.0, 4.0]

            # zeros / ones / fill
            c = v(1, 3); @test apply!!(c, zeros, 3) === c && c == zeros(3)
            c = v(1, 2); @test apply!!(c, ones, 2) === c && c == ones(2)
            c = v(1, 4); @test apply!!(c, fill, 7.0, 4) === c && c == fill(7.0, 4)

            # map
            c = v(1, 3); @test apply!!(c, map, x -> 2x, [1.0, 2.0, 3.0]) === c && c == [2.0, 4.0, 6.0]

            # sort / reverse
            c = v(1, 3); @test apply!!(c, sort, [3.0, 1.0, 2.0]) === c && c == [1.0, 2.0, 3.0]
            c = v(1, 3); @test apply!!(c, reverse, [1.0, 2.0, 3.0]) === c && c == [3.0, 2.0, 1.0]

            # cumsum / cumprod / accumulate
            c = v(1, 3); @test apply!!(c, cumsum, [1.0, 2.0, 3.0]) === c && c == [1.0, 3.0, 6.0]
            c = v(1, 3); @test apply!!(c, cumprod, [1.0, 2.0, 3.0]) === c && c == [1.0, 2.0, 6.0]
            c = v(1, 3); @test apply!!(c, accumulate, +, [1.0, 2.0, 3.0]) === c && c == [1.0, 3.0, 6.0]

            # collect / copy
            c = v(1, 3); @test apply!!(c, collect, 1.0:3.0) === c && c == [1.0, 2.0, 3.0]
            c = v(1, 2); @test apply!!(c, copy, [4.0, 5.0]) === c && c == [4.0, 5.0]

            # broadcast (Vector and N-D views)
            c = v(1, 3); @test apply!!(c, broadcast, +, [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) === c &&
                  c == [5.0, 7.0, 9.0]
            M = zeros(4, 4); cm = @view M[1:2, 1:2]
            @test apply!!(cm, broadcast, +, [1.0 2.0; 3.0 4.0], [10.0 20.0; 30.0 40.0]) === cm &&
                  cm == [11.0 22.0; 33.0 44.0]

            # getindex gather (integer + boolean mask), the snag's second repro
            A = [10.0, 20.0, 30.0, 40.0]
            c = v(1, 3); @test apply!!(c, getindex, A, [2, 4, 1]) === c && c == [20.0, 40.0, 10.0]
            c = v(1, 2); @test apply!!(c, getindex, A, Bool[1, 0, 1, 0]) === c && c == [10.0, 30.0]

            # rand / randn / quantile — the last resize-to-fit forms; a sized view
            # destination must fill in place, not throw resize!(::SubArray, ::Int)
            c = v(1, 5); @test apply!!(c, rand, 5) === c && length(c) == 5 && all(0 .<= c .<= 1)
            c = v(1, 3); @test apply!!(c, randn, 3) === c && length(c) == 3
            c = v(1, 3); p = [0.25, 0.5, 0.75]
            @test apply!!(c, quantile, collect(1.0:4.0), p) === c && c == quantile(1.0:4.0, p)
        end
end

@testitem "MutatingFunctions forwarding methods specialize" begin
    using MutatingFunctions, Test
    include("arithmetic_cases.jl")

    # The signature Julia compiles a call with these argument types into (the
    # method instance a call that is not inlined runs), next to the call's own
    # concrete signature. `kw=true` reads the `Core.kwcall` method a call with
    # keywords reaches.
    function compiled_and_called(f, argtypes...; kw=false)
        if kw
            kws = typeof((; s=1))
            m = which(Core.kwcall, Tuple{kws, typeof(f), argtypes...})
            atype = Tuple{typeof(Core.kwcall), kws, typeof(f), argtypes...}
        else
            m = which(f, Tuple{argtypes...})
            atype = Tuple{typeof(f), argtypes...}
        end
        env = ccall(:jl_type_intersection_with_env, Any, (Any, Any), atype, m.sig)[2]
        (Core.Compiler.get_compileable_sig(m, atype, env), atype)
    end
    specialized(f, argtypes...; kwargs...) = ==(compiled_and_called(f, argtypes...; kwargs...)...)

    struct Step end            # a callable struct, like a ReactiveKernels step
    (::Step)(xs...; kwargs...) = first(xs)
    # Callees without a splat of their own, which Julia could inline into
    # `apply!!`. `Wide` reads its last argument, `PickConvert` a function and a type.
    struct Wide end
    @generated (::Wide)(args::Vararg{Any,N}) where {N} = :(getfield(args, N) .+ N)
    @generated Core.kwcall(kws::NamedTuple, ::Wide, args::Vararg{Any,N}) where {N} =
        :(getfield(args, N) .* kws.s)
    struct PickConvert end
    (::PickConvert)(args::Vararg{Any,N}) where {N} =
        convert(getfield(args, 4), getfield(args, 2)(getfield(args, 5), 1.0))
    V, I, M = Vector{Float64}, Vector{Int}, Matrix{Float64}
    forward(f, args...; kwargs...) = f(args...; kwargs...)   # the 0.1.0 spelling

    forward_n(f::F, args::Vararg{Any,N}) where {F,N} = f(args...)
    @testset "control: an ordinary forwarder is compiled for widened types" begin
        @test !specialized(forward, Step, V, I; kw=true)       # … Vector{Float64}, Vararg{Any}
        @test !specialized(forward, typeof(sum), V)            # f compiled as ::Function
        # `Vararg{Any,N}` alone still compiles a function or type argument as
        # `::Function` / `::Type`: the reason the forwarding methods are generated
        @test !specialized(forward_n, Step, typeof(+), V)
        @test !specialized(forward_n, Step, Type{Float64}, Int)
    end

    # array arguments, and arguments that are themselves functions or types
    arrays(n) = ntuple(k -> isodd(k) ? V : I, n)
    mixed(n) = ntuple(k -> (V, typeof(+), I, Type{Float64}, Float64, typeof(sin), Step, M)[mod1(k, 8)], n)
    @testset "apply!!(nothing | cache, f, args...), with and without keywords" begin
        for C in (Nothing, V), F in (Step, typeof(sum)),
                args in (arrays.(0:10)..., mixed.(1:12)..., arrays(40), mixed(40))
            @test specialized(apply!!, C, F, args...)
            @test specialized(apply!!, C, F, args...; kw=true)
        end
    end

    # Julia only expands a splat of up to 32 values; a longer one stays a
    # `Core._apply_iterate` call, dispatched at run time (snag
    # `generic-apply-di-8a442da6`). Before optimization every splat is such a
    # call, so checking that body too does not depend on Julia's limit.
    @testset "no run-time splat at any number of arguments" begin
        apply_iterate = (Core._apply_iterate, GlobalRef(Core, :_apply_iterate))
        issplat(x) = x isa Expr && (x.head === :(=) ? issplat(x.args[2]) :
                                    x.head === :call && x.args[1] in apply_iterate)
        splats(f, argtypes...; optimize=true) =
            count(issplat, only(code_typed(f, argtypes; optimize)).first.code)
        wide, kws = Wide(), typeof((; s=2.0))
        @test splats(forward_n, Wide, arrays(33)...; optimize=false) == 1   # control
        for n in (1, 32, 33, 40, 100), C in (Nothing, V, M), optimize in (false, true)
            @test splats(apply!!, C, Wide, arrays(n)...; optimize) == 0
            @test splats(Core.kwcall, kws, typeof(apply!!), C, Wide, arrays(n)...; optimize) == 0
            @test splats(apply_fixed!!, C, Wide, arrays(n)...; optimize) == 0
            @test splats(Core.kwcall, kws, typeof(apply_fixed!!), C, Wide, arrays(n)...; optimize) == 0
        end
        for n in (1, 32, 33, 40, 100)
            args = ntuple(i -> [Float64(i)], n)
            c = zeros(1)
            @test apply!!(nothing, wide, args...) == [2.0n]
            @test apply!!(c, wide, args...) === c && c == [2.0n]
            @test apply!!(nothing, wide, args...; s=3) == [3.0n]
            @test apply!!(c, wide, args...; s=3) === c && c == [3.0n]
            @test apply_fixed!!(c, wide, args...) === c && c == [2.0n]
            @test apply_fixed!!(c, wide, args...; s=3) === c && c == [3.0n]
            @test all(i -> args[i] == [Float64(i)], 1:n)
        end
        # Function- and type-valued arguments keep their exact types too.
        for C in (Nothing, V)
            @test last(only(code_typed(apply!!, (C, PickConvert, mixed(40)...)))) === Float64
            @test last(only(code_typed(apply_fixed!!, (C, PickConvert, mixed(40)...)))) === Float64
        end
    end

    # ReactiveKernels keeps a cache slot for a step only when `apply!!` selects a
    # registered form for its types, which it tells from the copy fallback by
    # method identity: `which(apply!!, Tuple{T, typeof(op), argtypes...})` is or
    # is not `which(apply!!, Tuple{Any,Any,Vararg{Any}})`. 0.1.1's one method per
    # arity broke that for 1-8 arguments, and its non-allocating AD preparation
    # threw (snag `apply-0-1-1-nona-d289b9ca`).
    @testset "every unregistered call resolves to the one generic method" begin
        generic = which(apply!!, Tuple{Any,Any,Vararg{Any}})
        nothing_form = which(apply!!, Tuple{Nothing,Any,Vararg{Any}})
        @test generic !== nothing_form
        bc = typeof(Base.broadcasted(+, zeros(2), zeros(2)))
        sub = typeof(view(zeros(3), [1, 2]))
        for C in (V, M, Float64, bc, sub, Any), F in (Step, typeof(sum), typeof(Base.broadcasted), typeof(view)),
                args in (arrays.(0:10)..., mixed.(1:12)..., arrays(40), mixed(40))
            @test which(apply!!, Tuple{C, F, args...}) === generic
            @test which(apply!!, Tuple{Nothing, F, args...}) === nothing_form
        end
        # and a registered form is not it
        @test which(apply!!, Tuple{V, typeof(zeros), Int}) !== generic
        @test which(apply!!, Tuple{V, typeof(broadcast), typeof(+), V, V}) !== generic
    end

    @testset "registered forms still win over the forwarding methods" begin
        # Dense arithmetic shares type/rank parameters between every operand;
        # use concrete signatures rather than the independent bounds below.
        arithmetic_forms = Set{Method}()
        for (op, n) in arithmetic_calls
            signature = (V, typeof(op), ntuple(_ -> V, n)...)
            m = which(apply!!, Tuple{signature...})
            @test m !== which(apply!!, Tuple{Any,Any,Vararg{Any}})
            @test specialized(apply!!, signature...)
            push!(arithmetic_forms, m)
        end
        @test length(arithmetic_forms) == 2
        # A representative call for each registered form (type variables at their
        # bound, `Any` as `Float64`, varargs expanded to 1-3 arguments) must still
        # dispatch to that form, not to a forwarding method.
        bound(t) = t isa TypeVar ? (t.ub === Any ? Float64 : t.ub) : t
        nforms = 0
        for m in methods(apply!!)
            m.module === MutatingFunctions || continue
            m in arithmetic_forms && continue
            ps = collect(Base.unwrap_unionall(m.sig).parameters)[2:end]
            ps[2] isa TypeVar && continue                      # a forwarding method
            nforms += 1
            fixed = [bound(p) for p in ps if !(p isa Core.TypeofVararg)]
            va = filter(p -> p isa Core.TypeofVararg, ps)
            for extra in (isempty(va) ? (0:0) : (1:3))
                @test which(apply!!, Tuple{fixed..., fill(Float64, extra)...}) === m
            end
        end
        @test nforms >= 20
        # The keyword forms (`sort`, `cumsum`, …) also win over the generic
        # `Core.kwcall` method.
        kws = typeof((; rev=true))
        generic_kw = which(Core.kwcall, Tuple{kws, typeof(apply!!), Any, Any, Vararg{Any}})
        @test which(Core.kwcall, Tuple{kws, typeof(apply!!), V, typeof(sort), V}) !== generic_kw
        @test which(Core.kwcall, Tuple{kws, typeof(apply!!), V, typeof(cumsum), V}) !== generic_kw
    end

    @testset "the generated methods compute what the 0.1.0 methods did" begin
        @test apply!!(nothing, broadcast, +, 1.0, [1.0, 2.0]) == [2.0, 3.0]
        @test apply!!(nothing, convert, Float64, 3) === 3.0
        @test apply!!(nothing, map, sin, [0.0]) == [0.0]
        @test apply!!(nothing, (xs...) -> sum(xs), 1:9...) == 45
        @test apply!!(nothing, () -> 7) == 7
        @test apply!!(nothing, (x; s=1) -> s * x, 2; s=3) == 6
        @test apply!!(nothing, (x; s=1) -> s * x, 2) == 2
        c = Float64[]
        @test apply!!(c, broadcast, +, 1.0, [1.0, 2.0]) === c && c == [2.0, 3.0]
        @test apply!!(c, (xs...) -> collect(Float64, xs), 8, 9) === c && c == [8.0, 9.0]
        @test apply!!(c, (xs...) -> collect(Float64, xs), 1:9...) == 1.0:9.0 && c == [8.0, 9.0]
        @test apply!!(c, (x; s=1) -> s .* x, [1.0, 2.0]; s=3) === c && c == [3.0, 6.0]
        @test apply!!(c, sort, [3.0, 1.0, 2.0]; rev=true) === c && c == [3.0, 2.0, 1.0]
        @test apply!!(c, sum, [1.0, 2.0]) === 3.0                  # scalar passthrough
        @test apply!!(c, sum, [1.0 2.0; 3.0 4.0]; dims=1) == [4.0 6.0]   # shape mismatch passthrough
        @test_throws MethodError apply!!(c, zeros, 3; nonsense=1)
    end

    @testset "registered forms that forward a function" begin
        for n in 1:7
            @test specialized(apply!!, V, typeof(broadcast), typeof(+), ntuple(_ -> V, n)...)
            @test specialized(apply!!, M, typeof(broadcast), typeof(+), ntuple(_ -> M, n)...)
            @test specialized(apply!!, V, typeof(map), typeof(+), ntuple(_ -> V, n)...)
        end
        @test specialized(apply!!, V, typeof(accumulate), typeof(+), V)
        @test specialized(apply!!, V, typeof(accumulate), typeof(+), V; kw=true)
    end

    @testset "apply_fixed!! specializes at any number of arguments" begin
        for C in (Nothing, V, M), F in (Step, typeof(sum)), args in (arrays.(0:10)..., mixed.(1:12)..., mixed(40))
            @test specialized(apply_fixed!!, C, F, args...)
            @test specialized(apply_fixed!!, C, F, args...; kw=true)
        end
        many = ntuple(Float64, 40)
        @test (@inferred apply_fixed!!(zeros(1), (xs...) -> [sum(xs)], many...)) == [820.0]
    end

    @test isempty(Test.detect_ambiguities(MutatingFunctions))
end
