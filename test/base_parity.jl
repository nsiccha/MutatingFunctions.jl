# Every registered form against the ordinary call, for the inputs a cache left
# over from another call can meet: other shapes, shared memory, wrong sizes.

@testitem "Vector forms leave inputs that are not vectors to Base" begin
    using MutatingFunctions, Test
    using Statistics: quantile

    generic = which(apply!!, Tuple{Any,Any,Vararg{Any}})
    A = [3.0 1.0; 2.0 4.0]
    odd = (x for x in 1:3 if x != 2)
    calls = [(reverse, (A,), (;)), (reverse, (A,), (; dims=1)), (reverse, ((3.0, 1.0),), (;)),
             (sort, (A,), (; dims=1)), (sort, (A,), (;)),
             (sortperm, (A,), (; dims=1)), (sortperm, (A,), (;)),
             (cumsum, (A,), (; dims=1)), (cumsum, (A,), (;)), (cumsum, ((1.0, 2.0),), (;)), (cumsum, (odd,), (;)),
             (cumprod, (A,), (; dims=2)), (cumprod, ((1.0, 2.0),), (;)),
             (accumulate, (+, A), (;)), (accumulate, (+, A), (; dims=1)), (accumulate, (+, (1.0, 2.0)), (;)),
             (accumulate, (+, odd), (;)),
             (getindex, ((1.0, 2.0, 3.0), [3, 1]), (;)), (getindex, (Dict([1, 2] => 5.0), [1, 2]), (;))]
    for (f, args, kws) in calls, g in (apply!!, apply_fixed!!), len in (0, 2, 4)
        c = fill(-7.0, len)
        expected = try f(args...; kws...) catch e; typeof(e) end
        if expected isa DataType
            @test_throws expected g(c, f, args...; kws...)
        else
            got = g(c, f, args...; kws...)
            @test got == expected && (got isa AbstractArray ? size(got) == size(expected) : typeof(got) === typeof(expected))
        end
        @test length(c) == len
        # ReactiveKernels keeps no buffer for a call that a form cannot fill.
        @test which(apply!!, Tuple{Vector{Float64},typeof(f),map(typeof, args)...}) === generic
    end
    # A matrix still has vector results for these.
    for g in (apply!!, apply_fixed!!)
        c = zeros(2)
        @test g(c, getindex, A, [3, 2]) === c && c == [1.0, 2.0]
        @test g(c, quantile, A, [0.5, 0.1]) === c && c == quantile(A, [0.5, 0.1])
    end
end

@testitem "The cache can share memory with any input" begin
    using MutatingFunctions, Test, LinearAlgebra
    using Statistics: quantile

    data() = [30.0, 10.0, 20.0, 40.0]
    views = [c -> c, c -> view(c, 3:4), c -> view(c, 4:-1:1), c -> view(c, [4, 4, 1, 1, 2, 2])]
    forms = [(sort, a -> (a,)), (sortperm, a -> (a,)), (reverse, a -> (a,)), (collect, a -> (a,)), (copy, a -> (a,)),
             (cumsum, a -> (a,)), (cumprod, a -> (a,)), (accumulate, a -> (max, a)),
             (quantile, a -> (a, [0.5])), (quantile, a -> (a, [0.1, 0.5, 0.2, 0.9])),
             (map, a -> (-, a)), (broadcast, a -> (-, a))]
    for (f, args) in forms, g in (apply!!, apply_fixed!!)
        for v in views
            expected = f(args(v(data()))...)
            c = data()
            got = g(c, f, args(v(c))...)
            @test got == expected
            @test g === apply!! || length(expected) == 4 ? got === c : c == data()
        end
        # Neighbouring views of one buffer, the source in front of and behind the cache.
        for (from, to) in ((1:4, 2:5), (2:5, 1:4))
            a = [data(); 5.0]
            expected = f(args(view(a, from))...)
            length(expected) == 4 || continue
            dst = view(a, to)
            @test g(dst, f, args(view(a, from))...) === dst && dst == expected
        end
    end
    for g in (apply!!, apply_fixed!!)
        p = [0.1, 0.9]
        @test g(p, quantile, data(), view(p, 2:-1:1)) === p && p == quantile(data(), [0.9, 0.1])
    end

    S, M = [2.0 1.0; 1.0 3.0], [3.0 1.0; 2.0 4.0]
    x() = [1.0, 2.0]
    products = [
        ("S * x into x", () -> (c = x(); (c, *, S, c))), ("Symmetric * x into x", () -> (c = x(); (c, *, Symmetric(S), c))),
        ("M * S into M", () -> (c = copy(M); (c, *, c, S))), ("S * M into M", () -> (c = copy(M); (c, *, S, c))),
        ("M' * M into M", () -> (c = copy(M); (c, *, c', c))), ("2 * x into x", () -> (c = x(); (c, *, 2.0, c))),
        ("M * 2 into M", () -> (c = copy(M); (c, *, c, 2.0))),
        ("reversed x * 2 into x", () -> (c = x(); (c, *, view(c, 2:-1:1), 2.0))),
        ("S \\ x into x", () -> (c = x(); (c, \, S, c))), ("S \\ M into S", () -> (c = copy(S); (c, \, c, M))),
        ("S \\ M into M", () -> (c = copy(M); (c, \, S, c))), ("M / S into M", () -> (c = copy(M); (c, /, c, S))),
        ("M / S into S", () -> (c = copy(S); (c, /, M, c))),
        ("lu!(c) \\ M into c", () -> (c = copy(S); (c, \, lu!(c), M))),
        ("M / lu!(c) into c", () -> (c = copy(S); (c, /, M, lu!(c)))),
        ("L \\ x into x", () -> (c = x(); (c, \, LowerTriangular(S), c))),
        ("L \\ reversed x into x", () -> (c = x(); (c, \, LowerTriangular(S), view(c, 2:-1:1)))),
        ("L \\ M into L", () -> (c = copy(S); (c, \, LowerTriangular(c), M))),
        ("L' \\ M into L", () -> (c = copy(S); (c, \, LowerTriangular(c)', M))),
        ("M / U into M", () -> (c = copy(M); (c, /, c, UpperTriangular(S)))),
        ("M / U into U", () -> (c = copy(S); (c, /, M, UpperTriangular(c)))),
        ("D \\ x into D", () -> (c = x(); (c, \, Diagonal(c), [3.0, 5.0])))]
    @testset "$name" for (name, call) in products, g in (apply!!, apply_fixed!!)
        _, op, A, B = call()
        expected = op(A, B)
        c, op, A, B = call()
        @test g(c, op, A, B) === c && c ≈ expected
    end

    struct EagerDiagonal end
    Base.Broadcast.broadcasted(::EagerDiagonal, c::Matrix) = Diagonal(view(c, :, 1))

    @testset "a wrapper hides the destination" for g in (apply!!, apply_fixed!!)
        # An integer cache also exercises the in-place sortperm path.
        for f in (copy, collect, reverse, sort, sortperm, cumsum)
            c = [30, 10, 20, 40]
            d = Diagonal(c)
            source = view(d, reverse(diagind(d)))
            expected = f(source)
            @test g(c, f, source) === c && c == expected
        end

        # Use the same input on either side of the product. A diagonal entry
        # can be read again after writing the first column of the result.
        for wrap in (LowerTriangular, UpperTriangular, Symmetric, Hermitian,
                     c -> Diagonal(view(c, :, 1)), c -> view(Symmetric(c), :, :)),
            left in (true, false)
            c = copy(M)
            A, B = left ? (wrap(c), S) : (S, wrap(c))
            expected = A * B
            @test g(c, *, A, B) === c && c ≈ expected
        end
        c = copy(M)
        row = view(c, 1, :)
        expected = Symmetric(c)[1, [2, 1]]
        @test g(row, getindex, Symmetric(c), 1, [2, 1]) === row && row == expected

        c = copy(M)
        d = Diagonal(view(c, :, 1))
        expected = broadcast(+, d, S)
        @test g(c, broadcast, +, d, S) === c && c == expected
        c = copy(M)
        expected = copy(broadcast(EagerDiagonal(), c))
        @test g(c, broadcast, EagerDiagonal(), c) === c && c == expected

        for op in (\, /)
            c = copy(M)
            rhs = Symmetric(view(c, 2:-1:1, :))
            A, B = op === (\) ? (lu(S), rhs) : (rhs, lu(S))
            expected = op(A, B)
            @test g(c, op, A, B) === c && c ≈ expected
        end
    end

    bytes(g::G, c, f::F, args::Vararg{Any,N}) where {G,F,N} = @allocated g(c, f, args...)
    for g in (apply!!, apply_fixed!!)
        c = [1.0, 0.5]
        for args in ((*, 2.0, c), (*, c, 0.5), (cumsum, c), (cumprod, c), (accumulate, max, c),
                     (*, S, x()), (*, Diagonal(view(S, :, 1)), x()), (*, Symmetric(S), x()))
            bytes(g, c, args...)
            @test bytes(g, c, args...) == 0
        end
    end
end

@testitem "sortperm sorts positions in the cache" begin
    using MutatingFunctions, Test
    using Random: Xoshiro

    bytes(g::G, c, A; kws...) where {G} = @allocated g(c, sortperm, A; kws...)
    rng = Xoshiro(1)
    # Ties, signed zeros and NaN, on both sides of every length where Base changes
    # its algorithm. `sortperm` keeps equal elements in order.
    inputs(n) = (randn(rng, n), randn(rng, Float32, n), rand(rng, [-0.0, 0.0, NaN, -NaN, 1.0, -1.0, Inf], n),
                 float.(rand(rng, 1:3, n)), collect(1.0:n), collect(float(n):-1:1), view(randn(rng, 2n), 1:2:2n),
                 rand(rng, 1:3, n), rand(rng, Int, n), string.(rand(rng, 1:9, n)), rand(rng, [missing, 1.0, 2.0], n), 1:n)
    for n in (0, 1, 2, 10, 11, 21, 50, 1000), A in inputs(n), g in (apply!!, apply_fixed!!)
        before = copy(A)
        c = fill(-7, n)
        @test g(c, sortperm, A) === c && c == sortperm(A)
        if nonmissingtype(eltype(A)) <: Real
            for kws in ((; rev=true), (; by=abs), (; rev=true, by=abs), (; lt=(x, y) -> isless(y, x)),
                        (; order=Base.Order.Reverse), (; alg=Base.Sort.DEFAULT_UNSTABLE))
                @test g(c, sortperm, A; kws...) === c && c == sortperm(A; kws...)
            end
        end
        @test isequal(A, before)
        if A isa AbstractVector{<:AbstractFloat}
            bytes(g, c, A); bytes(g, c, A; rev=true, by=abs)
            @test bytes(g, c, A) == 0
            @test bytes(g, c, A; rev=true, by=abs) == 0
        end
    end

    # Other caches: too short, too long, and other element types.
    A = [3.0, 1.0, 2.0]
    for T in (Int, Int32, UInt8, Float64), len in (0, 3, 5)
        c = fill(T(7), len)
        @test apply!!(c, sortperm, A) === c && c == [2, 3, 1]
        c = fill(T(7), len)
        got = apply_fixed!!(c, sortperm, A)
        @test got isa Vector{T} && got == [2, 3, 1] && (got === c) == (len == 3)
        @test len == 3 || c == fill(T(7), len)
    end

    # The cache holds the values being sorted.
    for g in (apply!!, apply_fixed!!), rows in (1:4, 4:-1:1)
        c = [30, 10, 20, 40]
        source = view(c, rows)
        expected = sortperm(collect(source))
        @test g(c, sortperm, source) === c && c == expected
    end

    # An order that is not strict must not read outside the vector.
    struct Checked <: AbstractVector{Float64}
        n::Int
    end
    Base.size(a::Checked) = (a.n,)
    Base.getindex(a::Checked, i::Int) = 1 <= i <= a.n ? 0.0 : error("read at $i of $(a.n)")
    for kws in ((; lt=<=), (; order=Base.Order.Lt(<=)))
        @test sort(apply!!(Int[], sortperm, Checked(1000); kws...)) == 1:1000
    end
end

@testitem "Products and solves check the cache and the operands before writing" begin
    using MutatingFunctions, Test, LinearAlgebra

    S, R, v = [2.0 1.0; 1.0 3.0], [1.0 2.0; 3.0 4.0; 5.0 7.0], [1.0, 2.0]
    calls = [(*, 2.0, R), (*, R, 2.0), (*, 2.0, v), (*, S, v), (*, R, S), (*, v, v'), (*, v', S), (*, v, [1.0 2.0]),
             (*, Diagonal(v), S), (\, S, v), (\, S, S), (\, lu(S), v), (\, lu(S), S), (\, R, [1.0, 2.0, 3.0]),
             (\, 2.0, R), (/, R, S), (/, R, lu(S)), (/, R, 2.0), (\, LowerTriangular(S), v),
             (\, UpperTriangular(S)', S), (/, R, UnitUpperTriangular(S)), (\, Diagonal(v), S), (/, R, Diagonal(v))]
    for (op, A, B) in calls
        expected = op(A, B)
        dims, n = size(expected), length(expected)
        for wrong in ((n,), (1, n), (n, 1), reverse(dims), dims .+ 1, (3,), (1,))
            wrong == dims && continue
            c = fill(-7.0, wrong)
            @test_throws DimensionMismatch apply!!(c, op, A, B)
            @test apply_fixed!!(c, op, A, B) ≈ expected
            @test all(==(-7.0), c)
        end
        for g in (apply!!, apply_fixed!!)
            c = fill(-7.0, dims)
            got = g(c, op, A, B)
            @test got ≈ expected && size(got) == dims
        end
        c = fill(-7.0, dims)
        @test apply!!(c, op, A, B) === c
    end
    # A scalar multiple or quotient of a dense array needs no other storage.
    scaled_bytes(g::G, c, op::F, a, b) where {G,F} = @allocated g(c, op, a, b)
    for g in (apply!!, apply_fixed!!), A in (R, R[:, 1], view(R, 1:2, :), collect(R')', reshape(view(R, :), 2, 3))
        for (op, a, b) in ((*, 2.0, A), (*, A, 2.0), (/, A, 2.0), (\, 2.0, A), (*, 2.0I, A), (\, 2.0I, A))
            c = fill(-7.0, size(A))
            scaled_bytes(g, c, op, a, b)
            @test scaled_bytes(g, c, op, a, b) == 0
            @test (@inferred g(c, op, a, b)) === c && c == op(a, b)
        end
        # The cache can be the operand, or share other elements with it.
        c = collect(A)
        @test scaled_bytes(g, c, /, c, 2.0) == 0 && c == A / 2.0
        c = collect(1.0:4.0)
        @test g(view(c, 2:4), /, view(c, 1:3), 2.0) == [0.5, 1.0, 1.5]
    end
    # Julia has no `mul!` for these.
    column = fill(-7.0, 2, 1)
    @test apply!!(column, *, v, 2.0I) === column && column == v * 2.0I
    @test apply!!(column, *, 2I, 3I) === 6I
    # A scalar result comes back as it is, whatever the cache.
    for g in (apply!!, apply_fixed!!), c in ([-7.0], [-7.0;;], fill(-7.0, 3))
        for (op, A, B) in ((*, v', v), (\, v, v), (*, 2.0, 3.0), (/, 3.0, 2.0))
            @test g(c, op, A, B) === op(A, B)
        end
        @test all(==(-7.0), c)
    end
    # Operands that do not fit each other, with a cache that would fit the result:
    # the missing rows must not come from the cache.
    for g in (apply!!, apply_fixed!!), (op, A, B, dims) in (
            (\, S, [1.0], (2,)), (\, S, ones(3), (2,)), (\, S, ones(1, 2), (2, 2)), (\, lu(S), [1.0], (2,)),
            (/, ones(3, 1), S, (3, 2)), (*, S, ones(3), (2,)), (\, LowerTriangular(S), [1.0], (2,)),
            (/, ones(3, 1), LowerTriangular(S), (3, 2)), (\, Diagonal(v), ones(3), (2,)))
        c = fill(-7.0, dims)
        @test_throws DimensionMismatch op(A, B)
        @test_throws DimensionMismatch g(c, op, A, B)
        @test all(==(-7.0), c)
    end
end

@testitem "A solve is as accurate as Julia's" begin
    using MutatingFunctions, Test, LinearAlgebra

    # `lu` exchanges rows of this triangle and loses 13 digits.
    e = [i == j ? 0.1 : sin(i + 2j) for i in 1:20, j in 1:20]
    z, Z = [cos(3i) for i in 1:20], [cos(3i + j) for i in 1:20, j in 1:3]
    L, U = LowerTriangular(e), UpperTriangular(e)
    in_place = (L, U, L', transpose(U), LowerTriangular(e'), UnitLowerTriangular(e), UnitUpperTriangular(e),
                LowerTriangular(view(e, 1:20, 1:20)), Diagonal(e[:, 1]), lu(e))
    others = (Matrix(L), Matrix(U), Matrix(L)', Matrix(Diagonal(e)), e, e', Symmetric(e), Bidiagonal(e, :L),
              Tridiagonal(e), LowerTriangular(Symmetric(e)), UpperHessenberg(e))
    bytes(g::G, c, op::F, A, B) where {G,F} = @allocated g(c, op, A, B)
    for A in (in_place..., others...), g in (apply!!, apply_fixed!!)
        for (op, args) in ((\, (A, z)), (\, (A, Z)), (/, (Z', A)), (/, (copy(Z'), A)))
            expected = op(args...)
            c = fill(-7.0, size(expected))
            @test g(c, op, args...) === c
            @test isapprox(c, expected; rtol=1e-10)
        end
        any(a -> a === A, in_place) || continue
        for (c, op, args) in ((similar(z), \, (A, z)), (similar(Z), \, (A, Z)), (zeros(3, 20), /, (copy(Z'), A)))
            bytes(g, c, op, args...)
            @test bytes(g, c, op, args...) == 0
        end
    end

    # A cache of another element type gets the ordinary result, converted.
    for A in (L, Matrix(L), e, lu(e))
        @test apply!!(zeros(Float32, 20), \, A, z) == Float32.(A \ z)
        @test apply!!(zeros(Float32, 3, 20), /, copy(Z'), A) ≈ Float32.(Z' / A)
        @test apply!!(zeros(ComplexF64, 20), \, A, z) ≈ A \ z
    end
    @test apply!!(zeros(2), \, LowerTriangular([2 9; 1 4]), [2, 9]) == [1.0, 2.0]
    @test apply!!(zeros(BigFloat, 20), \, LowerTriangular(big.(e)), z) ≈ LowerTriangular(big.(e)) \ z

    # A zero on the diagonal: whatever Julia does, an error or an infinite result.
    singular = [1.0 0.0; 1.0 0.0]
    for (op, args) in ((\, (singular, [1.0, 1.0])), (\, (LowerTriangular(singular), [1.0, 1.0])),
                       (/, ([1.0 2.0], singular)), (/, ([1.0 2.0], LowerTriangular(singular))),
                       (\, (Diagonal([1.0, 0.0]), [1.0, 1.0])), (/, ([1.0 2.0], Diagonal([1.0, 0.0]))))
        expected = try op(args...) catch err; typeof(err) end
        c = op === (\) ? zeros(2) : zeros(1, 2)
        if expected isa DataType
            @test_throws expected apply!!(c, op, args...)
        else
            @test isequal(apply!!(c, op, args...), expected)
        end
    end
end

@testitem "A cache that is resized for a copy keeps a source that overlaps it" begin
    using MutatingFunctions: apply!!

    # Shrinking to the source, growing to one that repeats elements, and equal lengths.
    for f in (sort, sortperm, reverse, copy, collect),
            rows in (1:2, 2:3, 3:-1:1, [2, 2, 1, 3, 3, 1, 2], Int[])
        cache = [3.0, 1.0, 2.0, 9.0]
        source = view(cache, rows)
        expected = f(collect(source))
        @test apply!!(cache, f, source) === cache
        @test cache == expected
    end
end

@testitem "Symmetric and Hermitian caches scale and divide in place" begin
    using MutatingFunctions, Test, LinearAlgebra

    bytes(g::G, c, op::F, a, b) where {G,F} = @allocated g(c, op, a, b)
    M = [4.0 9.0 1.0; 0.5 3.0 2.0; 0.2 0.7 5.0]
    MC = [4.0+1.0im 9.0+2.0im 1.0-1.0im; 0.5-2.0im 3.0+3.0im 2.0+0.5im; 0.2+1.0im 0.7-0.5im 5.0-2.0im]
    p = collect(1.0:16.0)

    # Matching wrapper, triangle, element type and dense/strided backing fill the cache in place.
    for uplo in (:U, :L), g in (apply!!, apply_fixed!!)
        for A in (
            Symmetric(copy(M), uplo),
            Symmetric(copy(MC), uplo),
            Symmetric(view(copy(M), 1:2, 1:2), uplo),
            Symmetric(view(copy(M), [3, 1], [3, 1]), uplo),
            Symmetric(reshape(view(p, 2:5), 2, 2), uplo),
            Symmetric(reshape(view(p, 1:2:8), 2, 2), uplo),
            Symmetric(copy(M)', uplo),
            Symmetric(transpose(copy(M)), uplo),
            Symmetric(zeros(0, 0), uplo),
            Symmetric(fill(3.0, 1, 1), uplo),
            Hermitian(copy(M), uplo),
            Hermitian(copy(MC), uplo),
            Hermitian(view(copy(MC), 1:2, 1:2), uplo),
            Hermitian(copy(MC)', uplo),
            Hermitian(zeros(ComplexF64, 0, 0), uplo),
            Hermitian(fill(3.0 + 1.0im, 1, 1), uplo),
        )
            scalars = A isa Symmetric ? (2.0, 2, 2.0 * I, 1.0 + 2.0im, (1.0 + 2.0im) * I) : (2.0, 2, 2.0 * I)
            for s in scalars, (op, args) in ((*, (s, A)), (*, (A, s)), (/, (A, s)))
                expected = op(args...)
                buf = deepcopy(expected)
                fill!(parent(buf), -777.0)
                got = @inferred g(buf, op, args...)
                @test got === buf && got == expected && typeof(got) === typeof(expected) && got.uplo == expected.uplo
                bytes(g, buf, op, args...)
                @test bytes(g, buf, op, args...) == 0
            end
        end
    end

    # The unreferenced triangle is never read or overwritten, and Hermitian diagonals use only the real part.
    B_undef = Matrix{BigFloat}(undef, 2, 2)
    B_undef[1, 1], B_undef[1, 2], B_undef[2, 2] = BigFloat(4), BigFloat(9), BigFloat(3)
    B_buf = Matrix{BigFloat}(undef, 2, 2)
    S_undef_buf = Symmetric(B_buf, :U)
    @test apply!!(S_undef_buf, *, 2.0, Symmetric(B_undef, :U)) === S_undef_buf
    @test S_undef_buf == [BigFloat(8) BigFloat(18); BigFloat(18) BigFloat(6)]
    @test !isassigned(B_buf, 2, 1)

    H_inf = Hermitian([4.0 + Inf * im 1.0 + 2.0im; 99.0 + NaN * im 3.0 + NaN * im], :U)
    for s in (2.0, -2.0, 0.0, -0.0, Inf, -Inf, NaN), (op, args) in ((*, (s, H_inf)), (*, (H_inf, s)), (/, (H_inf, s)))
        expected = op(args...)
        buf = Hermitian(fill(-9.0 + 5.0im, 2, 2), :U)
        got = apply!!(buf, op, args...)
        @test got === buf && isequal(got, expected) && isequal(parent(buf)[2, 1], -9.0 + 5.0im)
    end

    # Self-aliasing scales in place with zero allocations; shifted or transposed overlaps stay accurate.
    for uplo in (:U, :L), g in (apply!!, apply_fixed!!)
        S = Symmetric(copy(M), uplo)
        bytes(g, S, *, 2.0, S)
        S = Symmetric(copy(M), uplo)
        expected = 2.0 * S
        @test bytes(g, S, *, 2.0, S) == 0 && S == expected

        H = Hermitian(copy(MC), uplo)
        bytes(g, H, /, H, 2.0)
        H = Hermitian(copy(MC), uplo)
        expectedH = H / 2.0
        @test bytes(g, H, /, H, 2.0) == 0 && H == expectedH

        M4 = reshape(collect(1.0:16.0), 4, 4)
        c_ov = Symmetric(view(M4, 1:2, 1:2), uplo)
        a_ov = Symmetric(view(M4, 2:3, 2:3), uplo)
        expected_ov = 2.0 * a_ov
        @test g(c_ov, *, 2.0, a_ov) === c_ov && c_ov == expected_ov

        M4 = reshape(collect(1.0:16.0), 4, 4)
        c_ov = Symmetric(view(M4, 1:2, 1:2), uplo)
        a_ov = Symmetric(view(M4, 2:3, 2:3), uplo)
        expected_ov = a_ov / 2.0
        @test g(c_ov, /, a_ov, 2.0) === c_ov && c_ov == expected_ov

        M_tr = copy(M)
        c_tr = Symmetric(M_tr, uplo)
        a_tr = Symmetric(M_tr', uplo)
        expected_tr = 2.0 * a_tr
        @test g(c_tr, *, 2.0, a_tr) === c_tr && c_tr == expected_tr
    end

    # Incompatible caches return the ordinary result and leave the cache untouched.
    SU = Symmetric(copy(M), :U)
    HU = Hermitian(copy(MC), :U)
    for g in (apply!!, apply_fixed!!)
        # Opposite triangle
        SL_buf = Symmetric(fill(-9.0, 3, 3), :L)
        for (op, args) in ((*, (2.0, SU)), (*, (SU, 2.0)), (/, (SU, 2.0)), (*, (2.0 * I, SU)), (/, (SU, 2.0 * I)))
            expected = op(args...)
            got = g(SL_buf, op, args...)
            @test got !== SL_buf && got == expected && got.uplo == 'U' && parent(SL_buf) == fill(-9.0, 3, 3)
        end
        HL_buf = Hermitian(fill(-9.0 + 0im, 3, 3), :L)
        for (op, args) in ((*, (2.0, HU)), (*, (HU, 2.0)), (/, (HU, 2.0)))
            expected = op(args...)
            got = g(HL_buf, op, args...)
            @test got !== HL_buf && got == expected && got.uplo == 'U' && parent(HL_buf) == fill(-9.0 + 0im, 3, 3)
        end

        # Complex scalar on Hermitian yields a dense Matrix
        HU_buf = Hermitian(fill(-9.0 + 0im, 3, 3), :U)
        for (op, args) in ((*, (1.0 + 2.0im, HU)), (*, (HU, 1.0 + 2.0im)), (/, (HU, 1.0 + 2.0im)),
                           (*, ((1.0 + 2.0im) * I, HU)), (/, (HU, (1.0 + 2.0im) * I)))
            expected = op(args...)
            got = g(HU_buf, op, args...)
            @test got isa Matrix{ComplexF64} && got == expected && parent(HU_buf) == fill(-9.0 + 0im, 3, 3)
        end

        # Non-matching wrappers, matrix products, solves and element types
        S_buf = Symmetric(fill(-9.0, 3, 3), :U)
        for (op, args) in ((*, (copy(M), copy(M))), (*, (SU, SU)), (*, (2.0, copy(M))), (*, (2.0, HU)),
                           (\, (copy(M), copy(M))), (/, (copy(M), copy(M))), (\, (Diagonal(ones(3)), copy(M))),
                           (/, (copy(M), Diagonal(ones(3)))), (\, (2.0, SU)))
            expected = op(args...)
            got = g(S_buf, op, args...)
            @test got == expected && typeof(got) === typeof(expected) && parent(S_buf) == fill(-9.0, 3, 3)
        end
        S32 = Symmetric(fill(-9.0f0, 3, 3), :U)
        got32 = g(S32, *, 2.0, SU)
        @test got32 isa Symmetric{Float64} && got32 == 2.0 * SU && parent(S32) == fill(-9.0f0, 3, 3)
        got_c = g(S_buf, *, 1.0 + 2.0im, SU)
        @test got_c isa Symmetric{ComplexF64} && got_c == (1.0 + 2.0im) * SU && parent(S_buf) == fill(-9.0, 3, 3)

        # Structured parent preserves Base semantics (Inf * 0.0 stays 0.0 off-diagonal for Diagonal)
        SD = Symmetric(Diagonal([1.0, 2.0]), :U)
        for buf in (Symmetric(fill(-9.0, 2, 2), :U), Symmetric(Diagonal([-9.0, -9.0]), :U))
            before = deepcopy(buf)
            got = g(buf, *, Inf, SD)
            @test isequal(got, Inf * SD) && typeof(got) === typeof(Inf * SD) && parent(buf) == parent(before)
        end

        # Division by zero UniformScaling keeps SingularException
        @test_throws SingularException g(S_buf, /, SU, 0.0 * I)
        @test parent(S_buf) == fill(-9.0, 3, 3)
    end

    # Wrong size: `apply!!` throws DimensionMismatch; `apply_fixed!!` returns the ordinary result.
    S2 = Symmetric(fill(-9.0, 2, 2), :U)
    for (op, args) in ((*, (2.0, SU)), (*, (SU, 2.0)), (/, (SU, 2.0)), (*, (2.0 * I, SU)), (/, (SU, 2.0 * I)))
        @test_throws DimensionMismatch apply!!(S2, op, args...)
        @test parent(S2) == fill(-9.0, 2, 2)
        got = apply_fixed!!(S2, op, args...)
        @test got == op(args...) && got.uplo == 'U' && parent(S2) == fill(-9.0, 2, 2)
    end
end

@testitem "Structured caches hold only results with their own structure" begin
    using MutatingFunctions, Test, LinearAlgebra

    M = [4.0 9.0 1.0; 0.5 3.0 2.0; 0.2 0.7 5.0]
    d, e = [1.0, 2.0, 3.0], [4.0, 5.0]
    # The leading `n × n` part of each kind of matrix, in fresh storage.
    kinds(n) = Any[M[1:n, 1:n], Diagonal(d[1:n]),
        Bidiagonal(d[1:n], e[1:max(n - 1, 0)], :U), Bidiagonal(d[1:n], e[1:max(n - 1, 0)], :L),
        Tridiagonal(e[1:max(n - 1, 0)], d[1:n], e[1:max(n - 1, 0)] .+ 1),
        SymTridiagonal(d[1:n], e[1:max(n - 1, 0)]),
        UpperTriangular(M[1:n, 1:n]), LowerTriangular(M[1:n, 1:n]),
        UnitUpperTriangular(M[1:n, 1:n]), UnitLowerTriangular(M[1:n, 1:n]),
        UpperHessenberg(M[1:n, 1:n]), Symmetric(M[1:n, 1:n], :U), Hermitian(M[1:n, 1:n], :L)]
    Dg, BU, BL, Tr, ST, Up, Lo, UU, UL, He, Sy, Hm = kinds(3)[2:end]

    describe(x) = (Base.typename(typeof(x)).wrapper, eltype(x),
                   x isa Union{Bidiagonal,Symmetric,Hermitian} ? x.uplo : ' ')
    # Solves in the cache may round differently from Julia's own.
    same(a, b) = axes(a) == axes(b) && all(((x, y),) -> isequal(x, y) || x ≈ y, zip(a, b))
    # Julia's result in Julia's wrapper, and a cache that is either that result or untouched.
    function agrees(@nospecialize(g), @nospecialize(cache), @nospecialize(f), @nospecialize(args...))
        expected, before = f(args...), deepcopy(cache)
        got = g(cache, f, args...)
        describe(got) == describe(expected) && same(got, expected) &&
            (got === cache || isequal(cache, before))
    end

    # Every cache against a scaled matrix of every structure.
    for i in 2:13, x in kinds(3)
        @test agrees(apply!!, kinds(3)[i], *, 2.0, x)
        @test agrees(apply!!, kinds(3)[i], broadcast, *, 2.0, x)
    end
    # Results whose structure depends on both operands, or on the values.
    calls = Any[(*, 0.0, BU), (*, 0.0, BL), (*, 0.0, Lo), (/, BL, 2.0), (/, Up, 2.0),
        (*, M, M), (*, Dg, BL), (*, Up, Lo), (*, UU, UU), (*, BU, Up), (*, BL, Up),
        (\, M, M), (\, Up, BU), (\, Up, BL), (\, Up, Dg), (\, Tr, Tr), (/, UU, Dg), (/, Up, Lo),
        (broadcast, +, Dg, 1.0), (broadcast, *, Inf, Dg), (broadcast, *, Inf, Up),
        (broadcast, +, BU, BU), (broadcast, +, BU, BL), (broadcast, +, Up, Lo), (broadcast, abs, UU),
        (broadcast, +, Dg, [1.0, 2.0, 3.0])]
    for i in (2, 3, 4, 5, 7, 9, 12), (f, args...) in calls
        @test agrees(apply!!, kinds(3)[i], f, args...)
    end
    # Empty and `1 × 1` matrices have no elements outside their structure.
    for n in 0:1, i in 2:13, x in kinds(n)[2:end]
        @test agrees(apply!!, kinds(n)[i], *, 2.0, x)
        # Julia 1.10 cannot broadcast over an empty `Tridiagonal` at all.
        n == 0 && x isa Tridiagonal && continue
        @test agrees(apply!!, kinds(n)[i], broadcast, *, 2.0, x)
    end

    # Julia leaves the elements that are not stored at zero, also where `Inf * 0` or
    # `0 / 0` would be `NaN`: in a cache of the operand's own kind and in a dense one.
    for (i, x) in enumerate(kinds(3)), s in (0.0, Inf, NaN, Inf * I),
        (f, args) in ((*, (s, x)), (*, (x, s)), (/, (x, s)), (\, (s, x)))
        @test agrees(apply!!, kinds(3)[i], f, args...)
        dense = fill(-7.0, 3, 3)
        @test apply!!(dense, f, args...) === dense && same(dense, f(args...))
    end
    for (i, x) in enumerate(kinds(3)), cache in (kinds(3)[i], fill(-7.0, 3, 3))
        before = deepcopy(cache)
        @test_throws SingularException apply!!(cache, /, x, 0.0I)
        @test isequal(cache, before)
    end

    # A nested broadcast keeps the side only if all its `Bidiagonal`s share it.
    nested(x, y) = (2.0, Broadcast.broadcasted(+, x, y))
    for (x, y) in ((BU, BU), (BL, BL), (BU, BL)), i in 3:5
        @test agrees(apply!!, kinds(3)[i], broadcast, *, nested(x, y)...)
    end

    # A result with the cache's structure fills the cache.
    bytes(g::G, c, op::F, a, b) where {G,F} = @allocated g(c, op, a, b)
    for g in (apply!!, apply_fixed!!)
        for (x, r) in ((Dg, Dg), (BU, BU), (BL, BL), (Tr, Tr), (ST, ST), (Up, Up), (Lo, Lo),
                       (UU, Up), (UL, Lo), (He, He)),
            (op, a, b) in ((*, 2.0, x), (*, x, 2.0), (*, 2.0I, x), (/, x, 2.0), (/, x, 2.0I))
            cache = deepcopy(r)
            bytes(g, cache, op, a, b)
            @test bytes(g, cache, op, a, b) == 0
            @test (@inferred g(cache, op, a, b)) === cache && cache == op(a, b)
        end
        for (op, a, b) in ((*, Up, Up), (*, Lo, Lo), (*, UU, UU), (*, Dg, Dg), (*, He, Up),
                           (\, Dg, BL), (\, Up, Up), (\, Dg, Dg), (/, BU, Dg), (/, Tr, Dg))
            cache = op(a, b)
            bytes(g, cache, op, a, b)
            @test bytes(g, cache, op, a, b) == 0
            @test g(cache, op, a, b) === cache && cache ≈ op(a, b)
        end
        for x in (Dg, BU, BL, Tr, Up, Lo), (f, args) in ((+, (x, x)), (*, (2.0, x)))
            cache = deepcopy(x)
            @test g(cache, broadcast, f, args...) === cache && cache == f.(args...)
        end
        # Julia returns these products in the triangular wrapper only for this side.
        for (c, a, b) in ((Up, BU, Up), (Lo, Lo, BL), (He, He, BU))
            cache = deepcopy(c)
            @test g(cache, *, a, b) === cache && cache ≈ a * b
        end
        # The cache can be an operand.
        for x in (Dg, BU, Up, Tr)
            cache = deepcopy(x)
            @test g(cache, *, 2.0, cache) === cache && cache == 2.0 * x
            cache = deepcopy(x)
            @test g(cache, broadcast, +, cache, x) === cache && cache == x + x
        end

        # Another element type, or storage that cannot take every element, is no match.
        @test agrees(g, Diagonal(Float32[1, 2, 3]), *, 2.0, Dg)
        @test agrees(g, deepcopy(BU), *, 2.0im, BU)
        @test agrees(g, deepcopy(Dg), broadcast, *, 2.0im, Dg)
        @test agrees(g, UpperTriangular(Symmetric(copy(M))), *, 2.0, Up)
        @test agrees(g, UpperTriangular(copy(M)'), *, 2.0, Up)
    end

    # The size is checked first, as for every other cache.
    small = Bidiagonal([1.0, 2.0], [3.0], :U)
    @test_throws DimensionMismatch apply!!(small, *, 2.0, BL)
    @test agrees(apply_fixed!!, small, *, 2.0, BL)
end
