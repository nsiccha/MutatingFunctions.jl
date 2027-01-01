# MutatingFunctions.jl

Map allocating functions to their mutating, cache-filling counterparts —
[InverseFunctions.jl](https://github.com/JuliaMath/InverseFunctions.jl), but for
mutation.

```julia
apply!!(cache, f, args...; kwargs...)
```

- `cache === nothing` → the ordinary allocating call `f(args...)`.
- otherwise → reuse `cache` when possible. Always use the returned value, which
  can be a new result if the cache is unsuitable.

```julia
apply!!(nothing, zeros, 3)   # zeros(3)                      (allocates)
c = Float64[]
apply!!(c, zeros, 3)         # resize!(c, 3); fill!(c, 0); c  (reuses c)
```

`apply_fixed!!(cache, f, args...; kwargs...)` does the same without ever
resizing `cache` ([below](#when-a-buffer-must-keep-its-length)).

## Registered functions

| function         | mutating form                   | notes                                          |
| ---------------- | ------------------------------- | ---------------------------------------------- |
| `zeros` / `ones` | `fill!` cache with `zero`/`one` | eltype taken from `cache`                      |
| `fill`           | `fill!` cache                   |                                                |
| `map`            | `map!` for vectors              | sizes to the shortest vector. Other inputs use `map` and copy its result into the cache |
| `sort`           | copy + `sort!`                  | of a vector; no 2-buffer form, so it copies into `cache` first |
| `reverse`        | copy + `reverse!`               | of a vector; no 2-buffer form, so it copies into `cache` first |
| `sortperm`       | `sortperm!` with `QuickSort`    | of a vector; the same permutation, without the scratch vector of `sortperm!`. Some calls still use Base's algorithm ([below](#sorting-positions)) |
| `cumsum`         | `cumsum!`                       | of a vector                                    |
| `cumprod`        | `cumprod!`                      | of a vector                                    |
| `accumulate`     | `accumulate!`                   | over a vector                                  |
| `collect`        | `copyto!` for sized iterators   | unknown-length iterators use `collect` and copy its result into the cache |
| `copy`           | `copyto!`, or elementwise from a view | a vector resizes a vector cache. A matrix or an array of another rank, also a view or a reshaped view of one, needs a cache of its size and element type. Pass `vec(A)` for a flat copy |
| `broadcast`      | prepare once + `materialize!`   | resizes a vector cache only for vector results. Other caches must match the result axes for reuse |
| `+` / `-`        | `broadcast!`                    | binary dense-array `+`/`-`, addition of three or more arrays, and unary `-` |
| `+` with `λ * I` | copy + add to the diagonal      | LinearAlgebra; a square `Matrix` plus a `UniformScaling` |
| `permutedims`    | elementwise copy                | a `Matrix`, or a contiguous `Vector` view reshaped to one |
| `getindex`       | elementwise gather              | `A[idx]` and `A[i, idx]`; integer or `Bool` mask; scalar reads, so a `SubArray`/`ReshapedArray` source is Enzyme-safe |
| `*`              | `mul!`, or stored-triangle scale | LinearAlgebra; array result requires pre-sized `cache`. `Symmetric`/`Hermitian` caches scale their stored triangle for scalar or `UniformScaling` products |
| `\`              | `ldiv!`                         | LinearAlgebra; solves in the cache with a triangular or diagonal matrix, an `LU`, or `lu(A)` of a dense square matrix ([below](#solves)); array result requires pre-sized `cache` |
| `/`              | copy + `rdiv!`, or stored-triangle scale | like `\`, for a matrix divided by one of these; `Symmetric`/`Hermitian` caches divide their stored triangle in place by a scalar or `UniformScaling` |
| `rand`           | `rand!`                         | Random                                         |
| `randn`          | `randn!`                        | Random                                         |
| `quantile`       | `quantile!` on a private copy   | Statistics; preserves `v`, allocating sorting workspace while reusing the output cache |

The result of an unregistered function is copied into a vector `cache` of the same
length (`f` still allocates its result). At any other length the copy is a new
vector and the cache stays as it was, which costs a second allocation. Scalar
results pass straight through.

## Sorting positions

`apply!!(cache, sortperm, v)` sorts the positions in `cache` and allocates
nothing. `Base.sortperm!` on its own still takes a second vector of the same
length on most calls. The permutation is the one `sortperm(v)` returns: equal
elements keep their order, `-0.0` comes before `0.0`, and `NaN` comes last. `rev`
and `by` work the same way.

In-place sorting is somewhat slower than `sortperm` on long unsorted vectors:
about 1.2 times its time for 4,000 random numbers and 1.5 times for 100,000. On a
vector that is already sorted it takes up to 4 times as long. Pass
`alg=Base.Sort.DEFAULT_UNSTABLE` to use Base's default algorithm and its scratch
vector instead.

Three calls still allocate:

- A plain `Vector` of integers without keywords. Base counts few distinct
  integers instead of sorting them, which is many times faster.
- An order given as `lt` or `order`. `QuickSort` can read outside the vector if
  that order is not strict, as with `lt = <=`, so Base's default algorithm runs.
- A cache that shares memory with `v`, or whose elements are not integers.

## When a cache can be reused

For dense arithmetic with `Array` inputs and cache of the same rank and element
type, reuse requires matching axes and a matching concrete inferred result
element type. Otherwise the ordinary result is returned and the cache stays
unchanged. For example, adding two Boolean vectors returns an integer vector
even with a Boolean cache. Mixed element types, mixed ranks and structured
arrays retain the generic copy fallback, which converts elements to the cache's
element type.

When `broadcast` returns a scalar or tuple, both `apply!!` and `apply_fixed!!`
return that result and leave the cache untouched, even for a scalar result
and a zero-dimensional cache. For example,
`apply!!(c, broadcast, +, (1, 2), 1)` returns `(2, 3)`. Mixing the tuple with
a vector, as in `apply!!(c, broadcast, +, (1, 2), [1, 1])`, fills `c` with
`[2, 3]` instead.

Broadcast uses the axes determined by the inputs. A cache from a previous
`2 × 3` result stays untouched when the next result has size `2 × 1`. Use
`broadcast!` directly to expand a singleton dimension across a larger destination.

The cache must be writable and separate from any input you want to keep. The
result is right even if the cache shares memory with an input, which can require
a temporary result. For example, `apply!!(c, getindex, c, [3, 1])` on
`c = [10, 20, 30]` reads both original values before shrinking `c` to
`[30, 10]`. The overlap check also looks at the storage exposed by `parent`
when a wrapper such as `Diagonal` hides the overlap from Julia. An array
captured by a function or an iterator can still escape detection.

`*`, `\` and `/` need a cache of the result's size. `apply!!` throws a
`DimensionMismatch` for any other array result, before it writes to the cache.
For a `Symmetric` or `Hermitian` cache, scalar (and `UniformScaling`) `*` and
`/` write only the stored triangle of a matching dense or strided backing
matrix when the wrapper, triangle side (`uplo`), and concrete inferred element
type match (with real scalars for `Hermitian`). Any other `*`, `\` or `/` call
into a `Symmetric` or `Hermitian` cache returns the ordinary result and leaves
the cache untouched.

The other structured matrices (`Diagonal`, `Bidiagonal`, `Tridiagonal`,
`SymTridiagonal`, triangular and `UpperHessenberg`) follow the same rule for `*`,
`\`, `/` and `broadcast`. The cache is filled if Julia returns the result in the
same wrapper with the same element type, and for a `Bidiagonal` on the same side.
Otherwise you get the ordinary result: `2.0 * L` with an `UpperTriangular` cache
returns a new `LowerTriangular`. The values can decide too. `2 .* D` fills a
`Diagonal` cache, while `D .+ 1` and `Inf .* D` return a new `Matrix`.

## Solves

`\` and `/` are as accurate as Julia's own. A `LowerTriangular`, `UpperTriangular`
(or unit triangular) matrix over dense storage, a `Diagonal` and an `LU` solve in
the cache and allocate nothing, if the cache has the solution's element type and
shares no memory with the matrix or the factors.

A dense square matrix is factored with `lu`, which allocates a copy of it. If it
has only zeros above or below its diagonal, Julia substitutes instead, because
`lu` can lose most digits there. That solution and those of all other matrices
(rectangular, `Symmetric`, banded, sparse) come from `A \ B` or `A / B` and are
copied into the cache. Wrap a triangular matrix in `LowerTriangular` or
`UpperTriangular` to avoid the allocation.

## When a buffer must keep its length

The registered vector forms resize a vector cache of another length, so one
buffer serves results of different lengths without allocating. That is wrong for
a buffer that something else also describes by its length. The typical case is a
buffer differentiated with Enzyme, whose shadow is made once and reused: if a
differentiated call grows the buffer, the shadow keeps its old length, and the
next call writes past the shadow's end and corrupts memory.

```julia
c = zeros(3)
apply_fixed!!(c, fill, 1.0, 3) === c   # true: it fits
apply_fixed!!(c, fill, 1.0, 5)         # a new vector; c still has length 3
```

`apply_fixed!!` writes into the cache only when the result fits, and otherwise
returns it in new storage. This covers every registered form, unregistered
functions, and `*`, `\` and `/`, which throw for a cache of the wrong size under
`apply!!`. A form registered by another package is called with the cache itself
and has to follow the rule too.

## Dispatch

`apply!!` is as type stable as the call it makes: every method compiles for its
call's concrete types, so `apply!!(nothing, f, args...)` dispatches `f(args...)`
statically whenever `f` and the arguments are concretely typed, at any number of
arguments and including arguments that are themselves functions or types.

Every call that no registered form covers resolves to ONE generic method,
`which(apply!!, Tuple{Any,Any,Vararg{Any}})` (the copy fallback), and a call with
a `nothing` cache to one method, `which(apply!!, Tuple{Nothing,Any,Vararg{Any}})`.
A consumer can therefore tell a registered destination-passing form from the
fallback by comparing `which(apply!!, Tuple{C, typeof(f), argtypes...})` with the
generic method; ReactiveKernels does, to decide which steps keep a cache buffer.

`LinearAlgebra`, `Random` and `Statistics` are ordinary (strong) dependencies of
this package — there are **no package extensions**, so every form above is defined
as soon as `using MutatingFunctions` runs. (They were three extensions until
`771b58b`; the split was dropped because Pkg 1.10's parallel precompile
self-deadlocks on sibling extensions whose triggers are sysimage stdlibs, and on
Julia 1.10 those stdlibs are always loaded anyway.)

## Opt in

Add a method for a function you own, or for argument types you own. A form for
other packages' functions and types belongs in this package: defined elsewhere,
it would change the call for everyone in the session.

```julia
function MutatingFunctions.apply!!(cache::Vector{T}, ::typeof(myfun), args::Vararg{Any,N}) where {T,N}
    length(cache) == n || return myfun(args...)   # n: the length of the result
    myfun!(cache, args...)
    cache
end
```

This form never resizes the cache, so `apply_fixed!!` can use it as well.

Give the arguments a form passes on type parameters, as this package's own forms
do: `f::F` for a function, `args::Vararg{Any,N}` for a variable number, `a::A`
for an argument that may itself be a function or a type (all `where {…}`).
Written `f`, `args...` or an untyped `a`, Julia compiles the method for
`::Function`, `::Type` and, once it has more than a few arguments,
`Vararg{Any}`, and the forwarded call is then dispatched at run time.

Status: **early WIP** — no TreeArrays (or any other) dependency; standalone.

## License

MIT — see [LICENSE](LICENSE).
