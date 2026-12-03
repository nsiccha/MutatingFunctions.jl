module MutatingFunctions

import LinearAlgebra: AbstractVecOrMat, LU, mul!, ldiv!, rdiv!, lu
import Random: rand, randn, rand!, randn!
import Statistics

export apply!!

"""
    apply!!(cache, f, args...; kwargs...)

Evaluate `f(args...; kwargs...)`, optionally reusing `cache` as preallocated
storage for the result.

- `cache === nothing` → the ordinary allocating call `f(args...; kwargs...)`.
- otherwise → the *mutating* counterpart of `f`, writing the result into `cache`
  (resizing / filling in place) and returning the filled `cache`.

`apply!!` is to mutation what `InverseFunctions.inverse` is to inversion: a small
registry mapping an allocating function to its cache-filling form. Register a new
function by adding an `apply!!(cache::AbstractVector, ::typeof(f), args...)` method.
Functions without a registered form fall back to a best-effort copy into `cache`
(the persistent buffer is reused; `f` still allocates its result); scalar results
pass straight through.

A destination of the correct length that has no `resize!` method — a `SubArray`
(`@view`) backing a single-flat buffer pool — is filled in place: every form
grows `cache` only when its length does not already match (see `_resize!`).

# Examples
```julia
apply!!(nothing, zeros, 3)      # zeros(3)                      (allocates)

c = Float64[]
apply!!(c, zeros, 3) === c      # true — resize!(c, 3); fill!(c, 0); return c

flat = zeros(10)
apply!!(@view(flat[1:3]), zeros, 3)   # fills the view in place — no resize! needed
```
"""
function apply!! end

# The two forwarding methods: `nothing` makes the plain call, and the generic
# fallback (a non-`nothing` cache, a function with no registered form) reuses
# `cache` as storage where the shapes line up and returns the result as-is
# otherwise.
#
# Each is ONE method, and consumers rely on that: every call no registered form
# covers resolves to the same `Method`, `which(apply!!, Tuple{Any,Any,Vararg{Any}})`,
# which is how ReactiveKernels tells a registered destination-passing form (its
# step keeps a cache slot) from the copy fallback (its step stays a plain call).
# 0.1.1 split each into a `Vararg` method plus one method per arity up to 8, so a
# call with 1-8 arguments resolved to a different `Method`: ReactiveKernels then
# kept a slot for every unregistered step, lazy `broadcasted` and views included,
# and its non-allocating AD preparation threw converting a later result to the
# type of the first.
#
# Each is also compiled for the call's concrete types, which ReactiveKernels'
# `type_stability = :error` check requires. Written as an ordinary
# `f::F, args::Vararg{Any,N}` method, Julia compiles an argument that is itself
# a function or a type as `::Function` / `::Type`, because `f(args...)` lowers
# to `Core._apply_iterate(iterate, f, args)` and never calls it, and the
# forwarded call is then dispatched at run time on every evaluation. A
# `@generated` method is compiled for exactly the signature it is called with,
# so the single method below specializes on every argument at every arity.
# Keyword calls reach `Core.kwcall(kwargs, apply!!, …)`, which an ordinary
# `; kwargs...` method defines alongside a positional method of the same
# signature, so the keyword half is the matching generated `Core.kwcall` method.
@generated apply!!(::Nothing, f::F, args::Vararg{Any,N}) where {F,N} =
    :(f(args...))
@generated Core.kwcall(kwargs::NamedTuple, ::typeof(apply!!), ::Nothing,
                       f::F, args::Vararg{Any,N}) where {F,N} =
    :(f(args...; kwargs...))
@generated apply!!(cache, f::F, args::Vararg{Any,N}) where {F,N} =
    :(_store!(cache, f(args...)))
@generated Core.kwcall(kwargs::NamedTuple, ::typeof(apply!!), cache,
                       f::F, args::Vararg{Any,N}) where {F,N} =
    :(_store!(cache, f(args...; kwargs...)))

# Grow `cache` to length `n` ONLY when it is not already that length. A growable
# `Vector` still grows to fit (and `resize!(v, length(v))` was already a no-op, so
# guarding it changes nothing for the existing grow-to-fit callers), while an
# already-correctly-sized destination with no `resize!` method — a `SubArray`
# (`@view`) into a single flat backing array, the load-bearing buffer-pool case —
# is filled in place instead of throwing `MethodError: no method matching
# resize!(::SubArray, ::Int)`. This is the guard the `broadcast` vector form has
# used since it was added; every resize-to-fit form now shares it.
@inline _resize!(cache, n) = (length(cache) == n || resize!(cache, n); cache)

# Copy a sized source into a vector destination. Callers decide which source
# shapes and iterator traits can use this path; the copy itself is shared.
_copyto_resized!(cache, source) =
    (_resize!(cache, length(source)); copyto!(cache, source); cache)

_store!(cache::AbstractVector, r::AbstractVector) = _copyto_resized!(cache, r)
_store!(_, r) = r   # scalar / shape-mismatched result → passthrough

# --- registered mutating forms (avoid the allocation entirely) ----------------
# Dense arithmetic reuses only a matching destination; otherwise Base owns the
# result and shape errors. The shared element type and rank leave promotion and
# structured-array semantics on the generic fallback. These signatures also
# coexist with ReactiveKernels' older, more specific arithmetic registrations.
@inline _arithmetic_destination_matches(cache, args) =
    all(a -> axes(a) == axes(cache), args)

@inline function apply!!(cache::Array{T,N}, op::Union{typeof(+),typeof(-)},
                        a::Array{T,N}, b::Array{T,N}) where {T,N}
    _arithmetic_destination_matches(cache, (a, b)) || return op(a, b)
    Base.broadcast!(op, cache, a, b)
    cache
end

@inline function apply!!(cache::Array{T,N}, ::typeof(+), a::Array{T,N},
                        b::Array{T,N}, c::Array{T,N},
                        rest::Vararg{Array{T,N},K}) where {T,N,K}
    args = (a, b, c, rest...)
    _arithmetic_destination_matches(cache, args) || return +(args...)
    Base.broadcast!(+, cache, args...)
    cache
end

apply!!(cache::AbstractVector, ::typeof(zeros), n::Integer) =
    (_resize!(cache, n); fill!(cache, zero(eltype(cache))); cache)
apply!!(cache::AbstractVector, ::typeof(ones), n::Integer) =
    (_resize!(cache, n); fill!(cache, one(eltype(cache))); cache)
apply!!(cache::AbstractVector, ::typeof(fill), v, n::Integer) =
    (_resize!(cache, n); fill!(cache, v); cache)
apply!!(cache::AbstractVector, ::typeof(map), f::F, cs::Vararg{Any,N}) where {F,N} =
    _map!(cache, f, cs...)

# Vector map stops at the shortest input. Sizing from only the first one can
# leave a stale (or uninitialized) tail because map! stops before filling it.
function _map!(cache, f::F, c::AbstractArray, cs::Vararg{AbstractArray,N}) where {F,N}
    _resize!(cache, minimum(length, (c, cs...)))
    map!(f, cache, c, cs...)
    cache
end
# Base owns non-array iterator semantics and the zero-collection map(f).
_map!(cache, f::F, cs::Vararg{Any,N}) where {F,N} = _store!(cache, map(f, cs...))

# `sort`/`reverse` have no direct 2-buffer mutating form — copy into `cache`,
# then mutate `cache` in place with the `!` counterpart.
apply!!(cache::AbstractVector, ::typeof(sort), A; kwargs...) =
    (_copyto_resized!(cache, A); sort!(cache; kwargs...); cache)
apply!!(cache::AbstractVector, ::typeof(reverse), A) =
    (_copyto_resized!(cache, A); reverse!(cache); cache)

# `cumsum`/`cumprod`/`accumulate` have a genuine 2-buffer mutating form — no copy needed.
apply!!(cache::AbstractVector, ::typeof(cumsum), A; kwargs...) =
    (_resize!(cache, length(A)); cumsum!(cache, A; kwargs...); cache)
apply!!(cache::AbstractVector, ::typeof(cumprod), A; kwargs...) =
    (_resize!(cache, length(A)); cumprod!(cache, A; kwargs...); cache)
apply!!(cache::AbstractVector, ::typeof(accumulate), op::F, A; kwargs...) where {F} =
    (_resize!(cache, length(A)); accumulate!(op, cache, A; kwargs...); cache)

# `collect`/`copy` skip the intermediate allocation the generic fallback would
# otherwise pay for (calling `f` first, then copying its result into `cache`).
apply!!(cache::AbstractVector, ::typeof(collect), itr) =
    _collect!(cache, itr, Base.IteratorSize(typeof(itr)))
_collect!(cache, itr, ::Union{Base.HasLength,Base.HasShape{1}}) =
    _copyto_resized!(cache, itr)
_collect!(cache, itr, _) = _store!(cache, collect(itr))
apply!!(cache::AbstractVector, ::typeof(copy), A) =
    _copyto_resized!(cache, A)

# `broadcast` materializes straight into `cache`. `broadcast!` writes in place
# and validates the shape itself, so a correctly-sized `cache` of *any* rank
# (Matrix / N-D, not just Vector) is filled with zero allocation.
apply!!(cache::AbstractArray, ::typeof(broadcast), f::F, args::Vararg{Any,N}) where {F,N} =
    (broadcast!(f, cache, args...); cache)
# Prepare the broadcast once: `broadcastable` can consume an iterator or run
# user code. Sizing the original arguments and then calling `broadcast!` would
# prepare them twice. Reuse Base's prepared expression for sizing and filling.
@inline apply!!(cache::AbstractVector, ::typeof(broadcast), f::F, args::Vararg{Any,N}) where {F,N} =
    _broadcast!(cache, Broadcast.broadcasted(f, args...))
function _broadcast!(cache, bc)
    _resize!(cache, _broadcast_length(bc))
    Broadcast.materialize!(cache, bc)
    cache
end
# A length of 1 stretches to the others, so use the first length that is not
# 1, else 1. This isbits fold avoids constructing combined axes on the hot
# path; materialize! still validates compatibility. The arguments of a
# Broadcasted expression have already passed through broadcastable.
@inline _broadcast_length(bc::Broadcast.Broadcasted) = _broadcast_length_fold(1, bc.args...)
# Some broadcasted methods eagerly return a result (notably range arithmetic).
@inline _broadcast_length(result) = _first_axis_length(axes(result))
@inline _broadcast_length_fold(n::Int) = n
@inline _broadcast_length_fold(n::Int, a, rest::Vararg{Any,N}) where {N} =
    _broadcast_length_fold(n == 1 ? _first_axis_length(axes(a)) : n, rest...)
@inline _first_axis_length(::Tuple{}) = 1
@inline _first_axis_length(ax::Tuple) = length(first(ax))

# `getindex` gather (`A[idx]`, e.g. the `b[group]` gather ubiquitous in
# hierarchical models). Read the gather ELEMENTWISE from `A` rather than
# materializing `@view(A[idx])` + `copyto!`: when `A` is itself a `SubArray`
# (the load-bearing `b = @view θ[lo:hi]; b[group]` PPL case), the composed
# view-of-a-view folds the constant `idx` arithmetic into the differentiable
# store, and plain `AutoEnzyme`'s static activity analysis then throws
# `EnzymeRuntimeActivityError`. The scalar read keeps the constant index
# arithmetic out of the differentiable store, so it differentiates like a
# native elementwise copy — and it allocates nothing (the view form built a
# `SubArray` per call). Integer indices size the cache from `length(idx)`; a
# boolean mask sizes from `count(idx)` and streams the selected elements (its
# output length is the number of set bits, NOT `length(idx)`). Both keep the
# resize-to-fit convenience of the other vector forms.
function apply!!(cache::AbstractVector, ::typeof(getindex), A, idx::AbstractVector{<:Integer})
    _resize!(cache, length(idx))
    for (i, j) in enumerate(idx)
        cache[i] = A[j]
    end
    cache
end
function apply!!(cache::AbstractVector, ::typeof(getindex), A, idx::AbstractVector{Bool})
    length(idx) == length(A) ||
        throw(DimensionMismatch("boolean gather mask has length $(length(idx)), expected $(length(A))"))
    _resize!(cache, count(idx))
    k = 0
    for (i, on) in enumerate(idx)
        on && (cache[k += 1] = A[i])
    end
    cache
end

# Multi-dimensional gather with a leading SCALAR row index into a matrix source
# (`A[i, idx]`, e.g. the `b[k, group]` per-row gather that dominates a grouped
# hierarchical model's gradient — three such gathers, `b[1,group]`/`b[2,group]`/
# `b[3,group]`, are the bulk of its allocation). Without a registered form the
# generic fallback runs `_store!(cache, getindex(A, i, idx))` — it materializes a
# fresh vector, then copies it in — so `apply!!` allocates exactly as the plain
# gather does. Read ELEMENTWISE from `A` instead, exactly as the 1-D form above:
# the scalar read `A[i, idx[k]]` keeps the constant index arithmetic out of the
# differentiable store, so a `ReshapedArray` (reshaped-pool-vector) or `SubArray`
# source differentiates like a native elementwise copy under plain `AutoEnzyme`
# rather than tripping `EnzymeRuntimeActivityError`, and it allocates nothing.
# The `{<:Integer}` / `{Bool}` split mirrors the 1-D forms: a boolean mask's
# output length is the number of set bits, and it selects along `A`'s columns, so
# it sizes from `count(idx)` and validates against `size(A, 2)`. Both grow via
# `_resize!`, so an already-sized `@view` destination (the buffer-pool case)
# fills in place instead of hitting `resize!(::SubArray, ::Int)`.
function apply!!(cache::AbstractVector, ::typeof(getindex), A::AbstractMatrix,
                 i::Integer, idx::AbstractVector{<:Integer})
    checkbounds(A, Base.to_index(i), :)
    _resize!(cache, length(idx))
    for (k, j) in enumerate(idx)
        cache[k] = A[i, j]
    end
    cache
end
function apply!!(cache::AbstractVector, ::typeof(getindex), A::AbstractMatrix,
                 i::Integer, idx::AbstractVector{Bool})
    length(idx) == size(A, 2) ||
        throw(DimensionMismatch("boolean gather mask has length $(length(idx)), expected $(size(A, 2))"))
    checkbounds(A, Base.to_index(i), :)
    _resize!(cache, count(idx))
    k = 0
    for (j, on) in enumerate(idx)
        on && (cache[k += 1] = A[i, j])
    end
    cache
end

# --- LinearAlgebra -----------------------------------------------------------
# A * B → mul!(cache, A, B); `cache` must already be sized to the result shape
# (mul! never resizes — the same pre-sized convention `mul!` itself expects).
apply!!(cache::AbstractVecOrMat, ::typeof(*), A, B) = (mul!(cache, A, B); cache)

# Square matrices retain the LU path; other operand families delegate to the
# allocating operation so Base chooses the appropriate solve (e.g. QR for a
# rectangular matrix). All array solutions still require a pre-sized cache.
apply!!(cache::AbstractVecOrMat, ::typeof(\), A, B) =
    _ldiv!(cache, A, B)
function _ldiv!(cache, A::AbstractMatrix, B)
    size(A, 1) == size(A, 2) || return _copy_solution!(cache, A \ B)
    ldiv!(cache, lu(A), B)
    cache
end
_ldiv!(cache, A::LU, B) = (ldiv!(cache, A, B); cache)
_ldiv!(cache, A, B) = _copy_solution!(cache, A \ B)

# Right division has the same square-LU fast path and allocating fallback.
apply!!(cache::AbstractVecOrMat, ::typeof(/), A, B) =
    _rdiv!(cache, A, B)
function _rdiv!(cache, A, B::AbstractMatrix)
    size(B, 1) == size(B, 2) || return _copy_solution!(cache, A / B)
    copyto!(cache, A)
    rdiv!(cache, lu(B))
    cache
end
_rdiv!(cache, A, B::LU) = (copyto!(cache, A); rdiv!(cache, B); cache)
_rdiv!(cache, A, B) = _copy_solution!(cache, A / B)

function _copy_solution!(cache, result::AbstractArray)
    size(cache) == size(result) || throw(DimensionMismatch("cache size $(size(cache)) does not match solution size $(size(result))"))
    copyto!(cache, result)
    cache
end
_copy_solution!(_, result) = result

# --- Random ------------------------------------------------------------------
# rand(n) / randn(n) → resize `cache` to `n`, then fill it in place.
apply!!(cache::AbstractVector, ::typeof(rand), n::Integer) =
    (_resize!(cache, n); rand!(cache); cache)
apply!!(cache::AbstractVector, ::typeof(randn), n::Integer) =
    (_resize!(cache, n); randn!(cache); cache)

# --- Statistics --------------------------------------------------------------
# quantile(v, p::AbstractVector) → a vector of quantiles, written into `cache`.
# quantile! needs mutable sorting storage; only the output cache is ours to
# mutate, so collect a private workspace as the allocating quantile call does.
apply!!(cache::AbstractVector, ::typeof(Statistics.quantile), v, p::AbstractVector) =
    (_resize!(cache, length(p)); Statistics.quantile!(cache, collect(v), p); cache)

end # module
