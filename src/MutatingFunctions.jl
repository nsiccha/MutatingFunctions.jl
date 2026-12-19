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
- otherwise → use the *mutating* counterpart when possible. Always use the
  returned value. For example, dense arithmetic returns the ordinary result
  when the shape or inferred element type does not match the cache.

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
# Its body names each argument instead of splatting `args`: Julia only expands a
# splat of up to 32 values (`max_tuple_splat`), and leaves a longer one as a
# `Core._apply_iterate` call that is dispatched at run time.
# Keyword calls reach `Core.kwcall(kwargs, apply!!, …)`, which an ordinary
# `; kwargs...` method defines alongside a positional method of the same
# signature, so the keyword half is the matching generated `Core.kwcall` method.
_each_arg(N) = [:(getfield(args, $i)) for i in 1:N]
@generated apply!!(::Nothing, f::F, args::Vararg{Any,N}) where {F,N} =
    :(f($(_each_arg(N)...)))
@generated Core.kwcall(kwargs::NamedTuple, ::typeof(apply!!), ::Nothing,
                       f::F, args::Vararg{Any,N}) where {F,N} =
    :(f($(_each_arg(N)...); kwargs...))
@generated apply!!(cache, f::F, args::Vararg{Any,N}) where {F,N} =
    :(_store!(cache, f($(_each_arg(N)...))))
@generated Core.kwcall(kwargs::NamedTuple, ::typeof(apply!!), cache,
                       f::F, args::Vararg{Any,N}) where {F,N} =
    :(_store!(cache, f($(_each_arg(N)...); kwargs...)))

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
# Equal input types do not imply equal output types (e.g. Date - Date).
@inline _arithmetic_destination_matches(cache, op, args) =
    isconcretetype(eltype(cache)) && Broadcast.combine_eltypes(op, args) === eltype(cache) &&
    all(a -> axes(a) == axes(cache), args)

@inline function apply!!(cache::Array{T,N}, op::Union{typeof(+),typeof(-)},
                        a::Array{T,N}, b::Array{T,N}) where {T,N}
    _arithmetic_destination_matches(cache, op, (a, b)) || return op(a, b)
    Base.broadcast!(op, cache, a, b)
    cache
end

@inline function apply!!(cache::Array{T,N}, ::typeof(+), a::Array{T,N},
                        b::Array{T,N}, c::Array{T,N},
                        rest::Vararg{Array{T,N},K}) where {T,N,K}
    args = (a, b, c, rest...)
    _arithmetic_destination_matches(cache, +, args) || return +(args...)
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

# A pointwise read of the same, unchanged vector is safe. Other views may
# shift the read order or refer to the same storage more than once.
@inline _unsafe_overlap(cache, a, n) =
    !(cache === a && cache isa Union{StridedVector,BitVector} && length(cache) == n) &&
    Base.mightalias(cache, a)

# Only vectors always follow the shortest-input rule. Let map choose the
# result shape and check compatibility for other collections.
function _map!(cache, f::F, c::AbstractVector, cs::Vararg{AbstractVector,N}) where {F,N}
    inputs = (c, cs...)
    n = minimum(length, inputs)
    any(a -> _unsafe_overlap(cache, a, n), inputs) && return _store!(cache, map(f, inputs...))
    _resize!(cache, n)
    map!(f, cache, c, cs...)
    cache
end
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
apply!!(cache::AbstractVector, ::typeof(copy), A::AbstractVector) =
    _copyto_resized!(cache, A)

# Prepare the broadcast once: `broadcastable` can consume an iterator or run
# user code. Check its natural axes before materialize! can expand singleton
# dimensions to fill a destination left over from an earlier call.
@inline apply!!(cache::AbstractArray, ::typeof(broadcast), f::F, args::Vararg{Any,N}) where {F,N} =
    _broadcast!(cache, Broadcast.broadcasted(f, args...))
function _broadcast!(cache, bc)
    axes(cache) == axes(bc) || return Broadcast.materialize(bc)
    Broadcast.materialize!(cache, bc)
    cache
end
function _broadcast!(cache::AbstractVector, bc)
    ax = axes(bc)
    length(ax) > 1 && return Broadcast.materialize(bc)
    n = isempty(ax) ? 1 : length(first(ax))
    # Base protects reads during materialize!, too late if resizing changed
    # the inputs. Evaluate the prepared expression first in that case.
    if _unsafe_overlap(cache, bc, n)
        # An eager broadcast can already be a view into the cache.
        result = Base.unalias(cache, Broadcast.materialize(bc))
        Broadcast.materialize!(_resize!(cache, n), result)
    else
        Broadcast.materialize!(_resize!(cache, n), bc)
    end
    cache
end
@inline _unsafe_overlap(cache, bc::Broadcast.Broadcasted, n) =
    any(a -> _unsafe_overlap(cache, a, n), bc.args)
# Ref(c, i) reads one element repeatedly. Ref(c) exposes the whole vector
# to the scalar function, which can read its elements in any order.
@inline _unsafe_overlap(cache, a::Base.RefArray, n) = Base.mightalias(cache, a.x)
@inline _unsafe_overlap(cache, a::Base.RefValue, n) = isassigned(a) && Base.mightalias(cache, a[])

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
@inline _gather_overlaps(cache, A, idx) = Base.mightalias(cache, A) || Base.mightalias(cache, idx)
function apply!!(cache::AbstractVector, ::typeof(getindex), A, idx::AbstractVector{<:Integer})
    _gather_overlaps(cache, A, idx) && return _store!(cache, A[idx])
    _resize!(cache, length(idx))
    for (i, j) in enumerate(idx)
        cache[i] = A[j]
    end
    cache
end
function apply!!(cache::AbstractVector, ::typeof(getindex), A, idx::AbstractVector{Bool})
    length(idx) == length(A) ||
        throw(DimensionMismatch("boolean gather mask has length $(length(idx)), expected $(length(A))"))
    _gather_overlaps(cache, A, idx) && return _store!(cache, A[idx])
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
    _gather_overlaps(cache, A, idx) && return _store!(cache, A[i, idx])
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
    _gather_overlaps(cache, A, idx) && return _store!(cache, A[i, idx])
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
function _rdiv!(cache, A::AbstractMatrix, B::Union{AbstractMatrix,LU})
    size(B, 1) == size(B, 2) || return _copy_solution!(cache, A / B)
    size(A, 2) == size(B, 2) ||
        throw(DimensionMismatch("right division requires equal column counts, got $(size(A, 2)) and $(size(B, 2))"))
    _check_solution_size(cache, A)
    factors = B isa LU ? B : lu(B)
    copyto!(cache, A)
    rdiv!(cache, factors)
    cache
end
_rdiv!(cache, A, B) = _copy_solution!(cache, A / B)

_check_solution_size(cache, result) =
    size(cache) == size(result) || throw(DimensionMismatch("cache size $(size(cache)) does not match solution size $(size(result))"))
function _copy_solution!(cache, result::AbstractArray)
    _check_solution_size(cache, result)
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
