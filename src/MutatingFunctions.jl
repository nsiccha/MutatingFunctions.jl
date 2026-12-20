module MutatingFunctions

import LinearAlgebra: AbstractVecOrMat, Adjoint, LU, Transpose, UniformScaling, mul!, ldiv!, rdiv!, lu
import Random: rand, randn, rand!, randn!
import Statistics

export apply!!, apply_fixed!!

"""
    apply!!(cache, f, args...; kwargs...)

Evaluate `f(args...; kwargs...)`, optionally reusing `cache` as preallocated
storage for the result.

- `cache === nothing` → the ordinary allocating call `f(args...; kwargs...)`.
- otherwise → use the *mutating* counterpart when possible. Always use the
  returned value. For example, dense arithmetic returns the ordinary result
  when the shape or inferred element type does not match the cache.

`apply!!` is to mutation what `InverseFunctions.inverse` is to inversion: a small
registry mapping an allocating function to its cache-filling form. Register a
function you own, or one called with argument types you own, by adding an
`apply!!(cache, ::typeof(f), args...)` method. A form for other packages'
functions and types belongs in this package: defined elsewhere, it would change
the call for everyone in the session.
Functions without a registered form copy their result into a vector `cache` of
the same length (`f` still allocates its result). At any other length the copy
is a new vector and `cache` stays as it was. Scalar results pass straight
through.

A destination of the correct length that has no `resize!` method — a `SubArray`
(`@view`) backing a single-flat buffer pool — is filled in place: every form
grows `cache` only when its length does not already match (see `_resize!`).
Use [`apply_fixed!!`](@ref) for a buffer whose length must never change.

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

"""
    apply_fixed!!(cache, f, args...; kwargs...)

Like [`apply!!`](@ref), but never resize `cache`: write the result into `cache`
when it fits, and otherwise return it in new storage and leave `cache` as it was.
Always use the returned value.

Use it for a buffer that something else also describes by its length. The
typical case is a buffer differentiated with Enzyme, whose shadow is made once
and reused: if a differentiated call grows the buffer, the shadow keeps its old
length, and the next call writes past the shadow's end.

The rule holds for every form this package registers, matrix products and solves
included, and for functions without a registered form. A form that another
package registers on `apply!!` is called with `cache` itself, so that package's
form has to follow the rule too.

# Examples
```julia
c = zeros(3)
apply_fixed!!(c, fill, 1.0, 3) === c   # true: it fits
apply_fixed!!(c, fill, 1.0, 5)         # a new vector; c still has length 3
```
"""
function apply_fixed!! end

# Marks a vector cache that must keep its length on its way to the registered
# forms. `_resize!` unwraps it, so a form only ever writes to a plain array. It
# is deliberately no `AbstractArray`: forms that other packages register on
# arrays must get the cache itself, which the generic method hands them.
struct _Fixed{V<:AbstractVector}
    cache::V
end
const _VectorCache = Union{AbstractVector,_Fixed}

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
    cache <: _Fixed ? :(apply!!(cache.cache, f, $(_each_arg(N)...))) :
                      :(_store!(cache, f($(_each_arg(N)...))))
@generated Core.kwcall(kwargs::NamedTuple, ::typeof(apply!!), cache,
                       f::F, args::Vararg{Any,N}) where {F,N} =
    cache <: _Fixed ? :(apply!!(cache.cache, f, $(_each_arg(N)...); kwargs...)) :
                      :(_store!(cache, f($(_each_arg(N)...); kwargs...)))

# `apply_fixed!!` forwards to the same methods, and is generated for the same
# reasons.
_mark_fixed(cache) = cache <: AbstractVector ? :(_Fixed(cache)) : :cache
@generated apply_fixed!!(cache, f::F, args::Vararg{Any,N}) where {F,N} =
    :(apply!!($(_mark_fixed(cache)), f, $(_each_arg(N)...)))
@generated Core.kwcall(kwargs::NamedTuple, ::typeof(apply_fixed!!), cache,
                       f::F, args::Vararg{Any,N}) where {F,N} =
    :(apply!!($(_mark_fixed(cache)), f, $(_each_arg(N)...); kwargs...))

# Grow `cache` to length `n` ONLY when it is not already that length. A growable
# `Vector` still grows to fit (and `resize!(v, length(v))` was already a no-op, so
# guarding it changes nothing for the existing grow-to-fit callers), while an
# already-correctly-sized destination with no `resize!` method — a `SubArray`
# (`@view`) into a single flat backing array, the load-bearing buffer-pool case —
# is filled in place instead of throwing `MethodError: no method matching
# resize!(::SubArray, ::Int)`. This is the guard the `broadcast` vector form has
# used since it was added; every resize-to-fit form now shares it.
#
# A `_Fixed` cache keeps its length: a result that does not fit goes into a new
# vector instead. So every form writes to, and returns, the array `_resize!`
# returns, never the cache it was called with.
@inline _resize!(cache, n) = (length(cache) == n || resize!(cache, n); cache)
@inline _resize!(fixed::_Fixed, n) =
    length(fixed.cache) == n ? fixed.cache : similar(fixed.cache, n)

# The array a form will write its `n` elements to, for forms that compare the
# destination with their inputs before resizing it.
@inline _destination(cache, n) = cache
@inline _destination(fixed::_Fixed, n) = _resize!(fixed, n)

# Copy a sized source into a vector destination. Callers decide which source
# shapes and iterator traits can use this path; the copy itself is shared.
_copyto_resized!(cache, source) = copyto!(_resize!(cache, length(source)), source)

# A registered form that computes its result first resizes like any other.
_store_resized!(cache::_VectorCache, r::AbstractVector) = _copyto_resized!(cache, r)
_store_resized!(_, r) = r   # scalar / shape-mismatched result → passthrough

# The copy fallback never resizes. `apply_fixed!!` reaches it through the same
# call as `apply!!`, because nothing tells a function without a form from one
# that another package registered. The price is one more allocation whenever a
# result does not fit. It is copied even then, since it can be one of the
# caller's arguments.
_store!(cache::AbstractVector, r::AbstractVector) = _copyto_resized!(_Fixed(cache), r)
_store!(_, r) = r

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

# ReactiveKernels 0.2.148 defines the next three forms itself, for exactly
# these argument types. Precompilation rejects a second method with the same
# signature, so each form here also accepts a private type in place of its
# function. That makes the signature wider, and the older package's method wins
# when both are loaded. Each form has a type of its own: with a shared one,
# unary `-` and `permutedims` of a matrix would be ambiguous. Drop it once no
# supported ReactiveKernels has them.
struct _Coexist{F} end
const _OrCoexist{F} = Union{F,_Coexist{F}}

@inline function apply!!(cache::Array{T,N}, ::_OrCoexist{typeof(-)},
                        a::Array{T,N}) where {T,N}
    _arithmetic_destination_matches(cache, -, (a,)) || return -a
    Base.broadcast!(-, cache, a)
    cache
end

# `A + λ * I`, as LinearAlgebra computes it: a copy of `A` with `λ` added along
# the diagonal. Another shape is left to Base, for its error.
@inline function apply!!(cache::Matrix{T}, ::_OrCoexist{typeof(+)}, A::Matrix{T},
                        J::UniformScaling) where {T}
    Base.promote_op(+, T, typeof(J)) === T && size(A, 1) == size(A, 2) &&
        size(cache) == size(A) && !Base.mightalias(cache, A) || return A + J
    _copy_elements!(cache, A)
    for i in axes(A, 1)
        @inbounds cache[i, i] += J
    end
    cache
end

# A contiguous view of a `Vector`, and a matrix stored as one. `permutedims` of
# a vector has no form: Base returns the vector itself, reshaped to one row, and
# a cache kept from that result would be the caller's own memory.
const _VectorView = Base.FastContiguousSubArray{<:Any,1,<:Vector}
const _DenseMatrix = Union{Matrix,Base.ReshapedArray{<:Any,2,<:_VectorView}}

@inline function apply!!(cache::Matrix{T}, ::_OrCoexist{typeof(permutedims)},
                        A::_DenseMatrix) where {T}
    eltype(A) === T && size(cache) == reverse(size(A)) &&
        !Base.mightalias(cache, A) || return permutedims(A)
    for j in axes(A, 2), i in axes(A, 1)
        @inbounds cache[j, i] = A[i, j]
    end
    cache
end

# Copy between arrays of equal length that share no memory, one element at a
# time. With `copyto!` from a view, Enzyme's reverse pass allocates on every call
# on Julia 1.12 and 1.13: 240 and 160 bytes per copy in a ReactiveKernels gradient.
@inline function _copy_elements!(dest::Array, source)
    for i in 1:length(source)
        @inbounds dest[i] = source[i]
    end
    dest
end
@inline _copy_elements!(dest, source) = copyto!(dest, source)

apply!!(cache::_VectorCache, ::typeof(zeros), n::Integer) =
    (dest = _resize!(cache, n); fill!(dest, zero(eltype(dest))))
apply!!(cache::_VectorCache, ::typeof(ones), n::Integer) =
    (dest = _resize!(cache, n); fill!(dest, one(eltype(dest))))
apply!!(cache::_VectorCache, ::typeof(fill), v, n::Integer) =
    fill!(_resize!(cache, n), v)
apply!!(cache::_VectorCache, ::typeof(map), f::F, cs::Vararg{Any,N}) where {F,N} =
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
    dest = _destination(cache, n)
    any(a -> _unsafe_overlap(dest, a, n), inputs) && return _store_resized!(dest, map(f, inputs...))
    map!(f, _resize!(dest, n), c, cs...)
end
_map!(cache, f::F, cs::Vararg{Any,N}) where {F,N} = _store_resized!(cache, map(f, cs...))

# `sort`/`reverse` have no direct 2-buffer mutating form — copy into `cache`,
# then mutate `cache` in place with the `!` counterpart.
apply!!(cache::_VectorCache, ::typeof(sort), A; kwargs...) =
    sort!(_copyto_resized!(cache, A); kwargs...)
apply!!(cache::_VectorCache, ::typeof(reverse), A) =
    reverse!(_copyto_resized!(cache, A))

# `cumsum`/`cumprod`/`accumulate` have a genuine 2-buffer mutating form — no copy needed.
apply!!(cache::_VectorCache, ::typeof(cumsum), A; kwargs...) =
    (dest = _resize!(cache, length(A)); cumsum!(dest, A; kwargs...); dest)
apply!!(cache::_VectorCache, ::typeof(cumprod), A; kwargs...) =
    (dest = _resize!(cache, length(A)); cumprod!(dest, A; kwargs...); dest)
apply!!(cache::_VectorCache, ::typeof(accumulate), op::F, A; kwargs...) where {F} =
    (dest = _resize!(cache, length(A)); accumulate!(op, dest, A; kwargs...); dest)

# `collect`/`copy` skip the intermediate allocation the generic fallback would
# otherwise pay for (calling `f` first, then copying its result into `cache`).
apply!!(cache::_VectorCache, ::typeof(collect), itr) =
    _collect!(cache, itr, Base.IteratorSize(typeof(itr)))
_collect!(cache, itr, ::Union{Base.HasLength,Base.HasShape{1}}) =
    _copyto_resized!(cache, itr)
_collect!(cache, itr, _) = _store_resized!(cache, collect(itr))
apply!!(cache::_VectorCache, ::typeof(copy), A::AbstractVector) =
    _copyto_resized!(cache, A)
@inline function apply!!(cache::_VectorCache, ::typeof(copy), A::_VectorView)
    dest = _destination(cache, length(A))
    Base.mightalias(dest, A) && return _store_resized!(dest, copy(A))
    _copy_elements!(_resize!(dest, length(A)), A)
end

# Prepare the broadcast once: `broadcastable` can consume an iterator or run
# user code. Check its natural axes before materialize! can expand singleton
# dimensions to fill a destination left over from an earlier call.
@inline apply!!(cache::Union{AbstractArray,_Fixed}, ::typeof(broadcast), f::F, args::Vararg{Any,N}) where {F,N} =
    _broadcast!(cache, Broadcast.broadcasted(f, args...))
function _broadcast!(cache, bc)
    axes(cache) == axes(bc) || return Broadcast.materialize(bc)
    Broadcast.materialize!(cache, bc)
    cache
end
function _broadcast!(cache::_VectorCache, bc)
    ax = axes(bc)
    length(ax) > 1 && return Broadcast.materialize(bc)
    n = isempty(ax) ? 1 : length(first(ax))
    # Base protects reads during materialize!, too late if resizing changed
    # the inputs. Evaluate the prepared expression first in that case.
    dest = _destination(cache, n)
    if _unsafe_overlap(dest, bc, n)
        # An eager broadcast can already be a view into the cache.
        result = Base.unalias(dest, Broadcast.materialize(bc))
        Broadcast.materialize!(_resize!(dest, n), result)
    else
        Broadcast.materialize!(_resize!(dest, n), bc)
    end
    dest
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
function apply!!(cache::_VectorCache, ::typeof(getindex), A, idx::AbstractVector{<:Integer})
    dest = _destination(cache, length(idx))
    _gather_overlaps(dest, A, idx) && return _store_resized!(dest, A[idx])
    _resize!(dest, length(idx))
    for (i, j) in enumerate(idx)
        dest[i] = A[j]
    end
    dest
end
function apply!!(cache::_VectorCache, ::typeof(getindex), A, idx::AbstractVector{Bool})
    length(idx) == length(A) ||
        throw(DimensionMismatch("boolean gather mask has length $(length(idx)), expected $(length(A))"))
    n = count(idx)
    dest = _destination(cache, n)
    _gather_overlaps(dest, A, idx) && return _store_resized!(dest, A[idx])
    _resize!(dest, n)
    k = 0
    for (i, on) in enumerate(idx)
        on && (dest[k += 1] = A[i])
    end
    dest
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
function apply!!(cache::_VectorCache, ::typeof(getindex), A::AbstractMatrix,
                 i::Integer, idx::AbstractVector{<:Integer})
    checkbounds(A, Base.to_index(i), :)
    dest = _destination(cache, length(idx))
    _gather_overlaps(dest, A, idx) && return _store_resized!(dest, A[i, idx])
    _resize!(dest, length(idx))
    for (k, j) in enumerate(idx)
        dest[k] = A[i, j]
    end
    dest
end
function apply!!(cache::_VectorCache, ::typeof(getindex), A::AbstractMatrix,
                 i::Integer, idx::AbstractVector{Bool})
    length(idx) == size(A, 2) ||
        throw(DimensionMismatch("boolean gather mask has length $(length(idx)), expected $(size(A, 2))"))
    checkbounds(A, Base.to_index(i), :)
    n = count(idx)
    dest = _destination(cache, n)
    _gather_overlaps(dest, A, idx) && return _store_resized!(dest, A[i, idx])
    _resize!(dest, n)
    k = 0
    for (j, on) in enumerate(idx)
        on && (dest[k += 1] = A[i, j])
    end
    dest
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

# Products and solves need a cache of the result's size, so `apply_fixed!!`
# checks the size first. `x' * y` is a scalar, and operands without a rule here
# may have any result: both get the ordinary call.
apply_fixed!!(cache::AbstractVecOrMat, op::Union{typeof(*),typeof(\),typeof(/)}, A, B) =
    size(cache) == _result_size(op, A, B) ? apply!!(cache, op, A, B) : op(A, B)
_result_size(op, A, B) = nothing
_result_size(::typeof(*), A::AbstractMatrix, B::AbstractVector) = (size(A, 1),)
_result_size(::typeof(*), A::AbstractVecOrMat, B::AbstractMatrix) = (size(A, 1), size(B, 2))
_result_size(::typeof(*), ::Union{Adjoint{<:Any,<:AbstractVector},Transpose{<:Any,<:AbstractVector}},
             ::AbstractVector) = nothing
_result_size(::typeof(\), A::Union{AbstractMatrix,LU}, B::AbstractVecOrMat) =
    (size(A, 2), Base.tail(size(B))...)
_result_size(::typeof(/), A::AbstractMatrix, B::Union{AbstractMatrix,LU}) =
    (size(A, 1), size(B, 1))

# --- Random ------------------------------------------------------------------
# rand(n) / randn(n) → resize `cache` to `n`, then fill it in place.
apply!!(cache::_VectorCache, ::typeof(rand), n::Integer) =
    rand!(_resize!(cache, n))
apply!!(cache::_VectorCache, ::typeof(randn), n::Integer) =
    randn!(_resize!(cache, n))

# --- Statistics --------------------------------------------------------------
# quantile(v, p::AbstractVector) → a vector of quantiles, written into `cache`.
# quantile! needs mutable sorting storage; only the output cache is ours to
# mutate, so collect a private workspace as the allocating quantile call does.
apply!!(cache::_VectorCache, ::typeof(Statistics.quantile), v, p::AbstractVector) =
    (dest = _resize!(cache, length(p)); Statistics.quantile!(dest, collect(v), p); dest)

end # module
