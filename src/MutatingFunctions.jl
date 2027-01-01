module MutatingFunctions

import LinearAlgebra
import LinearAlgebra: AbstractVecOrMat, Adjoint, Bidiagonal, Diagonal, Hermitian, LU,
    LowerTriangular, SymTridiagonal, Symmetric, Transpose, Tridiagonal, UniformScaling,
    UnitLowerTriangular, UnitUpperTriangular, UpperHessenberg, UpperTriangular, istril,
    istriu, ldiv!, lu, mul!, rdiv!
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
# Leave the overlap that Base sees to `copyto!`. Growing before the copy and
# shrinking after it never cuts such a source short. Copying every possible
# alias aside makes Enzyme's reverse pass allocate even when nothing overlaps.
function _copyto_resized!(cache, source)
    n = length(source)
    dest = _destination(cache, n)
    src = _protect_hidden_alias(dest, source)
    cache isa _Fixed && return copyto!(dest, src)
    length(dest) < n && resize!(dest, n)
    copyto!(dest, src)
    _resize!(dest, n)
end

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
@inline function _copy_elements!(dest::Array, source, indices=1:length(source))
    for i in indices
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

# Some wrappers do not expose their storage to Base.mightalias (e.g. Diagonal
# on Julia 1.12, triangular matrices on 1.10). Check each layer, keeping Base's
# checks for index arrays and its more precise answer for sibling views.
@inline _mightalias(cache, a) = Base.mightalias(cache, a)
@inline _mightalias(cache, F::LU) = _mightalias(cache, F.factors)
@inline _mightalias(cache::AbstractArray, a::AbstractArray) =
    Base.mightalias(cache, a) || _parents_mightalias(cache, a)
@inline function _parents_mightalias(cache, a)
    c, p = parent(cache), parent(a)
    c === cache && p === a && return false
    cache isa SubArray && a isa SubArray && c === p && return false
    _mightalias(c, p)
end

# Snapshot only the shared storage that Base's own copy routines miss.
@inline _protect_hidden_alias(cache, a) =
    a isa AbstractArray && _parents_mightalias(cache, a) && !Base.mightalias(cache, a) ? copy(a) : a

# A pointwise read of the same, unchanged array is safe. Other views may
# shift the read order or refer to the same storage more than once.
@inline _unsafe_overlap(cache, a, n) =
    !(cache === a && cache isa Union{StridedArray,BitArray} && length(cache) == n) &&
    _mightalias(cache, a)

# For a form that reads element `i` of its inputs no later than it writes element
# `i`: the array to write its `n` elements to, and whether writing (or resizing)
# would destroy input elements not read yet. If so, nothing was resized, and the
# form has to compute the ordinary result before it stores it.
@inline function _prepare_destination!(cache, n, inputs::Vararg{Any,N}) where {N}
    dest = _destination(cache, n)
    (@inline any(a -> _unsafe_overlap(dest, a, n), inputs)) && return dest, true
    _resize!(dest, n), false
end

# Only vectors always follow the shortest-input rule. Let map choose the
# result shape and check compatibility for other collections.
function _map!(cache, f::F, c::AbstractVector, cs::Vararg{AbstractVector,N}) where {F,N}
    dest, overlap = _prepare_destination!(cache, minimum(length, (c, cs...)), c, cs...)
    overlap ? _store_resized!(dest, map(f, c, cs...)) : map!(f, dest, c, cs...)
end
_map!(cache, f::F, cs::Vararg{Any,N}) where {F,N} = _store_resized!(cache, map(f, cs...))

# The forms below take vectors only. Of a matrix, a tuple or an iterator, `sort`,
# `reverse`, `cumsum`, `cumprod`, `accumulate` and `getindex` return another shape
# or type than a vector, or throw: those calls belong to the copy fallback.

# `sort`/`reverse` have no direct 2-buffer mutating form — copy into `cache`,
# then mutate `cache` in place with the `!` counterpart.
apply!!(cache::_VectorCache, ::typeof(sort), A::AbstractVector; kwargs...) =
    sort!(_copyto_resized!(cache, A); kwargs...)
apply!!(cache::_VectorCache, ::typeof(reverse), A::AbstractVector) =
    reverse!(_copyto_resized!(cache, A))

# `sortperm` orders equal elements by their position, so no two positions compare
# equal and every correct sort gives the same permutation. `QuickSort` needs no
# storage, while Base's default takes a second vector on most calls. An `alg`
# keyword still wins. Base counts a plain vector of few distinct integers instead
# of sorting it, which is 10 to 30 times faster for thousands of them, so a vector
# of integers is left to Base.
function apply!!(cache::_VectorCache, ::typeof(sortperm), A::AbstractVector; kwargs...)
    dest = _destination(cache, length(A))
    if !(eltype(dest) <: Integer) || (A isa Vector{<:Integer} && isempty(kwargs)) ||
       Base.has_offset_axes(dest, A) || _mightalias(dest, A)
        return _store_resized!(dest, sortperm(A; kwargs...))
    end
    sortperm!(_resize!(dest, length(A)), A; alg=_sortperm_alg(values(kwargs)), kwargs...)
end
# `QuickSort` reads past the end of the vector when an order is not strict, as with
# `lt = <=`. Base's default does not, so an order from the caller gets that one.
_sortperm_alg(kws) = haskey(kws, :lt) || haskey(kws, :order) ? Base.Sort.DEFAULT_UNSTABLE : QuickSort

# `cumsum`/`cumprod`/`accumulate` have a genuine 2-buffer mutating form — no copy needed.
function apply!!(cache::_VectorCache, ::typeof(cumsum), A::AbstractVector; kwargs...)
    dest, overlap = _prepare_destination!(cache, length(A), A)
    overlap ? _store_resized!(dest, cumsum(A; kwargs...)) : cumsum!(dest, A; kwargs...)
end
function apply!!(cache::_VectorCache, ::typeof(cumprod), A::AbstractVector; kwargs...)
    dest, overlap = _prepare_destination!(cache, length(A), A)
    overlap ? _store_resized!(dest, cumprod(A; kwargs...)) : cumprod!(dest, A; kwargs...)
end
function apply!!(cache::_VectorCache, ::typeof(accumulate), op::F, A::AbstractVector; kwargs...) where {F}
    dest, overlap = _prepare_destination!(cache, length(A), A)
    overlap ? _store_resized!(dest, accumulate(op, A; kwargs...)) : accumulate!(op, dest, A; kwargs...)
end

# `collect`/`copy` skip the intermediate allocation the generic fallback would
# otherwise pay for (calling `f` first, then copying its result into `cache`).
apply!!(cache::_VectorCache, ::typeof(collect), itr) =
    _collect!(cache, itr, Base.IteratorSize(typeof(itr)))
_collect!(cache, itr, ::Union{Base.HasLength,Base.HasShape{1}}) =
    _copyto_resized!(cache, itr)
_collect!(cache, itr, _) = _store_resized!(cache, collect(itr))
@inline apply!!(cache::_VectorCache, ::typeof(copy), A::AbstractVector) = _copy_vector!(cache, A)
_copy_vector!(cache, A) = _copyto_resized!(cache, A)
@inline function _copy_vector!(cache, A::_VectorView)
    dest, overlap = _prepare_destination!(cache, length(A), A)
    overlap ? _store_resized!(dest, copy(A)) : _copy_elements!(dest, A)
end

# What `copy` turns into an `Array`: an array, a view of one, or a reshaped view.
# A matrix, or an array of any other rank, fills a cache of its own size. A vector
# fits the first of these two methods and the one above, so it needs the second.
const _ArrayOrView{T,N} = Union{Array{T,N},SubArray{T,N,<:Array},
    Base.ReshapedArray{T,N,<:SubArray{<:Any,<:Any,<:Array}}}
@inline function apply!!(cache::Array{T,N}, ::typeof(copy), A::_ArrayOrView{<:Any,N}) where {T,N}
    eltype(A) === T && axes(cache) == axes(A) && !Base.mightalias(cache, A) || return copy(A)
    # `copyto!` also takes an array whose entries are not all defined, but from a
    # view it is several times slower than this loop.
    A isa Array ? copyto!(cache, A) : _copy_elements!(cache, A, eachindex(cache, A))
end
@inline apply!!(cache::Vector, ::typeof(copy), A::_ArrayOrView{<:Any,1}) = _copy_vector!(cache, A)

# Prepare the broadcast once: `broadcastable` can consume an iterator or run
# user code. Check its natural axes before materialize! can expand singleton
# dimensions to fill a destination left over from an earlier call.
@inline apply!!(cache::Union{AbstractArray,_Fixed}, ::typeof(broadcast), f::F, args::Vararg{Any,N}) where {F,N} =
    _broadcast!(cache, Broadcast.broadcasted(f, args...))
function _broadcast!(cache, bc)
    # A scalar and a zero-dimensional array both have empty axes.
    ndims(cache) > 0 && axes(cache) == axes(bc) && _holds(cache, bc) ||
        return Broadcast.materialize(bc)
    n = length(cache)
    _broadcast_into!(cache, bc, n, _unsafe_overlap(cache, bc, n))
end
# A tuple has one axis too. Only an array broadcast with one axis or an
# eager vector result (such as a range) can use a vector destination.
_broadcast!(::_VectorCache, bc) = Broadcast.materialize(bc)
function _broadcast!(cache::_VectorCache,
                     bc::Union{AbstractVector,Broadcast.Broadcasted{<:Broadcast.AbstractArrayStyle}})
    ax = axes(bc)
    length(ax) == 1 || return Broadcast.materialize(bc)
    n = length(first(ax))
    # Base protects reads during materialize!, too late if resizing changed
    # the inputs. Evaluate the prepared expression first in that case.
    dest, overlap = _prepare_destination!(cache, n, bc)
    _broadcast_into!(dest, bc, n, overlap)
end
@inline function _broadcast_into!(dest, bc, n, overlap)
    if overlap
        # An eager broadcast can already be a view into the cache.
        result = Base.unalias(dest, _protect_hidden_alias(dest, Broadcast.materialize(bc)))
        Broadcast.materialize!(_resize!(dest, n), result)
    else
        Broadcast.materialize!(dest, bc)
    end
    dest
end
# Inline the tuple walk so mixed operands in a fused broadcast need not
# be boxed on Julia 1.10.
@inline _unsafe_overlap(cache, bc::Broadcast.Broadcasted, n) =
    @inline any(a -> _unsafe_overlap(cache, a, n), bc.args)
# Ref(c, i) reads one element repeatedly. Ref(c) exposes the whole vector
# to the scalar function, which can read its elements in any order.
@inline _unsafe_overlap(cache, a::Base.RefArray, n) = _mightalias(cache, a.x)
@inline _unsafe_overlap(cache, a::Base.RefValue, n) = isassigned(a) && _mightalias(cache, a[])

# Linear and row gathers differ only in the scalar index before the selection.
# Keep the scalar reads: composing a view of a view with the indices allocates
# and can mix constant indices into a differentiable store under Enzyme.
apply!!(cache::_VectorCache, ::typeof(getindex), A::AbstractArray, idx::AbstractVector{<:Integer}) =
    _gather!(cache, A, (), idx)
apply!!(cache::_VectorCache, ::typeof(getindex), A::AbstractArray, mask::AbstractVector{Bool}) =
    _gather!(cache, A, (), _check_mask(mask, length(A)))
apply!!(cache::_VectorCache, ::typeof(getindex), A::AbstractMatrix,
        i::Integer, idx::AbstractVector{<:Integer}) =
    _gather!(cache, A, (i,), idx)
apply!!(cache::_VectorCache, ::typeof(getindex), A::AbstractMatrix,
        i::Integer, mask::AbstractVector{Bool}) =
    _gather!(cache, A, (i,), _check_mask(mask, size(A, 2)))

function _check_mask(mask, expected)
    length(mask) == expected ||
        throw(DimensionMismatch("boolean gather mask has length $(length(mask)), expected $expected"))
    mask
end

@inline function _gather!(cache, A, rows, idx)
    # Validate the row even when no columns were selected.
    isempty(rows) || checkbounds(A, Base.to_index(only(rows)), :)
    n = idx isa AbstractVector{Bool} ? count(idx) : length(idx)
    dest = _destination(cache, n)
    if _mightalias(dest, A) || _mightalias(dest, idx)
        return _store_resized!(dest, A[rows..., idx])
    end
    _gather_into!(_resize!(dest, n), A, rows, idx)
end

@inline function _gather_into!(dest, A, rows, idx)
    for (k, j) in enumerate(idx)
        dest[k] = A[rows..., j]
    end
    dest
end
@inline function _gather_into!(dest, A, rows, mask::AbstractVector{Bool})
    k = 0
    for (j, on) in enumerate(mask)
        on && (dest[k += 1] = A[rows..., j])
    end
    dest
end

# --- LinearAlgebra -----------------------------------------------------------
# Products and solves write an array result into a cache of exactly its size and
# never resize. For any other size, `apply!!` throws before it writes anything and
# `apply_fixed!!` returns the ordinary result. Both return a scalar as it is.
apply!!(cache::AbstractVecOrMat, ::typeof(*), A, B) = _apply_sized!(_mul!, cache, *, A, B)
apply!!(cache::AbstractVecOrMat, ::typeof(\), A, B) = _apply_sized!(_ldiv!, cache, \, A, B)
apply!!(cache::AbstractVecOrMat, ::typeof(/), A, B) = _apply_sized!(_rdiv!, cache, /, A, B)
apply_fixed!!(cache::AbstractVecOrMat, op::Union{typeof(*),typeof(\),typeof(/)}, A, B) =
    size(cache) == _result_size(op, A, B) ? apply!!(cache, op, A, B) : op(A, B)

@inline function _apply_sized!(form!::F, cache, op::G, A, B) where {F,G}
    dims = _result_size(op, A, B)
    dims === () && return op(A, B)
    dims === nothing || _check_size(cache, dims)
    _holds(cache, op, A, B) || return op(A, B)
    form!(cache, A, B)
end

# The size of the ordinary result: `()` for a scalar, and `nothing` for operands
# without a rule here, whose result may have any size.
_result_size(op, A, B) = nothing
_result_size(::typeof(*), A::AbstractMatrix, B::AbstractVector) = (size(A, 1),)
_result_size(::typeof(*), A::AbstractVecOrMat, B::AbstractMatrix) = (size(A, 1), size(B, 2))
_result_size(::typeof(*), ::Union{Adjoint{<:Any,<:AbstractVector},Transpose{<:Any,<:AbstractVector}},
             ::AbstractVector) = ()
_result_size(::typeof(*), ::Number, B::AbstractArray) = size(B)
_result_size(::typeof(*), A::AbstractArray, ::Number) = size(A)
_result_size(::typeof(*), ::UniformScaling, B::AbstractVecOrMat) = size(B)
_result_size(::typeof(*), A::AbstractMatrix, ::UniformScaling) = size(A)
_result_size(::typeof(*), ::Number, ::Number) = ()
_result_size(::typeof(\), A::Union{AbstractMatrix,LU}, B::AbstractVecOrMat) =
    (size(A, 2), Base.tail(size(B))...)
_result_size(::typeof(\), ::Number, B::AbstractArray) = size(B)
_result_size(::typeof(/), A::AbstractMatrix, B::Union{AbstractMatrix,LU}) =
    (size(A, 1), size(B, 1))
_result_size(::typeof(/), A::AbstractArray, ::Number) = size(A)
_result_size(::typeof(/), A::AbstractMatrix, ::UniformScaling) = size(A)

_check_size(cache, dims) =
    size(cache) == dims || throw(DimensionMismatch("cache size $(size(cache)) does not match result size $dims"))

const _Strided = Union{StridedMatrix,Adjoint{<:Any,<:StridedMatrix},Transpose{<:Any,<:StridedMatrix}}
const _HermOrSym = Union{Symmetric,Hermitian}
const _DenseHermParent = Union{_Strided,SubArray{<:Any,2,<:StridedArray},
    Base.ReshapedArray{<:Any,2,<:Union{StridedArray,SubArray{<:Any,<:Any,<:StridedArray}}}}

# A product reads its operands again after writing part of the result, so an
# operand that shares memory with the cache gives wrong numbers or an error from
# BLAS. A scalar multiple reads only the element it writes.
@inline function _mul!(cache, A, B)
    n = length(cache)
    overlap = A isa Number || B isa Number ?
        _unsafe_overlap(cache, A, n) || _unsafe_overlap(cache, B, n) :
        _mightalias(cache, A) || _mightalias(cache, B)
    overlap && return _copy_solution!(cache, A * B)
    mul!(cache, A, B)
    cache
end

# `Symmetric` and `Hermitian` forbid off-diagonal `setindex!`, so `LinearAlgebra.mul!`
# throws on them. Scale the stored triangle of their backing matrix when the wrapper,
# triangle side, element type and storage match; otherwise return the ordinary result
# and leave the cache untouched.
_mul!(cache::_HermOrSym, A, B) = A * B
_mul!(cache::Symmetric, s::Number, A::Symmetric) = _scale_herm_sym!(cache, *, s, A, Val(true))
_mul!(cache::Symmetric, A::Symmetric, s::Number) = _scale_herm_sym!(cache, *, s, A, Val(false))
_mul!(cache::Hermitian, s::Real, A::Hermitian) = _scale_herm_sym!(cache, *, s, A, Val(true))
_mul!(cache::Hermitian, A::Hermitian, s::Real) = _scale_herm_sym!(cache, *, s, A, Val(false))
_mul!(cache::Symmetric, J::UniformScaling, A::Symmetric) = _scale_herm_sym!(cache, *, J.λ, A, Val(true))
_mul!(cache::Symmetric, A::Symmetric, J::UniformScaling) = _scale_herm_sym!(cache, *, J.λ, A, Val(false))
_mul!(cache::Hermitian, J::UniformScaling{<:Real}, A::Hermitian) = _scale_herm_sym!(cache, *, J.λ, A, Val(true))
_mul!(cache::Hermitian, A::Hermitian, J::UniformScaling{<:Real}) = _scale_herm_sym!(cache, *, J.λ, A, Val(false))

@inline _scale_entry(::typeof(*), s, x, ::Val{true}) = s * x
@inline _scale_entry(::typeof(*), s, x, ::Val{false}) = x * s
@inline _scale_entry(::typeof(/), s, x, ::Val{false}) = x / s

@inline _scale_result_eltype(::typeof(*), ::Type{S}, ::Type{E}, ::Val{true}) where {S,E} =
    Base.promote_op(*, S, E)
@inline _scale_result_eltype(::typeof(*), ::Type{S}, ::Type{E}, ::Val{false}) where {S,E} =
    Base.promote_op(*, E, S)
@inline _scale_result_eltype(::typeof(/), ::Type{S}, ::Type{E}, ::Val{false}) where {S,E} =
    Base.promote_op(/, E, S)

@inline _scale_fallback(op::F, s, A, ::Val{true}) where {F} = op(s, A)
@inline _scale_fallback(op::F, s, A, ::Val{false}) where {F} = op(A, s)

@inline function _scale_herm_sym!(cache::_HermOrSym, op::F, s::S, A::_HermOrSym,
                                  left::Val) where {F,S<:Number}
    pc, pa = parent(cache), parent(A)
    T = eltype(pc)
    if cache.uplo != A.uplo || !(pc isa StridedMatrix) || !(pa isa _DenseHermParent) ||
       !(T <: Number) || !isconcretetype(T) ||
       _scale_result_eltype(op, S, eltype(A), left) !== T ||
       axes(pc) != axes(pa) || Base.has_offset_axes(pc, pa)
        return _scale_fallback(op, s, A, left)
    end
    if _unsafe_overlap(pc, pa, length(pc))
        return _copy_herm_sym_triangle!(cache, _scale_fallback(op, s, A, left))
    end
    _scale_triangle!(pc, pa, cache.uplo, cache isa Hermitian, op, s, left)
    cache
end

@inline function _scale_triangle!(pc, pa, uplo::Char, isherm::Bool, op::F, s, left::Val) where {F}
    n = size(pc, 1)
    if uplo == 'U'
        for j in 1:n
            @inbounds for i in 1:(j - 1)
                pc[i, j] = _scale_entry(op, s, pa[i, j], left)
            end
            @inbounds pc[j, j] = _scale_entry(op, s, isherm ? real(pa[j, j]) : pa[j, j], left)
        end
    else
        for j in 1:n
            @inbounds pc[j, j] = _scale_entry(op, s, isherm ? real(pa[j, j]) : pa[j, j], left)
            @inbounds for i in (j + 1):n
                pc[i, j] = _scale_entry(op, s, pa[i, j], left)
            end
        end
    end
    pc
end

@inline function _copy_herm_sym_triangle!(cache::_HermOrSym, result::_HermOrSym)
    pc, pr = parent(cache), parent(result)
    isherm = cache isa Hermitian
    n = size(pc, 1)
    if cache.uplo == 'U'
        for j in 1:n
            @inbounds for i in 1:(j - 1)
                pc[i, j] = pr[i, j]
            end
            @inbounds pc[j, j] = isherm ? real(pr[j, j]) : pr[j, j]
        end
    else
        for j in 1:n
            @inbounds pc[j, j] = isherm ? real(pr[j, j]) : pr[j, j]
            @inbounds for i in (j + 1):n
                pc[i, j] = pr[i, j]
            end
        end
    end
    cache
end
@inline _copy_herm_sym_triangle!(_, result) = result

# A solve takes the steps of Julia's `\` and `/`, so it is as accurate. What Julia
# solves in its result's own storage is solved in the cache: an `LU`, and a
# triangular or diagonal matrix over strided storage. A dense square matrix is
# factored first, unless it has only zeros above or below its diagonal: Julia
# then substitutes, where `lu` may exchange rows and lose most digits. Everything
# else is Julia's own solve, copied into the cache.
const _Solvable = Union{LU,Diagonal{<:Any,<:StridedVector},
    LowerTriangular{<:Any,<:_Strided},UnitLowerTriangular{<:Any,<:_Strided},
    UpperTriangular{<:Any,<:_Strided},UnitUpperTriangular{<:Any,<:_Strided}}

_ldiv!(cache, A, B) = _copy_solution!(cache, A \ B)
_ldiv!(cache, A::_Strided, B::AbstractVecOrMat) =
    _needs_lu(A) ? _ldiv!(cache, lu(A), B) : _copy_solution!(cache, A \ B)
function _ldiv!(cache, A::_Solvable, B::AbstractVecOrMat)
    _solves_in(cache, A, size(B, 1), Base.promote_op(\, eltype(A), eltype(B))) &&
        !_unsafe_overlap(cache, B, length(cache)) ||
        return _copy_solution!(cache, A \ B)
    ldiv!(cache, A, B)
    cache
end
_ldiv!(cache::_HermOrSym, A, B) = A \ B
_ldiv!(cache::_HermOrSym, A::_Strided, B::AbstractVecOrMat) = A \ B
_ldiv!(cache::_HermOrSym, A::_Solvable, B::AbstractVecOrMat) = A \ B

_rdiv!(cache, A, B) = _copy_solution!(cache, A / B)
_rdiv!(cache, A::AbstractMatrix, B::_Strided) =
    _needs_lu(B) ? _rdiv!(cache, A, lu(B)) : _copy_solution!(cache, A / B)
function _rdiv!(cache, A::AbstractMatrix, B::_Solvable)
    _solves_in(cache, B, size(A, 2), Base.promote_op(/, eltype(A), eltype(B))) &&
        !_unsafe_overlap(cache, A, length(cache)) ||
        return _copy_solution!(cache, A / B)
    copyto!(cache, A)
    rdiv!(cache, B)
    cache
end
_rdiv!(cache::_HermOrSym, A, B) = A / B
_rdiv!(cache::_HermOrSym, A::AbstractMatrix, B::_Strided) = A / B
_rdiv!(cache::_HermOrSym, A::AbstractMatrix, B::_Solvable) = A / B
_rdiv!(cache::Symmetric, A::Symmetric, s::Number) = _scale_herm_sym!(cache, /, s, A, Val(false))
_rdiv!(cache::Hermitian, A::Hermitian, s::Real) = _scale_herm_sym!(cache, /, s, A, Val(false))
_rdiv!(cache::Symmetric, A::Symmetric, J::UniformScaling) =
    iszero(J.λ) ? A / J : _scale_herm_sym!(cache, /, J.λ, A, Val(false))
_rdiv!(cache::Hermitian, A::Hermitian, J::UniformScaling{<:Real}) =
    iszero(J.λ) ? A / J : _scale_herm_sym!(cache, /, J.λ, A, Val(false))

# A structured matrix stores only some of its elements, so it can hold a result only
# if Julia returns that result in the same wrapper, and a `Bidiagonal` only if it is
# on the same side. For any other result the caller makes the ordinary call and
# leaves the cache as it was. `Symmetric` and `Hermitian` have their own forms above,
# and no broadcast returns them.
const _Triangular = Union{UpperTriangular,UnitUpperTriangular,LowerTriangular,UnitLowerTriangular}
const _Structured = Union{Diagonal,Bidiagonal,Tridiagonal,SymTridiagonal,_Triangular,UpperHessenberg}
for W in (:Diagonal, :Bidiagonal, :Tridiagonal, :SymTridiagonal, :UpperTriangular,
          :UnitUpperTriangular, :LowerTriangular, :UnitLowerTriangular, :UpperHessenberg)
    @eval _wrapper(::$W) = $W
end

_holds(cache, args...) = true
_holds(::_HermOrSym, bc) = false
@inline function _holds(cache::_Structured, op::F, A, B) where {F}
    R = Base.promote_op(op, typeof(A), typeof(B))
    _may_return(R, cache) && _full_storage(cache) || return false
    side = _side((A, B))
    R <: _wrapper(cache) && return !(cache isa Bidiagonal) || side == cache.uplo
    # Julia chooses between wrappers at run time. For a product, or a solve that can
    # use the cache, the sides of the `Bidiagonal` operands decide. Otherwise the
    # values do, and only the ordinary call can tell.
    side == _triangle(cache) && (op === (*) || (op === (\) ? A : B) isa _Solvable)
end
@inline function _holds(cache::_Structured, bc::Broadcast.Broadcasted)
    R = Base.promote_op(Broadcast.materialize, typeof(bc))
    # `isvalidstructbc` is Julia's own test, made on the values, of whether a
    # broadcast leaves everything outside the stored elements zero.
    _may_return(R, cache) && _full_storage(cache) &&
        LinearAlgebra.isvalidstructbc(cache, bc) || return false
    side = _side(bc)
    cache isa Bidiagonal && return side == cache.uplo && !isempty(cache)
    # `Bidiagonal`s on different sides give a `Tridiagonal`, on the same side they do not.
    side == 'X' || typeintersect(R, Bidiagonal) === Union{}
end
_holds(::_Structured, bc) = false   # an eager broadcast result, such as a range

# Whether a call inferred to return `R` can return the cache's wrapper, and if so
# always with the cache's element type.
@inline function _may_return(::Type{R}, cache) where {R}
    W = typeintersect(R, _wrapper(cache))
    W !== Union{} && W <: _wrapper(cache){eltype(cache)}
end

# A triangular or Hessenberg matrix can itself wrap a structured one.
_full_storage(cache) = true
_full_storage(cache::Union{_Triangular,UpperHessenberg}) = _is_full(parent(cache))
_is_full(A) = parent(A) === A || _is_full(parent(A))
_is_full(::Union{_Structured,_HermOrSym}) = false

# The side of all `Bidiagonal` operands: 'U', 'L', 'X' if they differ, ' ' without any.
_side(x) = ' '
_side(A::Bidiagonal) = A.uplo
@inline _side(bc::Broadcast.Broadcasted) = _side(bc.args)
_side(::Tuple{}) = ' '
@inline function _side(args::Tuple)
    a, b = _side(first(args)), _side(Base.tail(args))
    a == ' ' ? b : b == ' ' || a == b ? a : 'X'
end
_triangle(cache) = nothing
_triangle(::Union{UpperTriangular,UnitUpperTriangular,UpperHessenberg}) = 'U'
_triangle(::Union{LowerTriangular,UnitLowerTriangular}) = 'L'

_needs_lu(A) = size(A, 1) == size(A, 2) && !istril(A) && !istriu(A)

# Whether `F` can solve in the cache for a right-hand side of length `n`: `F` is
# `n × n`, the cache has the solution's element type `T`, and writing to it leaves
# `F` intact. A shorter right-hand side would be completed from the cache's old
# contents. After `F = lu!(c)`, `c` holds the factors. Such a cache takes the
# allocating solve: choosing here between `F` and a copy of it would make Enzyme
# ask for runtime activity.
@inline _solves_in(cache, F, n, ::Type{T}) where {T} =
    size(F, 1) == size(F, 2) == n && eltype(cache) === T && !_mightalias(cache, F)

function _copy_solution!(cache, result::AbstractArray)
    _check_size(cache, size(result))
    copyto!(cache, result)
    cache
end
_copy_solution!(_, result) = result

# --- Random ------------------------------------------------------------------
# rand(n) / randn(n) → resize `cache` to `n`, then fill it in place.
apply!!(cache::_VectorCache, ::typeof(rand), n::Integer) =
    rand!(_resize!(cache, n))
apply!!(cache::_VectorCache, ::typeof(randn), n::Integer) =
    randn!(_resize!(cache, n))

# --- Statistics --------------------------------------------------------------
# quantile(v, p::AbstractVector) → a vector of quantiles, written into `cache`.
# quantile! needs mutable sorting storage; only the output cache is ours to
# mutate, so collect a private workspace as the allocating quantile call does,
# before the cache is resized: it may hold the data.
function apply!!(cache::_VectorCache, ::typeof(Statistics.quantile), v, p::AbstractVector)
    workspace = collect(v)
    dest, overlap = _prepare_destination!(cache, length(p), p)
    overlap ? _store_resized!(dest, Statistics.quantile(workspace, p)) :
              Statistics.quantile!(dest, workspace, p)
end

end # module
