# Changelog

## 0.1.19

- Dividing by a scalar or a `UniformScaling` (`A / s`, `s \ A`, `A / λI`, `λI \ A`)
  now fills every cache that the matching product fills, without allocating. Before,
  only `Symmetric` and `Hermitian` caches did, and every other one received a copy of
  a newly allocated result. On Julia 1.10, copying into a `Bidiagonal` cache also took
  time quadratic in its size. The exception is `s \ A` for a `Symmetric` or
  `Hermitian` `A`: Julia returns a `Matrix`, which fills only a dense cache.
- Multiplying by `Inf` or `NaN` and dividing by zero now keep the zeros that a
  structured matrix does not store, as Julia does. Before, `apply!!(C, *, Inf, D)`
  with a `Diagonal` `D` threw an `ArgumentError` for a `Diagonal` cache, and wrote
  `NaN` off the diagonal of a `Matrix`. The other structured matrices did the same.
- A vector or a `UniformScaling` times a `UniformScaling` returns the ordinary result
  instead of throwing a `MethodError`.

## 0.1.18

- With a `Diagonal`, `Bidiagonal`, `Tridiagonal`, `SymTridiagonal`, triangular or
  `UpperHessenberg` cache, `*`, `\`, `/` and `broadcast` now fill the cache only if
  Julia returns the result in the same wrapper, with the same element type and, for
  a `Bidiagonal`, on the same side. Any other call returns the ordinary result and
  leaves the cache untouched. Before, most such calls threw an `ArgumentError` or
  `MethodError`, some returned wrong numbers or a `Bidiagonal` on the wrong side,
  and a result of another element type was converted to the cache's. Calls that
  match still fill the cache as before.
- `broadcast` with a `Symmetric` or `Hermitian` cache returns the ordinary result,
  which is never one of these wrappers, instead of throwing.

## 0.1.17

- `apply!!` and `apply_fixed!!` now scale and divide `Symmetric` and `Hermitian`
  caches in place for `*` and `/` with a scalar or `UniformScaling` (real
  scalars for `Hermitian`) at zero allocations, writing only the stored
  triangle when the wrapper, triangle side (`uplo`), element type and backing
  storage match. Previously `apply!!(buffer, *, 2.0, A)` threw
  `ArgumentError: Cannot set a non-diagonal index in a symmetric/Hermitian
  matrix` via `LinearAlgebra.mul!`, and `A / 2.0` allocated a copy and could
  overwrite a cache with the opposite triangle.
- Any other `*`, `\` or `/` call whose cache is a `Symmetric` or `Hermitian`
  matrix (different triangle side, complex scalar on `Hermitian`, non-matching
  element type or wrapper, matrix product or solve) now returns the ordinary
  result and leaves the cache untouched instead of throwing.
- `apply_fixed!!` now reuses matching-size caches for scalar `A / s`, `s \ A`,
  and `UniformScaling` `*` and `/`.

## 0.1.16

- Both cache policies now protect reads through array wrappers that hide
  shared storage from Julia's alias check. For example, multiplying a
  `Diagonal` backed by the first column of the cache could use overwritten
  values for later columns.
- A scalar broadcast returns the scalar and leaves a zero-dimensional cache
  unchanged. Previously the call returned the cache instead.

## 0.1.15

- With a vector cache, `apply!!` and `apply_fixed!!` now return scalar and tuple
  results of `broadcast` unchanged and leave the cache untouched. Earlier versions
  converted those results to vectors. If you need a vector, pass a vector input
  such as `[1, 2]` in place of `(1, 2)`.

## 0.1.14

- `apply!!(cache, copy, A)` and `apply_fixed!!` copy a matrix, or an array of any
  other rank, into the cache and allocate nothing, as they already did for a
  vector. `A` can also be a view of an array or a reshaped view. Before, every
  such call made a new array: 1,808 bytes for a `100 × 2` matrix. The cache needs
  the size and element type of `A`. If it does not have them, or shares memory
  with `A`, the call still returns a new array and leaves the cache as it was.

## 0.1.13

- `apply!!(cache, sortperm, v)` sorts the positions in `cache` and allocates
  nothing. Before, the call ran `sortperm(v)`, which allocates about 16 KB for
  1,000 random numbers, and copied its result. The permutation is the same. Long
  random vectors take up to 1.5 times as long, sorted ones up to 4 times. A plain
  integer vector, a custom `lt` or `order`, and a cache that shares memory with
  `v` still allocate.

## 0.1.12

- `\` and `/` are as accurate as Julia's. They factored every square matrix with
  `lu`, which can lose most digits of a triangular one: 13 of 16 in the reported
  `L \ z`. A dense matrix with only zeros above or below its diagonal is now
  solved by substitution, as `A \ B` does. `Symmetric`, banded and other
  structured matrices use Julia's own solve too.
- Solves with a triangular or `Diagonal` matrix over dense storage run in the
  cache and allocate nothing. At `d = 100`, `apply!!(c, \, L, z)` allocated
  80,960 bytes.
- A cache of another element type than the solution's gets the ordinary result,
  converted. Before, the solve ran in the cache's precision.
- `X / L` with a zero on the diagonal of a triangular `L` returns infinite or
  `NaN` values, as in Julia. It threw a `SingularException` before.

## 0.1.11

- `sort`, `reverse`, `cumsum`, `cumprod`, `accumulate`, `quantile` and `*` give
  the ordinary result when the cache shares memory with an input. `S * x` into
  `x` returned zeros, `quantile(c, [0.5])` into `c` read only the first element
  of `c`, and a form that shrank the cache read a view past the end of its data.
  `\` and `/` are also safe with a cache that holds the factors of their `LU`
  operand, as it does after `F = lu!(c)`.
- `sort`, `reverse`, `cumsum`, `cumprod`, `accumulate` and `A[idx]` with a vector
  cache return what Base returns for a matrix, a tuple or an iterator. Before,
  they threw or returned a vector. These calls now resolve to the generic
  fallback, like `copy` of a matrix.
- `*` and `\` throw a `DimensionMismatch` for every cache of the wrong size
  before they write to it. A scalar times a `3 × 2` matrix used to fill a `2 × 3`
  cache with scrambled values, and other calls threw a `MethodError` or
  `BoundsError`, some after overwriting the cache. `x' * y` returns its scalar.
- `S \ b` throws when `b` has the wrong number of rows. With too few, the
  solution was computed from values left over in the cache.
- `apply_fixed!!` fills a cache of the right size for a scalar times an array.

## 0.1.10

- `apply!!` and `apply_fixed!!` reuse a matching dense cache for three more
  calls: unary `-` of an `Array`, a square `Matrix` plus a `UniformScaling`, and
  `permutedims` of a `Matrix` or of a contiguous `Vector` view reshaped to one.
  Unary minus can negate its input in place when that array is also the cache.
  For `A + λ * I` and `permutedims(A)`, a cache that shares memory with `A`
  stays unchanged and the call returns the ordinary result.
- `copy` of a contiguous `Vector` view copies element by element. With
  `copyto!` from a view, Enzyme's reverse pass allocates on every call: 240
  bytes per copy on Julia 1.12 and 160 on Julia 1.13 in a ReactiveKernels
  gradient, though none on Julia 1.10.
- ReactiveKernels 0.2.148 still defines these four methods itself. Both packages
  load together, and its methods win for the argument types it names.

## 0.1.9

- `apply_fixed!!(cache, f, args...)` is `apply!!` for a buffer whose length must
  not change. It writes into `cache` when the result fits and otherwise returns
  new storage, for every registered form. A buffer that an Enzyme gradient grew
  through `apply!!` kept a shadow of the old length, and the next gradient wrote
  past the shadow's end.
- A function without a registered form no longer resizes the cache. Its result
  is copied into a vector cache of the same length, and into a new vector
  otherwise. Dense `+` and `-` with mixed element types take this path too. A
  result that does not fit now costs a second allocation, so calls that
  alternate between lengths allocate about twice as much as before. Code that
  ignored the returned value and relied on such a cache growing must use the
  returned value.

## 0.1.8

- A call that no registered form covers, and a call with a `nothing` cache, is
  dispatched statically for more than 32 arguments too, with and without
  keywords. From 33 arguments on, Julia left the forwarding methods' splat of
  the arguments as a run-time dispatch. Results and the single generic method
  are unchanged.

## 0.1.7

- Dense addition and subtraction reuse the destination only when Julia infers
  the same concrete element type. Date differences and Boolean sums keep their
  ordinary result types even with a cache matching the inputs.
- Check both operand and cache dimensions before copying for square matrix
  and LU right division. A mismatch raises `DimensionMismatch` and leaves the
  cache unchanged.
- Preserve unread values in overlapping vector broadcasts, maps and gathers,
  including gathers where the indices share storage with the destination.
- Use the broadcast's own axes to decide whether to reuse a cache. A previous
  result's shape can no longer expand a singleton dimension.
- Keep the direct vector paths for `map` and `copy` on vector inputs. Other
  inputs retain Julia's result shape and dimension checks.

## 0.1.6

- Register dense-array addition and subtraction directly in MutatingFunctions,
  making the reusable-buffer forms available without ReactiveKernels. Binary
  `+`/`-` and addition of three or more arrays fill a destination of matching
  element type, rank and shape with `broadcast!`. A shape mismatch returns the
  ordinary arithmetic result without resizing or modifying the destination.
  Mixed types/ranks and structured arrays retain the generic fallback. The new
  registrations coexist with the older ReactiveKernels extension methods.

## 0.1.5

- Cached vector `broadcast` prepares its arguments once, then uses that same
  broadcast for sizing and filling the cache. Single-pass iterators now work,
  and generators and custom `broadcastable` methods are no longer evaluated
  twice. This also preserves RNG state when an iterator draws random values.
  Array broadcasts retain the allocation-free pre-sized path, and Base's
  eager broadcast results (such as range arithmetic) remain supported.

## 0.1.4

- Cached vector `map` stops at the shortest input, matching `map`, instead of
  returning stale or uninitialized tail entries. Non-array iterators and
  zero collections use Base's result and the usual copy fallback.
- Matrix gathers validate the scalar row even when the column index is empty or
  a mask selects no columns. Invalid rows now throw before resizing the cache;
  wrong-length masks retain their `DimensionMismatch` error.
- Cached `quantile` preserves its input instead of sorting caller-owned data.
  It collects a private sorting workspace, so this correction adds allocation
  proportional to the data size while continuing to reuse the output cache.
  Ranges and other collectable inputs now work as they do with `quantile`.
- Cached `collect` handles iterators without a known length through Base's
  allocating collection and the copy fallback. Sized one-dimensional inputs
  retain the direct cache-filling path; other result shapes pass through.
- Cached division delegates rectangular solves and non-LU operand families to
  the ordinary allocating operation, then copies array results into the
  pre-sized cache. Square matrices and LU factors retain their direct solve
  path. Scalar results pass through. Public signatures and the single generic
  forwarding-method identity are unchanged.

## 0.1.3

- `apply!!(cache::AbstractVector, broadcast, f, args...)` sizes `cache` to the
  length `broadcast(f, args...)` has, by broadcast's own rule: each argument's
  length along its first axis, where a length of 1 (or a scalar) stretches to
  the others. Before, the size was the longest array argument's length, and an
  `Int` as the first argument was taken for that length, so
  `apply!!(c, broadcast, +, 5, [1.0, 2.0])` resized `c` to 5 and threw a
  `DimensionMismatch`, also when `c` already had length 2. A length-0 argument
  now gives an empty result as `broadcast` does (it used to throw), and a
  `Tuple` or another iterable argument counts with its length instead of as a
  scalar. The pre-sized call still allocates nothing.

## 0.1.2

- Every call no registered form covers resolves to one generic `apply!!` method
  again, as in 0.1.0, so `which(apply!!, Tuple{C, typeof(f), argtypes...})` is
  `which(apply!!, Tuple{Any,Any,Vararg{Any}})` for any unregistered `f`. 0.1.1
  added one method per arity up to 8 beside it, so a call with 1-8 arguments
  resolved to another method. ReactiveKernels tells a registered form from the
  fallback by that identity, so with 0.1.1 it kept a cache buffer for every
  unregistered step: its non-allocating AD preparation threw (`Cannot convert`
  a lazy `Broadcasted` to the type of the first result), and a step whose first
  result was a view failed later with `resize!(::SubArray, ::Int)`.
- The two forwarding methods (`apply!!(nothing, f, args...)` and the generic
  fallback) and their keyword forms are each one `@generated` method, which
  Julia compiles for the exact types of the call, so they stay as type stable
  as in 0.1.1 and now also past 8 arguments.

## 0.1.1

- `apply!!` is now as type stable as the call it makes. Every method that passes
  a function or a variable number of arguments on (`apply!!(nothing, f, args...)`,
  the generic `apply!!(cache, f, args...)` fallback, and the registered `map`,
  `broadcast` and `accumulate` forms) gives them type parameters
  (`f::F, args::Vararg{Any,N}` with `where {F,N}`), and the `nothing` and generic
  methods also have one method per arity up to 8 arguments with a type parameter
  per argument, so Julia compiles each of them, and the keyword body it forwards
  to, for the call's concrete types, including arguments that are themselves
  functions or types. Before, these were compiled for `::Function`, `::Type` and,
  past a couple of arguments, `Vararg{Any}`, so the forwarded call was dispatched
  at run time (`Core._apply_iterate`) and ReactiveKernels refused the prepared
  program under `type_stability = :error`. Results and dispatch are unchanged.

## 0.1.0

- First version: the `apply!!` registry described in the README.
