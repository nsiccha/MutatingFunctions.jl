# Use the same operands and cache checks with and without the ReactiveKernels extension.
const arithmetic_calls = ((+, 2), (-, 2), (+, 3), (+, 4), (+, 9))
const arithmetic_shapes = ((), (3,), (2, 3), (2, 1, 3), (0,), (2, 0), (0, 2, 3))

function check_arithmetic_reuse(T, dims, op, n)
    args = ntuple(i -> fill(T(i), dims), n)
    before = map(copy, args)
    expected = op(args...)
    cache = fill(T(-1), dims)
    @test apply!!(cache, op, args...) === cache
    @test isequal(cache, expected)
    @test all(isequal.(args, before))
    @test isequal(apply!!(nothing, op, args...), expected)

    # Zero-dimensional arrays have only one shape.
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
