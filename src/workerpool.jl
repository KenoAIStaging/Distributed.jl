# This file is a part of Julia. License is MIT: https://julialang.org/license

"""
    AbstractWorkerPool

Supertype for worker pools such as [`WorkerPool`](@ref) and [`CachingPool`](@ref).
An `AbstractWorkerPool` should implement:
  - [`push!`](@ref) - add a new worker to the overall pool (available + busy)
  - [`put!`](@ref) - put back a worker to the available pool
  - [`take!`](@ref) - take a worker from the available pool (to be used for remote function execution)
  - [`wait`](@ref) - block until a worker is available
  - [`length`](@ref) - number of workers available in the overall pool
  - [`isready`](@ref) - return false if a `take!` on the pool would block, else true

The default implementations of the above (on a `AbstractWorkerPool`) require fields
  - `channel::Channel{Int}`
  - `workers::Set{Int}`
where `channel` contains free worker pids and `workers` is the set of all workers associated with this pool.
"""
abstract type AbstractWorkerPool end

mutable struct WorkerPool <: AbstractWorkerPool
    channel::Channel{Int}
    workers::Set{Int}
    ref::RemoteChannel

    WorkerPool(c::Channel, ref::RemoteChannel, workers::Set{Int}=Set{Int}()) = new(c, workers, ref)
end

# What the `ref` of a pool points to. Other processes can still use the pool when the process that owns
# it doesn't any more, so this keeps the contents. If it kept the pool itself, which has the `ref`,
# neither would ever be freed.
mutable struct OwnedPool
    const channel::Channel{Int}
    const workers::Set{Int}
    pool::WeakRef
end

function WorkerPool()
    wp = WorkerPool(Channel{Int}(typemax(Int)), RemoteChannel())
    put!(wp.ref, OwnedPool(wp.channel, wp.workers, WeakRef(wp)))
    wp
end

# The pool with this `ref`, in the process that owns it. Make it again if it has been garbage collected.
function owned_pool(ref::RemoteChannel)
    owned = fetch(ref)::OwnedPool
    @lock client_refs begin
        pool = owned.pool.value
        if pool === nothing
            pool = WorkerPool(owned.channel, ref, owned.workers)
            owned.pool = WeakRef(pool)
        end
        return pool::WorkerPool
    end
end

"""
    WorkerPool(workers::Union{Vector{Int},AbstractRange{Int}})

Create a `WorkerPool` from a vector or range of worker ids.

# Examples
```julia-repl
\$ julia -p 3

julia> WorkerPool([2, 3])
WorkerPool(Channel{Int64}(sz_max:9223372036854775807,sz_curr:2), Set([2, 3]), RemoteChannel{Channel{Any}}(1, 1, 6))

julia> WorkerPool(2:4)
WorkerPool(Channel{Int64}(sz_max:9223372036854775807,sz_curr:2), Set([4, 2, 3]), RemoteChannel{Channel{Any}}(1, 1, 7))
```
"""
function WorkerPool(workers::Union{Vector{Int},AbstractRange{Int}})
    pool = WorkerPool()
    foreach(w->push!(pool, w), workers)
    return pool
end

# On workers where this pool has been serialized to, instantiate with a dummy local channel.
WorkerPool(ref::RemoteChannel) = WorkerPool(Channel{Int}(1), ref)

function serialize(S::AbstractSerializer, pool::WorkerPool)
    # Allow accessing a worker pool from other processors. When serialized,
    # initialize the `ref` to point to self and only send the ref.
    # Other workers will forward all put!, take!, calls to the process owning
    # the ref (and hence the pool).
    Serialization.serialize_type(S, typeof(pool))
    serialize(S, pool.ref)
end

function deserialize(S::AbstractSerializer, t::Type{T}) where {T<:WorkerPool}
    ref = deserialize(S)
    # The process that owns the pool gets the pool itself.
    return ref.where == myid() && isready(ref) ? owned_pool(ref)::T : T(ref)
end

wp_local_push!(pool::AbstractWorkerPool, w::Int) = (push!(pool.workers, w); put!(pool.channel, w); pool)
wp_local_length(pool::AbstractWorkerPool) = length(pool.workers)
wp_local_isready(pool::AbstractWorkerPool) = isready(pool.channel)

function wp_local_put!(pool::AbstractWorkerPool, w::Int)
    # In case of default_worker_pool, the master is implicitly considered a worker, i.e.,
    # it is not present in pool.workers.
    # Confirm the that the worker is part of a pool before making it available.
    # Shielded, as waiting for the lock of the channel throws in a cancelled scope.
    w in pool.workers && Base.ScopedValues.@with(Base.CANCEL_TOKEN => nothing, put!(pool.channel, w))
    w
end

function wp_local_workers(pool::AbstractWorkerPool)
    if length(pool) == 0 && pool === default_worker_pool()
        return [1]
    else
        return collect(pool.workers)
    end
end

function wp_local_nworkers(pool::AbstractWorkerPool)
    if length(pool) == 0 && pool === default_worker_pool()
        return 1
    else
        return length(pool.workers)
    end
end

function wp_local_take!(pool::AbstractWorkerPool)
    # Find an active worker
    worker = 0
    while true
        if length(pool) == 0
            if pool === default_worker_pool()
                # No workers, the master process is used as a worker
                worker = 1
                break
            else
                throw(ErrorException("No active worker available in pool"))
            end
        end

        worker = take!(pool.channel)
        if id_in_procs(worker)
            break
        else
            delete!(pool.workers, worker) # Remove invalid worker from pool
        end
    end
    return worker
end

function wp_local_wait(pool::AbstractWorkerPool)
    wait(pool.channel)
    return nothing
end

function remotecall_pool(rc_f, f, pool::AbstractWorkerPool, args...; kwargs...)
    worker = take!(pool)
    try
        rc_f(f, worker, args...; kwargs...)
    finally
        put!(pool, worker)
    end
end

# Specialization for remotecall. We have to wait for the Future it returns
# before putting the worker back in the pool.
function remotecall_pool(rc_f::typeof(remotecall), f, pool::AbstractWorkerPool, args...; kwargs...)
    worker = take!(pool)
    x = try
        rc_f(f, worker, args...; kwargs...)
    catch
        put!(pool, worker)
        rethrow()
    end

    put_back_after(x, pool, worker)
    return x
end

# Run `f` in a task that goes on if the caller is interrupted.
shielded_task(f) = Base.ScopedValues.with(Base.CANCEL_TOKEN => nothing) do
    Threads.@spawn :samepool f()
end

# Put `worker` back once the call has ended, also if the scope of the caller is cancelled before.
function put_back_after(x::Future, pool::AbstractWorkerPool, worker)
    t = shielded_task() do
        try
            wait(x)
        catch # just wait, ignore errors here
        finally
            put!(pool, worker)
        end
    end
    errormonitor(t)
    return nothing
end

# Check if pool is local or remote and forward calls if required.
# NOTE: remotecall_fetch does it automatically, but this will be more efficient as
# it avoids the overhead associated with a local remotecall.

for (func, rt) = ((:length, Int), (:isready, Bool), (:workers, Vector{Int}), (:nworkers, Int), (:wait, Nothing))
    func_local = Symbol(string("wp_local_", func))
    @eval begin
        function ($func)(pool::WorkerPool)
            if pool.ref.where != myid()
                return remotecall_fetch(ref->($func_local)(owned_pool(ref)), pool.ref.where, pool.ref)::$rt
            else
                return ($func_local)(pool)
            end
        end

        # default impl
        ($func)(pool::AbstractWorkerPool) = ($func_local)(pool)
    end
end

function push!(pool::WorkerPool, w::Int)
    owner = pool.ref.where
    owner == myid() && return wp_local_push!(pool, w)
    return remotecall_fetch((ref, w)->wp_local_push!(owned_pool(ref), w), owner, pool.ref, w)
end
push!(pool::AbstractWorkerPool, w::Int) = wp_local_push!(pool, w)

# If a call through a pool is interrupted, its worker must not get lost, but the caller shouldn't have
# to wait for the owner of the pool either, which can be busy. So `take!` and `put!` call the owner in
# a task that goes on.

# If the caller doesn't wait any more, the owner must not take a worker that nobody would put back.
function take!(pool::WorkerPool)
    owner = pool.ref.where
    owner == myid() && return wp_local_take!(pool)
    f = ref -> cancellable_call(r -> wp_local_take!(owned_pool(r)), ref; needs_caller=true)
    w = worker_from_id(owner)::Worker
    oid = RRID()
    Base.@cancel_check  # before the task, which is shielded
    t = shielded_task(() -> call_fetch(f, w, (pool.ref,), (;); oid))
    try
        wait(t; throw=false)
    catch
        abandon_call(w, oid)
        # The owner may take a worker before it learns of this. If it doesn't, `t` fails.
        shielded_task(() -> put!(pool, fetch(t)::Int))
        rethrow()
    end
    istaskfailed(t) && throw(t.result)
    return t.result::Int
end
take!(pool::AbstractWorkerPool) = wp_local_take!(pool)

# This also works in a cancelled scope, because an interrupted call puts its worker back at the end.
function put!(pool::WorkerPool, w::Int)
    owner = pool.ref.where
    owner == myid() && return wp_local_put!(pool, w)
    f = (ref, w)->wp_local_put!(owned_pool(ref), w)
    t = shielded_task(() -> remotecall_fetch(f, owner, pool.ref, w))
    wait(t; throw=false)
    istaskfailed(t) && throw(t.result)
    return t.result
end
put!(pool::AbstractWorkerPool, w::Int) = wp_local_put!(pool, w)


"""
    remotecall(f, pool::AbstractWorkerPool, args...; kwargs...) -> Future

[`WorkerPool`](@ref) variant of `remotecall(f, pid, ....)`. Wait for and take a free worker from `pool` and perform a `remotecall` on it.

# Examples
```julia-repl
\$ julia -p 3

julia> wp = WorkerPool([2, 3]);

julia> A = rand(3000);

julia> f = remotecall(maximum, wp, A)
Future(2, 1, 6, nothing)
```
In this example, the task ran on pid 2, called from pid 1.
"""
remotecall(f, pool::AbstractWorkerPool, args...; kwargs...) = remotecall_pool(remotecall, f, pool, args...; kwargs...)


"""
    remotecall_wait(f, pool::AbstractWorkerPool, args...; kwargs...) -> Future

[`WorkerPool`](@ref) variant of `remotecall_wait(f, pid, ....)`. Wait for and take a free worker from `pool` and
perform a `remotecall_wait` on it.

# Examples
```julia-repl
\$ julia -p 3

julia> wp = WorkerPool([2, 3]);

julia> A = rand(3000);

julia> f = remotecall_wait(maximum, wp, A)
Future(3, 1, 9, nothing)

julia> fetch(f)
0.9995177101692958
```
"""
remotecall_wait(f, pool::AbstractWorkerPool, args...; kwargs...) = remotecall_pool(remotecall_wait, f, pool, args...; kwargs...)


"""
    remotecall_fetch(f, pool::AbstractWorkerPool, args...; kwargs...) -> result

[`WorkerPool`](@ref) variant of `remotecall_fetch(f, pid, ....)`. Waits for and takes a free worker from `pool` and
performs a `remotecall_fetch` on it.

# Examples
```julia-repl
\$ julia -p 3

julia> wp = WorkerPool([2, 3]);

julia> A = rand(3000);

julia> remotecall_fetch(maximum, wp, A)
0.9995177101692958
```
"""
remotecall_fetch(f, pool::AbstractWorkerPool, args...; kwargs...) = remotecall_pool(remotecall_fetch, f, pool, args...; kwargs...)

"""
    remote_do(f, pool::AbstractWorkerPool, args...; kwargs...) -> nothing

[`WorkerPool`](@ref) variant of `remote_do(f, pid, ....)`. Wait for and take a free worker from `pool` and
perform a `remote_do` on it.

Note that it's not possible to wait for the result of a `remote_do()` to finish
so the worker will immediately be put back in the pool (i.e. potentially causing
oversubscription).
"""
remote_do(f, pool::AbstractWorkerPool, args...; kwargs...) = remotecall_pool(remote_do, f, pool, args...; kwargs...)

const _default_worker_pool = Ref{Union{AbstractWorkerPool, Nothing}}(nothing)

"""
    default_worker_pool()

[`AbstractWorkerPool`](@ref) containing idle [`workers`](@ref) - used by `remote(f)` and [`pmap`](@ref)
(by default). Unless one is explicitly set via `default_worker_pool!(pool)`, the default worker pool is
initialized to a [`WorkerPool`](@ref).

# Examples
```julia-repl
\$ julia -p 3

julia> default_worker_pool()
WorkerPool(Channel{Int64}(sz_max:9223372036854775807,sz_curr:3), Set([4, 2, 3]), RemoteChannel{Channel{Any}}(1, 1, 4))
```
"""
function default_worker_pool()::AbstractWorkerPool
    # On workers retrieve the default worker pool from the master when accessed
    # for the first time
    if _default_worker_pool[] === nothing
        if myid() == 1
            _default_worker_pool[] = WorkerPool()
        else
            _default_worker_pool[] = remotecall_fetch(()->default_worker_pool(), 1)
        end
    end
    return _default_worker_pool[]::AbstractWorkerPool
end

"""
    default_worker_pool!(pool::AbstractWorkerPool)

Set a [`AbstractWorkerPool`](@ref) to be used by `remote(f)` and [`pmap`](@ref) (by default).
"""
function default_worker_pool!(pool::AbstractWorkerPool)
    _default_worker_pool[] = pool
end

"""
    remote([p::AbstractWorkerPool], f) -> Function

Return an anonymous function that executes function `f` on an available worker
(drawn from [`WorkerPool`](@ref) `p` if provided) using [`remotecall_fetch`](@ref).
"""
remote(f) = (args...; kwargs...)->remotecall_fetch(f, default_worker_pool(), args...; kwargs...)
remote(p::AbstractWorkerPool, f) = (args...; kwargs...)->remotecall_fetch(f, p, args...; kwargs...)

# What a call through a `CachingPool` sends for a function. The first call to a worker sends all of
# `f`, and the worker keeps it in `ref`. Later calls send `ref` and the globals that have changed.
mutable struct CachedFunction
    const f::Any
    const ref::RemoteChannel
    const part::SentPart  # what was sent for `f`, to find the globals that it uses
end

function serialize(s::ClusterSerializer, c::CachedFunction)
    if !haskey(s.cached_sent, c)
        s.cached_sent[c] = s.msg_number
        prev = switch_part(s, c.part)
        serialize(s, (c.f, c.ref))
        switch_part(s, prev)
    else
        serialize_type(s, CachedFunction)
        # Unlike other calls, this doesn't send unchanged values of bits types. They would replace
        # what the function has assigned on the worker, e.g. data that it has loaded there and
        # keeps in a global that is `nothing` here.
        syms = syms_2b_sent(s, c.part; resend_bits=false)
        serialize(s, syms)
        foreach(sym->serialize_global_from_main(s, sym), syms)
        serialize(s, c.ref)
    end
    nothing
end

function deserialize(s::ClusterSerializer, ::Type{CachedFunction})
    foreach(sym->deserialize_global_from_main(s, sym), deserialize(s))
    return deserialize(s)::RemoteChannel
end

mutable struct CachingPool <: AbstractWorkerPool
    channel::Channel{Int}
    workers::Set{Int}

    # Mapping between a tuple (worker_id, f) and what calls after the first one send for f
    map_obj2ref::IdDict{Tuple{Int, Function}, CachedFunction}

    function CachingPool()
        wp = new(Channel{Int}(typemax(Int)), Set{Int}(), IdDict{Tuple{Int, Function}, CachedFunction}())
        finalizer(clear!, wp)
        wp
    end
end

serialize(s::AbstractSerializer, cp::CachingPool) = throw(ErrorException("CachingPool objects are not serializable."))

"""
    CachingPool(workers::Vector{Int})

An implementation of an `AbstractWorkerPool`.
[`remote`](@ref), [`remotecall_fetch`](@ref),
[`pmap`](@ref) (and other remote calls which execute functions remotely)
benefit from caching the serialized/deserialized functions on the worker nodes,
especially closures (which may capture large amounts of data).

The remote cache is maintained for the lifetime of the returned `CachingPool` object.
To clear the cache earlier, use `clear!(pool)`.

For global variables, only the bindings are captured in a closure, not the data.
`let` blocks can be used to capture global data.

If a global variable under `Main` that a cached function uses has changed since it was last sent to
a worker, the next call sends the new value. One [`pmap`](@ref) looks for changes only in its first
call to each worker. Changes to data that is captured in a closure are only sent after the cache
has been cleared.

# Examples
```julia
const foo = rand(10^8);
wp = CachingPool(workers())
let foo = foo
    pmap(i -> sum(foo) + i, wp, 1:100);
end
```

The above would transfer `foo` only once to each worker.

"""
function CachingPool(workers::Vector{Int})
    pool = CachingPool()
    for w in workers
        push!(pool, w)
    end
    return pool
end

"""
    clear!(pool::CachingPool) -> pool

Removes all cached functions from all participating workers.
"""
function clear!(pool::CachingPool)
    for (_,c) in pool.map_obj2ref
        finalize(c.ref)
    end
    empty!(pool.map_obj2ref)
    pool
end

function exec_from_cache(rr::RemoteChannel, args...; kwargs...)
    # Don't wait for the function: it was stored before this call arrived, or it never will be.
    isready(rr) || error("the function of this call is not on process $(myid()): an earlier message " *
                         "with it could not be read, or its `CachingPool` has been cleared")
    fetch(rr)(args...; kwargs...)
end
# The first call with this function. `cache_function` has stored it.
exec_from_cache(f_ref::Tuple{Function, RemoteChannel}, args...; kwargs...) = f_ref[1](args...; kwargs...)
# Only if the worker is this process, see `serialize(::ClusterSerializer, ::CachedFunction)`.
exec_from_cache(c::CachedFunction, args...; kwargs...) = c.f(args...; kwargs...)

# If `msg` brings a function for `exec_from_cache`, store it. This runs before the next message is read.
cache_function(msg::AbstractMsg) = nothing
function cache_function(msg::Union{CallMsg, CallWaitMsg, RemoteDoMsg})
    if msg.f === exec_from_cache && msg.args[1] isa Tuple{Function, RemoteChannel}
        f, ref = msg.args[1]
        isready(ref) || put!(ref, f)
    end
    return nothing
end

cached_function(pool::CachingPool, worker::Int, f) = get!(pool.map_obj2ref, (worker, f)) do
    CachedFunction(f, RemoteChannel(worker), SentPart(false))
end

function remotecall_pool(rc_f, f, pool::CachingPool, args...; kwargs...)
    worker = take!(pool)
    try
        c = cached_function(pool, worker, f)
        rc_f(exec_from_cache, worker, c, args...; kwargs...)
    finally
        put!(pool, worker)
    end
end

# Specialization for remotecall. We have to wait for the Future it returns
# before putting the worker back in the pool.
function remotecall_pool(rc_f::typeof(remotecall), f, pool::CachingPool, args...; kwargs...)
    worker = take!(pool)
    x = try
        c = cached_function(pool, worker, f)
        rc_f(exec_from_cache, worker, c, args...; kwargs...)
    catch
        put!(pool, worker)
        rethrow()
    end

    put_back_after(x, pool, worker)
    return x
end
