# This file is a part of Julia. License is MIT: https://julialang.org/license

using Test, Distributed, Random, Serialization, Sockets
import Distributed: launch, manage

sharedir = normpath(joinpath(Sys.BINDIR, "..", "share"))
if parse(Bool, get(ENV, "JULIA_DISTRIBUTED_TESTING_STANDALONE", "false"))
    @test !startswith(pathof(Distributed), sharedir)
else
    @test startswith(pathof(Distributed), sharedir)
end

pathsep = Sys.iswindows() ? ";" : ":"

@test cluster_cookie() isa String

include(joinpath(Sys.BINDIR, "..", "share", "julia", "test", "testenv.jl"))

@test Distributed.extract_imports(:(begin; import Foo, Bar; let; using Baz; end; end)) ==
      Any[:(import Foo, Bar), :(using Baz)]

# Test a few "remote" invocations when no workers are present
@test remote(myid)() == 1
@test pmap(identity, 1:100) == [1:100...]
@test 100 == @distributed (+) for i in 1:100
        1
    end

addprocs_with_testenv(4)
@test nprocs() == 5

# distributed loading of packages

# setup
@everywhere begin
    old_act_proj = Base.ACTIVE_PROJECT[]
    pushfirst!(Base.LOAD_PATH, "@")
    Base.ACTIVE_PROJECT[] = joinpath(Sys.BINDIR, "..", "share", "julia", "test", "TestPkg")
end

# cause precompilation of TestPkg to avoid race condition
Base.compilecache(Base.identify_package("TestPkg"))

@everywhere using TestPkg
@everywhere using TestPkg

@everywhere begin
    Base.ACTIVE_PROJECT[] = old_act_proj
    popfirst!(Base.LOAD_PATH)
end

@everywhere using Test, Random, LinearAlgebra

id_me = myid()
id_other = filter(x -> x != id_me, procs())[rand(1:(nprocs()-1))]

# Test role
@everywhere using Distributed
@test Distributed.myrole() === :master
for wid = workers()
    wrole = remotecall_fetch(wid) do
        Distributed.myrole()
    end
    @test wrole === :worker
end

# Test remote()
let
    pool = default_worker_pool()

    count = 0
    count_condition = Condition()

    function remote_wait(c)
        @async_logerr begin
            count += 1
            remote(take!)(c)
            count -= 1
            notify(count_condition)
        end
        yield()
    end

    testchannels = [RemoteChannel() for i in 1:nworkers()]
    testcount = 0
    @test isready(pool) == true
    for c in testchannels
        @test count == testcount
        remote_wait(c)
        testcount += 1
    end
    @test count == testcount
    @test isready(pool) == false

    for c in testchannels
        @test count == testcount
        put!(c, "foo")
        testcount -= 1
        (count == testcount) || wait(count_condition)
        @test count == testcount
        @test isready(pool) == true
    end

    @test count == 0

    for c in testchannels
        @test count == testcount
        remote_wait(c)
        testcount += 1
    end
    @test count == testcount
    @test isready(pool) == false

    for c in reverse(testchannels)
        @test count == testcount
        put!(c, "foo")
        testcount -= 1
        (count == testcount) || wait(count_condition)
        @test count == testcount
        @test isready(pool) == true
    end

    @test count == 0
end

# Test Futures
function testf(id)
    f=Future(id)
    @test isready(f) == false
    @test f.v === nothing
    put!(f, :OK)
    @test isready(f) == true
    @test f.v !== nothing

    @test_throws ErrorException put!(f, :OK) # Cannot put! to a already set future
    @test_throws MethodError take!(f) # take! is unsupported on a Future

    @test fetch(f) === :OK
end

testf(id_me)
testf(id_other)

function poll_while(f::Function; timeout_seconds::Integer = 120)
    start_time = time_ns()
    while f()
        sleep(1)
        if ( ( time_ns() - start_time )/1e9 ) > timeout_seconds
            @error "Timed out" timeout_seconds
            return false
        end
    end
    return true
end

# Distributed GC tests for Futures
function test_futures_dgc(id)
    f = remotecall(myid, id)
    fid = remoteref_id(f)

    # remote value should be deleted after a fetch
    @test remotecall_fetch(k->(yield();haskey(Distributed.PGRP.refs, k)), id, fid) == true
    @test f.v === nothing
    @test fetch(f) == id
    @test f.v !== nothing
    yield(); # flush gc msgs
    @test poll_while(() -> remotecall_fetch(k->(yield();haskey(Distributed.PGRP.refs, k)), id, fid))

    # if unfetched, it should be deleted after a finalize
    f = remotecall(myid, id)
    fid = remoteref_id(f)
    @test remotecall_fetch(k->(yield();haskey(Distributed.PGRP.refs, k)), id, fid) == true
    @test f.v === nothing
    finalize(f)
    yield(); # flush gc msgs
    @test poll_while(() -> remotecall_fetch(k->(yield();haskey(Distributed.PGRP.refs, k)), id, fid))
end

test_futures_dgc(id_me)
test_futures_dgc(id_other)

# An operation must keep its reference alive: otherwise a GC while the owner
# looks up the value lets the finalizer delete it, and the operation waits on
# a freshly created, empty value forever.
# The reference is created inside the function so that nothing else keeps it alive.
owner_value_probe(rid) = (Distributed.lookup_ref(rid); GC.gc(); GC.gc(); haskey(Distributed.PGRP.refs, rid))
owner_value_survives_gc(::Type{T}, pid) where {T} = Distributed.call_on_owner(owner_value_probe, T(pid))
@test owner_value_survives_gc(Future, id_me)
@test owner_value_survives_gc(RemoteChannel, id_me)

# if sent to another worker, it should not be deleted till all references are fetched.
wid1 = workers()[1]
wid2 = workers()[2]
f = remotecall(myid, wid1)
fid = remoteref_id(f)

fstore = RemoteChannel(wid2)
put!(fstore, f)

@test fetch(f) == wid1
@test remotecall_fetch(k->haskey(Distributed.PGRP.refs, k), wid1, fid) == true
remotecall_fetch(r->(fetch(fetch(r)); yield()), wid2, fstore)
sleep(0.5) # to ensure that wid2 gc messages have been executed on wid1
@test remotecall_fetch(k->haskey(Distributed.PGRP.refs, k), wid1, fid) == false

# put! should release remote reference since it would have been cached locally
f = Future(wid1)
fid = remoteref_id(f)

# should not be created remotely till accessed
@test remotecall_fetch(k->haskey(Distributed.PGRP.refs, k), wid1, fid) == false
# create it remotely
isready(f)

@test remotecall_fetch(k->haskey(Distributed.PGRP.refs, k), wid1, fid) == true
put!(f, :OK)
@test poll_while(() -> remotecall_fetch(k->haskey(Distributed.PGRP.refs, k), wid1, fid))
@test fetch(f) === :OK

# a second put! throws, and doesn't store its value on the owner
for owner in (myid(), wid1), f in (put!(Future(owner), :OK), remotecall(() -> :OK, owner))
    @test fetch(f) === :OK
    owner_entry() = remotecall_fetch(k->haskey(Distributed.PGRP.refs, k), owner, remoteref_id(f))
    @test poll_while(owner_entry)
    @test_throws ErrorException("Future can be set only once") put!(f, :again)
    @test !owner_entry()
end

# But not before it is cached: until then, this process still needs the owner if the put! is
# interrupted, and so does a process that gets a copy of the Future meanwhile.
@testset "owner keeps the value during put!" for meanwhile in (:cancel, :interrupt, :send)
    f = Future(wid1)
    # the call of a put! that has been sent and waits for the reply
    waits_for_owner() = @lock Distributed.client_refs any(values(Distributed.PGRP.refs)) do rv
        rv.waitingfor == wid1 && !isempty(rv.c.cond_take)
    end
    mktempdir() do dir
        file = joinpath(dir, "continue")
        remote_do(wid1) do # without a yield, so that the owner doesn't handle the put! before
            while !isfile(file)
                Libc.systemsleep(0.01)
            end
        end
        source = Base.CancellationTokenSource()
        put_task = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
            @async put!(f, :OK)
        end
        try
            @test timedwait(waits_for_owner, 60) === :ok
            if meanwhile === :send
                f = remotecall(fetch, wid2, f)
            else
                meanwhile === :cancel ? Base.cancel!(source) :
                                        schedule(put_task, InterruptException(); error=true)
                @test_throws TaskFailedException wait(put_task)
            end
        finally
            touch(file)
        end
        fetch_task = @async fetch(f)
        @test timedwait(() -> istaskdone(fetch_task), 60) === :ok
        @test istaskdone(fetch_task) && fetch(fetch_task) === :OK
    end
end

# Unregistering this process from a Future's owner must not strand an owner call that
# another task already started on the same Future. The calls are parked before their owner
# lookup on a lock that `action` can re-enter from this task.
function with_parked_ops(action, f::Future, ops)
    owner_entry() = remotecall_fetch(k->haskey(Distributed.PGRP.refs, k), f.where, remoteref_id(f))
    l = f.where == myid() ? Distributed.client_refs : Distributed.worker_from_id(f.where).send_lock
    lock(l)
    ts = try
        ts = [@async op(f) for op in ops]
        yield()
        @test f.pins == length(ops)
        action()
        ts
    finally
        unlock(l)
    end
    @test timedwait(() -> all(istaskdone, ts), 60) === :ok
    @test f.pins == 0
    @test poll_while(owner_entry; timeout_seconds=10)
    return [istaskdone(t) ? fetch(t) : nothing for t in ts]
end
for owner in (myid(), wid1)
    # a local fetch would deadlock this harness if fetch held f.lock across its owner lookup
    for op in (wait, isready, fetch)
        local f = Future(owner)
        isready(f) # create the RemoteValue on the owner
        @test with_parked_ops(() -> put!(f, :OK), f, (op,)) ==
              [op === wait ? f : op === isready ? true : :OK]
    end

    let f = Future(owner)
        isready(f)
        @test with_parked_ops(() -> put!(f, :OK), f, (wait, isready, fetch)) == [f, true, :OK]
    end

    # adopting a cached copy, as deserializing a fetched Future does
    let f = Future(owner)
        remotecall_fetch(rid -> (put!(Distributed.lookup_ref(rid), :OK); nothing), owner, remoteref_id(f))
        @test with_parked_ops(f, (wait,)) do
            Future(owner, remoteref_id(f), Some(:OK))
            yield() # let the del_client of an eager unregistration be queued
            Distributed.flush_gc_msgs()
        end == [f]
        @test fetch(f) === :OK
    end
end

# A remote put! holds the Future's lock until the owner replies. A cached copy of the Future
# that the owner sends before that reply must not block the task that reads the reply.
# The owner orders the two by holding the lock for messages to us while it waits for the value.
let f = Future(wid1), started = RemoteChannel()
    t = remotecall(wid1, f, started, myid()) do f, started, caller
        @lock Distributed.worker_from_id(caller).send_lock begin
            put!(started, true)
            fetch(f)
            remote_do(identity, caller, f)
        end
    end
    take!(started)
    put_task = @async put!(f, :OK)
    @test timedwait(() -> istaskdone(put_task), 60) === :ok
    @test fetch(f) === :OK
    wait(t)
end

# Test this multiple times as races have been seen where `@spawn` was used over
# `@async`. Issue #124
max_attempts = 100
for i in 1:max_attempts
    let f = Future(wid1), fid = remoteref_id(f), fstore = RemoteChannel(wid2)
        # RemoteException should be thrown on a put! when another process has set the value

        put!(fstore, f) # send f to wid2
        put!(f, :OK) # set value from master

        @test remotecall_fetch(k->haskey(Distributed.PGRP.refs, k), wid1, fid) == true

        # fstore should be ready immediately, but races due to use of `@spawn` have caused
        # this to fail in the past. So we poll for readiness before the main test after this
        # which internally checks for `isready` to decide whether to error or not
        w = remotecall_fetch(wid2, fstore) do x
            timedwait(() -> isready(fetch(x)), 10)
        end
        w == :ok || @info "isready timed out on attempt $i (max $max_attempts)"
        @test w == :ok

        # This is the actual test. It should fail because the value is already set remotely
        testval = remotecall_fetch(wid2, fstore) do x
            try
                put!(fetch(x), :OK)
                return 0
            catch e
                if isa(e, RemoteException)
                    return 1
                else
                    rethrow()
                end
            end
        end
        testval == 1 || @info "test failed on attempt $i (max $max_attempts)"
        @test testval == 1
    end
end

# Issue number #25847
@everywhere function f25847(ref)
    fetch(ref)
    return true
end

f = remotecall_wait(identity, id_other, ones(10))
rrid = Distributed.RRID(f.whence, f.id)
remotecall_fetch(f25847, id_other, f)
@test BitSet([id_me]) == remotecall_fetch(()->Distributed.PGRP.refs[rrid].clientset, id_other)

remotecall_fetch(f25847, id_other, f)
@test BitSet([id_me]) == remotecall_fetch(()->Distributed.PGRP.refs[rrid].clientset, id_other)

finalize(f)
yield() # flush gc msgs
@test poll_while(() -> remotecall_fetch(chk_rrid->(yield(); haskey(Distributed.PGRP.refs, chk_rrid)), id_other, rrid))

# An interrupted call leaves no entry for its result, and the result creates none when it arrives
@everywhere [wid1] begin
    struct OnlyOnOwner end # a result of this type is an error for the caller
    late_task = Ref{Task}()
    const late_event = Base.Event(true)
end
@testset "result of an interrupted call" begin
    @testset for call in (remotecall_fetch, remotecall_wait), by_token in (true, false),
                 late_result in (:(:OK), :(error()), :(OnlyOnOwner()))
        f = @eval () -> (late_task[] = current_task(); wait(late_event); $late_result)
        entries() = @lock Distributed.client_refs collect(keys(Distributed.PGRP.refs))
        before = entries()
        source = Base.CancellationTokenSource()
        t = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
            @async call(f, wid1)
        end
        @test timedwait(() -> remotecall_fetch(() -> isassigned(late_task), wid1), 60) === :ok
        by_token ? Base.cancel!(source) : schedule(t, InterruptException(); error=true)
        @test_throws TaskFailedException wait(t)
        @test isempty(setdiff(entries(), before))
        # the reply to this arrives after the result
        remotecall_fetch(wid1) do
            notify(late_event)
            wait(late_task[]; throw=false)
            global late_task = Ref{Task}()
            nothing
        end
        @test isempty(setdiff(entries(), before))
    end
end

# Distributed GC tests for RemoteChannels
function test_remoteref_dgc(id)
    rr = RemoteChannel(id)
    put!(rr, :OK)
    rrid = remoteref_id(rr)

    # remote value should be deleted after finalizing the ref
    @test remotecall_fetch(k->(yield();haskey(Distributed.PGRP.refs, k)), id, rrid) == true
    @test fetch(rr) === :OK
    @test remotecall_fetch(k->(yield();haskey(Distributed.PGRP.refs, k)), id, rrid) == true
    finalize(rr)
    yield(); # flush gc msgs
    @test poll_while(() -> remotecall_fetch(k->(yield();haskey(Distributed.PGRP.refs, k)), id, rrid))
end
test_remoteref_dgc(id_me)
test_remoteref_dgc(id_other)

# A reference that arrives again after the GC cleared its old object, but before that
# object's finalizer ran, must survive the finalizer.
function collect_then_replace(mkref, replace)
    old = Ref{Any}(mkref())
    wr, rrid = WeakRef(old[]), remoteref_id(old[])
    r2 = lock(Distributed.client_refs) do # finalize_ref runs only once this is released
        old[] = nothing
        GC.gc()
        @test wr.value === nothing
        replace(rrid)
    end
    GC.gc()
    yield() # flush gc msgs
    return r2, rrid
end
has_ref(id, rrid) = remotecall_fetch(k -> (yield(); haskey(Distributed.PGRP.refs, k)), id, rrid)
function test_replaced_ref_dgc(id)
    rr, rrid = collect_then_replace(() -> (c = RemoteChannel(id); put!(c, :OK); c),
                                    rrid -> RemoteChannel{Channel{Any}}(id, rrid))
    @test has_ref(id, rrid)
    @test isready(rr)
    @test @lock(Distributed.client_refs, Distributed.client_refs.refs[rrid].value) === rr

    f, rrid = collect_then_replace(() -> remotecall(identity, id, :OK),
                                   rrid -> Future(id, rrid))
    @test has_ref(id, rrid)
    @test timedwait(() -> isready(f), 10) === :ok

    # a replacement that arrives with the value cached does not need the owner
    f, rrid = collect_then_replace(() -> remotecall(identity, id, :OK),
                                   rrid -> Future(id, rrid, Some(:OK)))
    @test poll_while(() -> has_ref(id, rrid))
    @test fetch(f) === :OK
end
test_replaced_ref_dgc(id_me)
test_replaced_ref_dgc(id_other)

# Same, for a replacement that got its value while an owner call is in flight: it still
# needs the owner until that call is done. The old object's finalizer is run explicitly, at
# the point where it would be stranding the call.
function test_replaced_pinned_future(id)
    rrid = Distributed.RRID()
    remotecall_fetch(rid -> (put!(Distributed.lookup_ref(rid), :OK); nothing), id, rrid)
    f = Future(id, rrid)
    old = Future((id, rrid.whence, rrid.id, nothing)) # unregistered, like a collected object
    @test with_parked_ops(f, (wait,)) do
        Future(id, rrid, Some(:OK))
        Distributed.finalize_ref(old)
        yield() # let a del_client be queued
        Distributed.flush_gc_msgs()
    end == [f]
end
test_replaced_pinned_future(id_me)
test_replaced_pinned_future(id_other)

# A finalizer that finds `client_refs` locked by another task must still unregister its
# reference once the lock is free, without waiting for another GC: under contention, that
# GC would find the lock taken again. `f` stays rooted, so no GC can be what finalizes it.
function test_finalize_while_locked(id)
    f = remotecall_wait(identity, id, :OK)
    rrid = remoteref_id(f)
    @test has_ref(id, rrid)
    locked, release = Threads.Event(), Threads.Event()
    t = @async lock(Distributed.client_refs) do
        notify(locked)
        wait(release)
    end
    wait(locked)
    finalize(f)
    @test f.where == id # deferred until the lock is free
    notify(release)
    wait(t)
    # the drainer writes `f.where` under the lock, possibly on another thread
    @test poll_while(() -> (@lock Distributed.client_refs f.where) != 0; timeout_seconds=10)
    @test poll_while(() -> has_ref(id, rrid); timeout_seconds=10)
end
test_finalize_while_locked(id_me)
test_finalize_while_locked(id_other)

# A finalizer can run in a cancelled scope. The message to the owner must still be sent, also if the
# task that sends it has to wait for a lock.
let f = remotecall_wait(identity, id_other, :OK), rrid = remoteref_id(f), source = Base.CancellationTokenSource()
    Base.cancel!(source)
    @lock Distributed.worker_from_id(id_other).msg_lock begin
        Base.ScopedValues.with(() -> finalize(f), Base.CANCEL_TOKEN => Base.CancellationToken(source))
        sleep(0.1)
    end
    @test poll_while(() -> has_ref(id_other, rrid); timeout_seconds=10)
end

# if sent to another worker, it should not be deleted till the other worker has also finalized.
let wid1 = workers()[1],
    wid2 = workers()[2],
    rr = RemoteChannel(wid1),
    rrid = remoteref_id(rr),
    fstore = RemoteChannel(wid2)

    put!(fstore, rr)

    # timedwait() is necessary because wid1 is asynchronously informed of
    # the existence of rr/rrid through the call to `put!(fstore, rr)`.
    @test timedwait(() -> remotecall_fetch(k -> haskey(Distributed.PGRP.refs, k), wid1, rrid), 10) === :ok

    finalize(rr) # finalize locally
    yield() # flush gc msgs

    @test timedwait(() -> remotecall_fetch(k -> haskey(Distributed.PGRP.refs, k), wid1, rrid), 10) === :ok

    remotecall_fetch(r -> (finalize(take!(r)); yield(); nothing), wid2, fstore) # finalize remotely
    sleep(0.5) # to ensure that wid2 messages have been executed on wid1
    @test poll_while(() -> remotecall_fetch(k -> haskey(Distributed.PGRP.refs, k), wid1, rrid))
end

# Tests for issue #23109 - should not hang.
f = @spawnat :any rand(1, 1)
Base.Experimental.@sync begin
    for _ in 1:10
        @async fetch(f)
    end
end

wid1, wid2 = workers()[1:2]
f = @spawnat wid1 rand(1,1)
Base.Experimental.@sync begin
    @async fetch(f)
    @async remotecall_fetch(()->fetch(f), wid2)
end


@test fetch(@spawnat id_other myid()) == id_other
@test (@fetchfrom id_other myid()) == id_other

pids=[]
for i in 1:nworkers()
    push!(pids, @fetch myid())
end
@test sort(pids) == sort(workers())


# test getindex on Futures and RemoteChannels
function test_indexing(rr)
    a = rand(5,5)
    put!(rr, a)
    @test rr[2,3] == a[2,3]
    @test rr[] == a
end

test_indexing(Future())
test_indexing(Future(id_other))
test_indexing(RemoteChannel())
test_indexing(RemoteChannel(id_other))

# Test ser/deser to non-ClusterSerializer objects.
function test_regular_io_ser(ref::Distributed.AbstractRemoteRef)
    io = IOBuffer()
    # Wrapping the ref in a Dict to exercise the case when the the
    # type parameter of the RemoteChannel is part of an outer type.
    # See #178
    serialize(io, Dict("ref" => ref))
    seekstart(io)
    ref2 = deserialize(io)["ref"]
    for fld in fieldnames(typeof(ref))
        v = getfield(ref2, fld)
        if isa(v, Number)
            @test v === zero(typeof(v))
        elseif fld === :lock
            @test v isa ReentrantLock
            @test !islocked(v)
        elseif v !== nothing
            error(string("Add test for field ", fld))
        end
    end
end

test_regular_io_ser(Future())
test_regular_io_ser(RemoteChannel())
test_regular_io_ser(RemoteChannel(() -> Channel{Bool}(1)))

# Test @distributed load balancing - all processors should get either M or M+1
# iterations out of the loop range for some M.
ids = @distributed((a,b)->[a;b], for i=1:7; myid(); end)
workloads = Int[sum(ids .== i) for i in 2:nprocs()]
@test maximum(workloads) - minimum(workloads) <= 1

# @distributed reduction should work even with very short ranges
@test @distributed(+, for i=1:2; i; end) == 3

@test_throws ArgumentError sleep(-1)
@test_throws ArgumentError timedwait(()->false, 0.1, pollint=-0.5)

# specify pids for pmap
@test sort(workers()[1:2]) == sort(unique(pmap(x->(sleep(0.1);myid()), WorkerPool(workers()[1:2]), 1:10)))

# Testing buffered  and unbuffered reads
# This large array should write directly to the socket
a = fill(1, 10^6)
@test a == remotecall_fetch((x)->x, id_other, a)

# Not a bitstype, should be buffered
s = [randstring() for x in 1:10^5]
@test s == remotecall_fetch((x)->x, id_other, s)

#large number of small requests
num_small_requests = 10000
@test fill(id_other, num_small_requests) == [remotecall_fetch(myid, id_other) for i in 1:num_small_requests]

# test parallel sends of large arrays from multiple tasks to the same remote worker
ntasks = 10
rr_list = [Channel(1) for x in 1:ntasks]

for rr in rr_list
    local rr
    let rr = rr
        @async try
            for i in 1:10
                a = rand(2*10^5)
                @test a == remotecall_fetch(x->x, id_other, a)
                yield()
            end
            put!(rr, :OK)
        catch
            put!(rr, :ERROR)
        end
    end
end

@test [fetch(rr) for rr in rr_list] == [:OK for x in 1:ntasks]

function test_channel(c)
    @test isopen(c) == true
    put!(c, 1)
    put!(c, "Hello")
    put!(c, 5.0)

    @test isready(c) == true
    @test isopen(c) == true
    @test fetch(c) == 1
    @test fetch(c) == 1   # Should not have been popped previously
    @test take!(c) == 1
    @test take!(c) == "Hello"
    @test fetch(c) == 5.0
    @test take!(c) == 5.0
    @test isready(c) == false
    @test isopen(c) == true
    close(c)
    @test isopen(c) == false
end

test_channel(Channel(10))
test_channel(RemoteChannel(()->Channel(10)))

c=Channel{Int}(1)
@test_throws MethodError put!(c, "Hello")

# test channel iterations
function test_iteration(in_c, out_c)
    t=@async for v in in_c
        put!(out_c, v)
    end

    @test isopen(in_c) == true
    put!(in_c, 1)
    @test take!(out_c) == 1
    put!(in_c, "Hello")
    close(in_c)
    @test take!(out_c) == "Hello"
    @test isopen(in_c) == false
    @test_throws InvalidStateException put!(in_c, :foo)
    yield()
    @test istaskdone(t) == true
end

test_iteration(Channel(10), Channel(10))
test_iteration(RemoteChannel(() -> Channel(10)), RemoteChannel(() -> Channel(10)))

@everywhere function test_iteration_take(ch)
    count = 0
    for x in ch
        count += 1
    end
    return count
end

@everywhere test_iteration_collect(ch) = length(collect(ch))

@everywhere function test_iteration_put(ch, total)
    for i in 1:total
        put!(ch, i)
    end
    close(ch)
end

let ch = RemoteChannel(() -> Channel(1))
    @async test_iteration_put(ch, 10)
    @test 10 == @fetchfrom id_other test_iteration_take(ch)
    ch = RemoteChannel(() -> Channel(1))
    @async test_iteration_put(ch, 10)
    @test 10 == @fetchfrom id_other test_iteration_collect(ch)
    # now reverse
    ch = RemoteChannel(() -> Channel(1))
    @spawnat id_other test_iteration_put(ch, 10)
    @test 10 == test_iteration_take(ch)
    ch = RemoteChannel(() -> Channel(1))
    @spawnat id_other test_iteration_put(ch, 10)
    @test 10 == test_iteration_collect(ch)
end

# Iteration throws the exception that the channel was closed with, whether that happened
# before or during the call of `iterate`. It ends after a plain `close` (JuliaLang/julia#50298)
@everywhere struct CloseError <: Exception end
@everywhere backing_channel(rc) = Distributed.lookup_ref(remoteref_id(rc)).c
@testset "iterate a closed RemoteChannel of process $owner" for owner in (id_me, id_other)
    close_with(rc, excp) = remotecall_fetch((rc, excp) -> close(backing_channel(rc), excp), owner, rc, excp)
    is_waiting(rc) = remotecall_fetch(rc -> !isempty(backing_channel(rc).cond_take.waitq), owner, rc)
    function outcome(rc)
        try
            iterate(rc)
        catch ex
            isa(ex, RemoteException) ? ex.captured.ex : ex
        end
    end
    @testset "$excp" for (excp, expected) in (
            InvalidStateException("closed", :closed) => nothing,
            InvalidStateException("broken", :broken) => InvalidStateException("broken", :broken),
            CloseError() => CloseError())
        rc = RemoteChannel(() -> Channel(1), owner)
        put!(rc, 1)
        close_with(rc, excp)
        @test outcome(rc) === (1, nothing)
        @test outcome(rc) === expected

        rc = RemoteChannel(() -> Channel(1), owner)
        t = @async outcome(rc)
        @test timedwait(() -> is_waiting(rc), 60) === :ok
        close_with(rc, excp)
        @test fetch(t) === expected
    end
    # That another channel was closed, which the producer read from, is an error, too
    rc = RemoteChannel(() -> Channel(1), owner)
    close_with(rc, RemoteException(CapturedException(InvalidStateException("closed", :closed), [])))
    @test_throws RemoteException iterate(rc)
end

# Test isempty(::RemoteChannel). This should not modify the underlying
# AbstractChannel, which Base's default implementation will do.
let
    chan = Channel(1)
    push!(chan, 1)
    remotechan = RemoteChannel(() -> chan)

    @test !isempty(remotechan)
    # Calling `isempty(remotechan)` shouldn't have modified `chan`
    @test !isempty(chan)
end

# make sure exceptions propagate when waiting on Tasks
@test_throws CompositeException (@sync (@async error("oops")))
try
    @sync begin
        for i in 1:5
            @async error(i)
        end
    end
    error("unexpected")
catch ex
    @test typeof(ex) == CompositeException
    @test length(ex) == 5
    @test typeof(ex.exceptions[1]) == TaskFailedException
    @test typeof(ex.exceptions[1].task.exception) == ErrorException
    # test start, next, and done
    for (i, i_ex) in enumerate(ex)
        @test i == parse(Int, i_ex.task.exception.msg)
    end
    # test showerror
    err_str = sprint(showerror, ex)
    err_one_str = sprint(showerror, ex.exceptions[1])
    @test err_str == err_one_str * "\n\n...and 4 more exceptions.\n"
end
@test sprint(showerror, CompositeException()) == "CompositeException()\n"

function test_remoteexception_thrown(expr)
    try
        expr()
        error("unexpected")
    catch ex
        @test typeof(ex) == RemoteException
        @test typeof(ex.captured) == CapturedException
        @test typeof(ex.captured.ex) == ErrorException
        @test ex.captured.ex.msg == "foobar"
    end
end

for id in [id_other, id_me]
    local id
    test_remoteexception_thrown() do
        remotecall_fetch(id) do
            throw(ErrorException("foobar"))
        end
    end
    test_remoteexception_thrown() do
        remotecall_wait(id) do
            throw(ErrorException("foobar"))
        end
    end
    test_remoteexception_thrown() do
        wait(remotecall(id) do
            throw(ErrorException("foobar"))
        end)
    end
end

# make sure the stackframe from the remote error can be serialized
let ex
    try
        remotecall_fetch(id_other) do
            @eval module AModuleLocalToOther
                foo() = throw(ErrorException("A.error"))
                foo()
            end
        end
    catch ex
    end
    @test (ex::RemoteException).pid == id_other
    @test ((ex.captured::CapturedException).ex::ErrorException).msg == "A.error"
    bt = ex.captured.processed_bt::Array{Any,1}
    @test length(bt) > 1
    frame, repeated = bt[1]::Tuple{Base.StackTraces.StackFrame, Int}
    @test frame.func === :foo
    @test frame.linfo === nothing
    @test repeated == 1
end

# pmap tests. Needs at least 4 processors dedicated to the below tests. Which we currently have
# since the distributed tests are now spawned as a separate set.

# Test all combinations of pmap keyword args.
pmap_args = [
                (:distributed, [:default, false]),
                (:batch_size, [:default,2]),
                (:on_error, [:default, e -> (e.msg == "foobar" ? true : rethrow())]),
                (:retry_delays, [:default, fill(0.001, 1000)]),
                (:retry_check, [:default, (s,e) -> (s,endswith(e.msg,"foobar"))]),
            ]

kwdict = Dict()
function walk_args(i)
    if i > length(pmap_args)
        kwargs = []
        for (k,v) in kwdict
            if v !== :default
                push!(kwargs, (k,v))
            end
        end

        data = 1:100

        testw = kwdict[:distributed] === false ? [1] : workers()

        if kwdict[:retry_delays] !== :default
            mapf = x -> iseven(myid()) ? error("notfoobar") : (x*2, myid())
            results_test = pmap_res -> begin
                results = [x[1] for x in pmap_res]
                pids = [x[2] for x in pmap_res]
                @test results == [2:2:200...]
                for p in testw
                    if isodd(p)
                        @test p in pids
                    else
                        @test !(p in pids)
                    end
                end
            end
        elseif kwdict[:on_error] === :default
            mapf = x -> (x*2, myid())
            results_test = pmap_res -> begin
                results = [x[1] for x in pmap_res]
                pids = [x[2] for x in pmap_res]
                @test results == [2:2:200...]
                for p in testw
                    @test p in pids
                end
            end
        else
            mapf = x -> iseven(x) ? error("foobar") : (x*2, myid())
            results_test = pmap_res -> begin
                w = testw
                for (idx,x) in enumerate(data)
                    if iseven(x)
                        @test pmap_res[idx] == true
                    else
                        @test pmap_res[idx][1] == x*2
                        @test pmap_res[idx][2] in w
                    end
                end
            end
        end

        try
            results_test(pmap(mapf, data; kwargs...))
        catch
            println("pmap executing with args : ", kwargs)
            rethrow()
        end

        return
    end

    kwdict[pmap_args[i][1]] = pmap_args[i][2][1]
    walk_args(i+1)

    kwdict[pmap_args[i][1]] = pmap_args[i][2][2]
    walk_args(i+1)
end

# Start test for various kw arg combinations
walk_args(1)

# The result is the same as without `batch_size`, whichever elements fail at first
@testset "pmap with batch_size if elements fail" begin
    @testset for c in (1:4, [1 2; 3 4], (1, 2, 3, 4)), fails in (iseven, isinteger)
        result = pmap(x -> fails(x) ? error("foobar") : x, c; on_error = e -> 0, batch_size = 2)
        expected = map(x -> fails(x) ? 0 : x, c)
        @test result == expected
        @test typeof(result) == typeof(expected)
    end

    attempts = [RemoteChannel(() -> Channel{Bool}(1)) for _ in 1:4]
    f = x -> isready(attempts[x]) ? x : (put!(attempts[x], true); error("first attempt"))
    result = pmap(f, 1:4; retry_delays = [0.1], batch_size = 2)
    @test result == 1:4
    @test result isa Vector{Int}
end

include(joinpath(Sys.BINDIR, "..", "share", "julia", "test", "generic_map_tests.jl"))
empty_pool = WorkerPool([myid()])
pmap_fallback = (f, c...) -> pmap(f, empty_pool, c...)
generic_map_tests(pmap_fallback)

# pmap with various types. Test for equivalence with map
run_map_equivalence_tests(pmap)
@test pmap(uppercase, "Hello World!") == map(uppercase, "Hello World!")


# Simple test for pmap throws error
let error_thrown = false
    try
        pmap(x -> x == 50 ? error("foobar") : x, 1:100)
    catch e
        @test e.captured.ex.msg == "foobar"
        error_thrown = true
    end
    @test error_thrown
end

# Test pmap with a generator type iterator
@test [1:100...] == pmap(x->x, Base.Generator(x->(sleep(0.0001); x), 1:100))

# Test pgenerate
n = 10
as = [rand(4,4) for i in 1:n]
bs = deepcopy(as)
cs = collect(Distributed.pgenerate(x->(sleep(rand()*0.1); svd(x)), bs))
svdas = map(svd, as)
for i in 1:n
    @test cs[i].U ≈ svdas[i].U
    @test cs[i].S ≈ svdas[i].S
    @test cs[i].V ≈ svdas[i].V
end

# Test that the default worker pool cycles through all workers
pmap(_->myid(), 1:nworkers())  # priming run
@test nworkers() == length(unique(pmap(_->myid(), 1:100)))

# Test same behaviour when executed on a worker
@test nworkers() == length(unique(remotecall_fetch(()->pmap(_->myid(), 1:100), id_other)))

# Same tests with custom worker pools.
wp = WorkerPool(workers())
@test nworkers() == length(unique(pmap(_->myid(), wp, 1:100)))
@test nworkers() == length(unique(remotecall_fetch(wp->pmap(_->myid(), wp, 1:100), id_other, wp)))
wp = WorkerPool(2:3)
@test sort(unique(pmap(_->myid(), wp, 1:100))) == [2,3]
@test fetch(remotecall(myid, wp)) in wp.workers
@test_throws RemoteException fetch(remotecall(error, wp))

# a pool that is sent back to the process that owns it
@test remotecall_fetch(identity, id_other, wp) === wp
w = take!(wp)
@test remotecall_fetch(remotecall_fetch, id_other, put!, id_me, wp, w) == w
@test timedwait(() -> Base.n_avail(wp.channel) == 2, 60) === :ok

# a pool that is still used here when the process that owns it has garbage collected it
let wp = remotecall_fetch(Core.eval, id_other, Main, :(WorkerPool([$id_other]))), rrid = remoteref_id(wp.ref)
    remotecall_fetch(GC.gc, id_other)
    @test length(wp) == 1
    @test take!(wp) == id_other
    remotecall_fetch(GC.gc, id_other)
    @test !isready(wp)
    put!(wp, id_other)
    @test remotecall_fetch(+, wp, 1, 1) == 2
    push!(wp, id_me)
    remotecall_fetch(GC.gc, id_other)
    @test sort(workers(wp)) == sort([id_me, id_other])
    @test remotecall_fetch(wp -> wp.workers, id_other, wp) == Set([id_me, id_other])
    # it is freed when nobody uses it any more
    finalize(wp.ref)
    @test poll_while(() -> (remotecall_fetch(GC.gc, id_other); has_ref(id_other, rrid)))
end

# wait on worker pool
wp = WorkerPool(2:2)
w = take!(wp)

# local call to _wait
@test !isready(wp)
t = @async wait(wp)
@test !istaskdone(t)
put!(wp, w)
status = timedwait(() -> istaskdone(t), 10)
@test status == :ok

# remote call to _wait
take!(wp)
@test !isready(wp)
f = @spawnat w wait(wp)
@test !isready(f)
put!(wp, w)
status = timedwait(() -> isready(f), 10)
@test status == :ok

# CachingPool tests
wp = CachingPool(workers())
@test [1:100...] == pmap(x->x, wp, 1:100)
@test fetch(remotecall(myid, wp)) in wp.workers
@test_throws RemoteException fetch(remotecall(error, wp))

clear!(wp)
@test length(wp.map_obj2ref) == 0

# default_worker_pool! tests
wp_default = Distributed.default_worker_pool()
try
    local wp = CachingPool(workers())
    Distributed.default_worker_pool!(wp)
    @test [1:100...] == pmap(x->x, wp, 1:100)
    @test !isempty(wp.map_obj2ref)
    clear!(wp)
    @test isempty(wp.map_obj2ref)
finally
    Distributed.default_worker_pool!(wp_default)
end

# The below block of tests are usually run only on local development systems, since:
# - tests which print errors
# - addprocs tests are memory intensive
# - ssh addprocs requires sshd to be running locally with passwordless login enabled.
# The test block is enabled by defining env JULIA_TESTFULL=1

DoFullTest = Base.get_bool_env("JULIA_TESTFULL", false)

if DoFullTest
    println("Testing exception printing on remote worker from a `remote_do` call")
    println("Please ensure the remote error and backtrace is displayed on screen")

    remote_do(id_other) do
        throw(ErrorException("TESTING EXCEPTION ON REMOTE DO. PLEASE IGNORE"))
    end
    sleep(0.5)  # Give some time for the above error to be printed

    println("\n\nThe following 'invalid connection credentials' error messages are to be ignored.")
    all_w = workers()
    # Test sending fake data to workers. The worker processes will print an
    # error message but should not terminate.
    for w in Distributed.PGRP.workers
        if isa(w, Distributed.Worker)
            local s = connect(w.config.host, w.config.port)
            write(s, randstring(32))
        end
    end
    @test workers() == all_w
    @test all([p == remotecall_fetch(myid, p) for p in all_w])

if Sys.isunix() # aka have ssh
    function test_n_remove_pids(new_pids)
        for p in new_pids
            w_in_remote = sort(remotecall_fetch(workers, p))
            try
                @test intersect(new_pids, w_in_remote) == new_pids
            catch
                print("p       :     $p\n")
                print("newpids :     $new_pids\n")
                print("w_in_remote : $w_in_remote\n")
                print("intersect   : $(intersect(new_pids, w_in_remote))\n\n\n")
                rethrow()
            end
        end

        remotecall_fetch(rmprocs, 1, new_pids)
    end

    print("\n\nTesting SSHManager. A minimum of 4GB of RAM is recommended.\n")
    print("Please ensure: \n")
    print("1) sshd is running locally with passwordless login enabled.\n")
    print("2) Env variable USER is defined and is the ssh user.\n")
    print("3) Port 9300 is not in use.\n")

    sshflags = `-o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no -o LogLevel=ERROR `
    #Issue #9951
    hosts=[]
    localhost_aliases = ["localhost", string(getipaddr()), "127.0.0.1"]
    num_workers = parse(Int,(get(ENV, "JULIA_ADDPROCS_NUM", "9")))

    for i in 1:(num_workers/length(localhost_aliases))
        append!(hosts, localhost_aliases)
    end

    print("\nTesting SSH addprocs with $(length(hosts)) workers...\n")
    new_pids = addprocs_with_testenv(hosts; sshflags=sshflags)
    @test length(new_pids) == length(hosts)
    test_n_remove_pids(new_pids)

    print("\nMixed ssh addprocs with :auto\n")
    new_pids = addprocs_with_testenv(["localhost", ("127.0.0.1", :auto), "localhost"]; sshflags=sshflags)
    @test length(new_pids) == (2 + Sys.CPU_THREADS)
    test_n_remove_pids(new_pids)

    print("\nMixed ssh addprocs with numeric counts\n")
    new_pids = addprocs_with_testenv([("localhost", 2), ("127.0.0.1", 2), "localhost"]; sshflags=sshflags)
    @test length(new_pids) == 5
    test_n_remove_pids(new_pids)

    print("\nssh addprocs with tunnel\n")
    new_pids = addprocs_with_testenv([("localhost", num_workers)]; tunnel=true, sshflags=sshflags)
    @test length(new_pids) == num_workers
    test_n_remove_pids(new_pids)

    print("\nssh addprocs with tunnel (SSH multiplexing)\n")
    new_pids = addprocs_with_testenv([("localhost", num_workers)]; tunnel=true, multiplex=true, sshflags=sshflags)
    @test length(new_pids) == num_workers
    controlpath = joinpath(homedir(), ".ssh", "julia-$(ENV["USER"])@localhost:22")
    @test issocket(controlpath)
    test_n_remove_pids(new_pids)
    @test :ok == timedwait(()->!issocket(controlpath), 10.0; pollint=0.5)

    print("\nAll supported formats for hostname\n")
    h1 = "localhost"
    user = ENV["USER"]
    h2 = "$user@$h1"
    h3 = "$h2:22"
    h4 = "$h3 $(string(getipaddr()))"
    h5 = "$h4:9300"

    new_pids = addprocs_with_testenv([h1, h2, h3, h4, h5]; sshflags=sshflags)
    @test length(new_pids) == 5
    test_n_remove_pids(new_pids)

    print("\nkeyword arg exename\n")
    for exename in [`$(joinpath(Sys.BINDIR, Base.julia_exename()))`, "$(joinpath(Sys.BINDIR, Base.julia_exename()))"]
        for addp_func in [()->addprocs_with_testenv(["localhost"]; exename=exename, exeflags=test_exeflags, sshflags=sshflags),
                          ()->addprocs_with_testenv(1; exename=exename, exeflags=test_exeflags)]

            local new_pids = addp_func()
            @test length(new_pids) == 1
            test_n_remove_pids(new_pids)
        end
    end

end # unix-only
end # full-test

let t = @task 42
    schedule(t, ErrorException(""), error=true)
    @test_throws TaskFailedException(t) Base.wait(t)
end

# issue #8207
let A = Any[]
    @distributed (+) for i in (push!(A,1); 1:2)
        i
    end
    @test length(A) == 1
end

# issue #13168
function f13168(n)
    val = 0
    for i = 1:n
        val += sum(rand(n, n)^2)
    end
    return val
end
let t = schedule(@task f13168(100))
    @test t.state === :runnable
    @test t.queue !== nothing
    @test_throws ErrorException schedule(t)
    yield()
    @test t.state === :done
    @test t.queue === nothing
    @test_throws ErrorException schedule(t)
    @test isa(fetch(t), Float64)
end

# issue #13122
@test remotecall_fetch(identity, workers()[1], C_NULL) === C_NULL

# issue #11062
function t11062()
    @async v11062 = 1
    v11062 = 2
end

@test t11062() == 2

# issue #15406
v15406 = remotecall_wait(() -> 1, id_other)
fetch(v15406)
remotecall_wait(fetch, id_other, v15406)


# issue #43396
# Covers the remote fetch where the value returned is `nothing`
# May be caused by attempting to unwrap a non-`Some` type with `something`
# `call_on_owner` ref fetches return values not wrapped in `Some`
# and have to be returned directly
@test nothing === fetch(remotecall(() -> nothing, workers()[1]))
@test 10 === fetch(remotecall(() -> 10, workers()[1]))


# Test various forms of remotecall* invocations

@everywhere f_args(v1, v2=0; kw1=0, kw2=0) = v1+v2+kw1+kw2

function test_f_args(result, args...; kwargs...)
    @test fetch(remotecall(args...; kwargs...)) == result
    @test fetch(remotecall_wait(args...; kwargs...)) == result
    @test remotecall_fetch(args...; kwargs...) == result

    # A visual test - remote_do should NOT print any errors
    remote_do(args...; kwargs...)
end

for tid in [id_other, id_me, default_worker_pool()]
    test_f_args(1, f_args, tid, 1)
    test_f_args(3, f_args, tid, 1, 2)
    test_f_args(5, f_args, tid, 1; kw1=4)
    test_f_args(13, f_args, tid, 1; kw1=4, kw2=8)
    test_f_args(15, f_args, tid, 1, 2; kw1=4, kw2=8)
end

# Test remote_do
f=Future(id_me)
remote_do(fut->put!(fut, myid()), id_me, f)
@test fetch(f) == id_me

f=Future(id_other)
remote_do(fut->put!(fut, myid()), id_other, f)
@test fetch(f) == id_other

# Github issue #29932
rc_unbuffered = RemoteChannel(()->Channel{Vector{Float64}}(0))
@test eltype(rc_unbuffered) == Vector{Float64}

@async begin
    # Trigger direct write (no buffering) of largish array
    array_sz = Int(Base.SZ_UNBUFFERED_IO/8) + 1
    largev = zeros(array_sz)
    for i in 1:10
        largev[1] = float(i)
        put!(rc_unbuffered, largev)
    end
end

@test remotecall_fetch(rc -> begin
        for i in 1:10
            take!(rc)[1] != float(i) && error("Failed")
        end
        return :OK
    end, id_other, rc_unbuffered) === :OK

# github issue 33972
rc_unbuffered_other = RemoteChannel(()->Channel{Int}(0), id_other)
close(rc_unbuffered_other)
try; take!(rc_unbuffered_other); catch; end
@test !remotecall_fetch(rc -> islocked(Distributed.lookup_ref(remoteref_id(rc)).synctake.cond_take),
                        id_other, rc_unbuffered_other)

# The same two issues with a store of another type
@everywhere struct WrappedChannel{T} <: AbstractChannel{T}
    c::Channel{T}
end
@everywhere Base.put!(w::WrappedChannel, v) = put!(w.c, v)
@everywhere Base.take!(w::WrappedChannel) = take!(w.c)
@everywhere Base.close(w::WrappedChannel) = close(w.c)
@everywhere Base.isready(w::WrappedChannel) = isready(w.c)
let rc = RemoteChannel(() -> WrappedChannel(Channel{Vector{Int}}(0)))
    a = zeros(Int, 10^5)
    for i in 1:10
        value = remotecall(rc -> take!(rc)[end], id_other, rc)
        put!(rc, fill!(a, i))
        fill!(a, 0)
        @test fetch(value) == i
    end
    close(rc)
    @test_throws RemoteException remotecall_fetch(take!, id_other, rc)
    @test !islocked(Distributed.lookup_ref(remoteref_id(rc)).synctake)
end

# A local put! waits until its value is sent (issue #29932), but not for other remote tasks
# that wait for a value: they may need the next put!
@testset "put! on an unbuffered RemoteChannel while several tasks wait in take!" begin
    # The calls of the worker arrive here in this order, so all wait when this returns
    function start_remote_takes(rc, n)
        takes = [remotecall(take!, id_other, rc) for _ in 1:n]
        remotecall_fetch(+, id_other, 1, 1)
        return takes
    end
    is_done(task) = timedwait(() -> istaskdone(task), 60) === :ok

    rc = RemoteChannel(() -> Channel{Int}(0))
    takes = start_remote_takes(rc, 3)
    for i in 1:3
        @test is_done(@async put!(rc, i))
    end
    @test sort(fetch.(takes)) == 1:3

    rc = RemoteChannel(() -> Channel{Int}(0))
    local_take = @async take!(rc)
    yield()
    takes = start_remote_takes(rc, 1)
    @test is_done(@async put!(rc, 1))
    @test fetch(local_take) == 1
    @test is_done(@async put!(rc, 2))
    @test fetch(only(takes)) == 2
end

# If the caller of a remote take! doesn't wait any more, the next value is for others. An interrupted
# put! stores nothing. But if its caller has exited, others can still use the value.
@testset "take! and put! whose caller is gone" begin
    function test_next_value(rc, producer)
        is_there = timedwait(() -> isready(rc), 60) === :ok
        @test is_there
        if is_there
            @test take!(rc) == 1
            @test timedwait(() -> isready(producer), 60) === :ok
        end
    end

    # Test that the only worker of the pool is there, and take it
    function test_pool(pool)
        t = @async take!(pool)
        is_there = timedwait(() -> istaskdone(t), 60) === :ok
        @test is_there
        is_there || put!(pool, id_other) # for `t`
    end

    @testset "exited" begin
        wid = only(addprocs_with_testenv(1))
        channels = (Channel{Int}(0), Channel{Int}(10))
        rcs = map(c -> RemoteChannel(() -> c), channels)
        full = Channel{Int}(1)
        put!(full, 1)
        foreach(rc -> remotecall(take!, wid, rc), rcs)
        remotecall(put!, wid, RemoteChannel(() -> full), 2)
        pool = WorkerPool([id_other])
        take!(pool)
        remotecall(take!, wid, pool)
        waiting = (channels[1].cond_take, channels[2].cond_take, full.cond_put, pool.channel.cond_take)
        @test timedwait(() -> !any(isempty, waiting), 60) === :ok
        rmprocs(wid)
        for rc in rcs
            test_next_value(rc, remotecall(put!, myid(), rc, 1))
        end
        @test take!(full) == 1
        @test timedwait(() -> isready(full), 60) === :ok && take!(full) == 2
        put!(pool, id_other)
        test_pool(pool)
    end

    # Interrupt `call`, which waits in the process `id_other`, and then call `next`. While this task
    # holds the lock, only its own messages are sent. So those of `next` would overtake a message about
    # the interrupt that another task has to send.
    function interrupt_call(next, call; by_token, is_waiting=() -> remotecall_fetch(+, id_other, 1, 1) == 2)
        source = Base.CancellationTokenSource()
        t = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
            @async call()
        end
        yield()
        @test timedwait(is_waiting, 60) === :ok
        @lock Distributed.worker_from_id(id_other).send_lock begin
            by_token ? Base.cancel!(source) : schedule(t, InterruptException(); error=true)
            @test_throws TaskFailedException wait(t)
            next()
        end
    end

    @testset "interrupted, $(typeof(f()))" for (f, size) in ((() -> Channel{Int}(1), 1),
                                                             (() -> Channel{Int}(0), 0),
                                                             (() -> WrappedChannel(Channel{Int}(0)), 0)),
                                               by_token in (true, false)
        rc = RemoteChannel(f, id_other)
        producer = interrupt_call(() -> take!(rc); by_token) do
            remotecall(put!, id_other, rc, 1)
        end
        test_next_value(rc, producer)

        size == 1 && put!(rc, 1)
        interrupt_call(() -> put!(rc, 2); by_token) do
            size == 1 && remotecall(take!, id_other, rc)
            remotecall(put!, id_other, rc, 3)
        end
        @test take!(rc) == 3
        @test !isready(rc)
    end

    # The owner makes a new channel, so the put! has to wait before it gets to its own
    @testset "interrupted, put! waits for another channel" begin
        rc = RemoteChannel(() -> Channel{Int}(1), id_other)
        remotecall_fetch(Core.eval, id_other, Main, :(make_channel = Base.Event(); nothing))
        new_channel = @async RemoteChannel(() -> (wait(Main.make_channel); Channel{Int}(1)), id_other)
        yield()
        interrupt_call(() -> put!(rc, 1); by_token=true) do
            remote_do(Core.eval, id_other, Main, :(notify(make_channel)))
        end
        wait(new_channel)
        @test !isready(rc)
    end

    @testset "interrupted, WorkerPool of another process" begin
        eval_other(ex) = remotecall_fetch(Core.eval, id_other, Main, ex)
        pool = eval_other(:(pool_of_other = WorkerPool([$id_other])))
        put_back = (Core.eval, id_other, Main, :(put!(pool_of_other, $id_other); nothing))
        id_third = first(setdiff(workers(), id_other))
        remotecall_fetch(remotecall_fetch, id_third, +, id_other, 1, 1) # connects them

        take!(pool)
        is_waiting() = eval_other(:(!isempty(pool_of_other.channel.cond_take)))
        @testset "take!" for by_token in (true, false)
            interrupt_call(() -> remotecall(put_back...), () -> take!(pool); by_token, is_waiting)
            test_pool(pool)
            # The worker is put back, and given to this take!, before the owner learns of the interrupt
            interrupt_call(() -> take!(pool); by_token, is_waiting) do
                remotecall_wait(remotecall_wait, id_third, put_back...)
            end
            test_pool(pool)
        end
        put!(pool, id_other)

        # The interrupted call doesn't wait until the message with the worker can be sent
        @testset "$call" for call in (remotecall_fetch, remotecall_wait, remotecall)
            eval_other(:(called = Channel{Int}(1); nothing))
            args = (Core.eval, pool, Main, :(take!(called)))
            is_called() = eval_other(:(!isempty(called.cond_take)))
            interrupt_call(() -> nothing, () -> wait(call(args...)::Future); by_token=true, is_waiting=is_called)
            # `remotecall` keeps the worker as long as it is busy
            call === remotecall && @test !isready(pool)
            eval_other(:(put!(called, 1)))
            test_pool(pool)
            put!(pool, id_other)
        end
    end

    @testset "interrupted while a lock is taken, $PoolType" for PoolType in (WorkerPool, CachingPool)
        pool = PoolType([id_other])
        source = Base.CancellationTokenSource()
        make_call(f, args...) = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
            @async remotecall_fetch(f, pool, args...)
        end
        t = make_call(sleep, 1)
        @test timedwait(() -> !isready(pool), 60) === :ok
        lock(pool.channel)
        Base.cancel!(source)
        sleep(0.1)
        unlock(pool.channel)
        @test_throws TaskFailedException wait(t)
        test_pool(pool)
        put!(pool, id_other)
        @lock Distributed.client_refs @test_throws TaskFailedException wait(make_call(+, 1, 1))
        test_pool(pool)
    end
end

# github PR #14456
n = DoFullTest ? 6 : 5
for i = 1:10^n
    fetch(@spawnat myid() myid())
end

# issue #15451
@test remotecall_fetch(x->(y->2y)(x)+1, workers()[1], 3) == 7

# issue #16091
mutable struct T16091 end
wid = workers()[1]
try
    remotecall_fetch(()->T16091, wid)
    @test "unreachable" === true
catch ex
    ex = ((ex::RemoteException).captured::CapturedException).ex
    @test (ex::UndefVarError).var === :T16091
end
try
    remotecall_fetch(identity, wid, T16091)
    @test "unreachable" === true
catch ex
    ex = ((ex::RemoteException).captured::CapturedException).ex
    @test (ex::UndefVarError).var === :T16091
end

f16091a() = 1
remotecall_fetch(()->eval(:(f16091a() = 2)), wid)
@test remotecall_fetch(f16091a, wid) === 2
@test remotecall_fetch((myid)->remotecall_fetch(f16091a, myid), wid, myid()) === 1

# these will only heisen-fail, since it depends on the gensym counter collisions:
f16091b = () -> 1
remotecall_fetch(()->eval(:(f16091b = () -> 2)), wid)
@test remotecall_fetch(f16091b, 2) === 1
# Global anonymous functions are over-written...
@test remotecall_fetch((myid)->remotecall_fetch(f16091b, myid), wid, myid()) === 1

# ...while local anonymous functions are by definition, local.
let
    f16091c = () -> 1
    @test remotecall_fetch(f16091c, 2) === 1
    @test remotecall_fetch(
        myid -> begin
            let
                f16091c = () -> 2
                remotecall_fetch(f16091c, myid)
            end
        end, wid, myid()) === 2
end

# issue #16451
rng=RandomDevice()
retval = @distributed (+) for _ in 1:10
    rand(rng)
end
@test retval > 0.0 && retval < 10.0

rand(rng)
retval = @distributed (+) for _ in 1:10
    rand(rng)
end
@test retval > 0.0 && retval < 10.0

# serialization tests
wrkr1 = workers()[1]
wrkr2 = workers()[end]

@test remotecall_fetch(p->remotecall_fetch(myid, p), wrkr1, wrkr2) == wrkr2

# Send f to wrkr1 and wrkr2. Then try calling f on wrkr2 from wrkr1
f_myid = ()->myid()
@test wrkr1 == remotecall_fetch(f_myid, wrkr1)
@test wrkr2 == remotecall_fetch(f_myid, wrkr2)
@test wrkr2 == remotecall_fetch((f, p)->remotecall_fetch(f, p), wrkr1, f_myid, wrkr2)

# Deserialization error recovery test
# locally defined module, but unavailable on workers
module LocalFoo
    global foo=1
end

let
    @test_throws RemoteException remotecall_fetch(()->LocalFoo.foo, 2)

    bad_thunk = ()->NonexistentModule.f()
    @test_throws RemoteException remotecall_fetch(bad_thunk, 2)

    # Test that the stream is still usable
    @test remotecall_fetch(()->:test,2) === :test
    ref = remotecall(bad_thunk, 2)
    @test_throws RemoteException fetch(ref)
end

# Serialization error recovery test: nothing of the message is sent, and the next one arrives.
struct NotSerializable end
Serialization.serialize(::AbstractSerializer, ::NotSerializable) = error("not serializable")

global unsent_v1 = [1, 2]
let bad = NotSerializable()
    for call in (remotecall, remotecall_fetch, remotecall_wait, remote_do)
        @test_throws "not serializable" call(identity, wrkr1, bad)
        @test remotecall_fetch(+, wrkr1, 40, 2) == 42
        @test_throws "not serializable" call(()->bad, wrkr1)
        @test remotecall_fetch(()->:test, wrkr1) === :test
    end

    # more than the stream buffers
    @test_throws "not serializable" remotecall_fetch(tuple, wrkr1, zeros(10^6), string.(1:10^5), bad)
    @test remotecall_fetch(+, wrkr1, 40, 2) == 42

    # functions and globals that were in the message are sent again
    f = ()->sum(unsent_v1)
    @test_throws "not serializable" remotecall_fetch(tuple, wrkr1, f, bad)
    @test remotecall_fetch(f, wrkr1) == 3
    global unsent_v1 = [3, 4]
    @test_throws "not serializable" remotecall_fetch(tuple, wrkr1, f, bad)
    @test remotecall_fetch(f, wrkr1) == 7

    # also numbers, which calls through a CachingPool only send if they have changed
    global unsent_v2 = 1
    f = x->(unsent_v2, x)
    pool = CachingPool([wrkr1])
    @test remotecall_fetch(f, pool, 1) == (1, 1)
    global unsent_v2 = 2
    @test_throws "not serializable" remotecall_fetch(f, pool, bad)
    @test remotecall_fetch(f, pool, 1) == (2, 1)

    # and the function of the first call through a CachingPool, also if that was interrupted
    f = x->(:unsent, x)
    @test_throws "not serializable" remotecall_fetch(f, pool, bad)
    g = x->(:interrupted, x)
    source = Base.CancellationTokenSource()
    Base.cancel!(source)
    Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
        @test_throws Base.CancellationRequest remotecall_fetch(g, pool, 1)
    end
    call = @async (remotecall_fetch(f, pool, 1), remotecall_fetch(g, pool, 1))
    @test timedwait(()->istaskdone(call), 60) === :ok
    @test istaskdone(call) && fetch(call) == ((:unsent, 1), (:interrupted, 1))

    # the error is in the code of a function
    f = @eval ()->(unsent_v1, $bad)
    @test_throws "not serializable" remotecall_fetch(f, wrkr1)
    @test remotecall_fetch(()->sum(unsent_v1), wrkr1) == 7
end

# A message that the other process cannot read, here because of a type that only the sender has: what
# was in it doesn't count as sent, and the next message brings it again.
let n = 0, new_pool = ()->CachingPool([wrkr1])
    # Return an object of a new type, and a function that defines the type on a worker, too.
    function only_here()
        name = Symbol(:OnlyHere, n += 1)
        def = :(struct $name; x::Int; end)
        Core.eval(Main, def)
        return Core.eval(Main, :($name(1))), ()->remotecall_wait(Core.eval, wrkr1, Main, def)
    end
    function in_time(f)
        task = @async try f() catch ex; ex end
        @test timedwait(()->istaskdone(task), 60) === :ok
        return istaskdone(task) ? fetch(task) : nothing
    end
    test_read(f, result) = @test in_time(f) == result
    function test_unread(f, msg="OnlyHere$n")
        ex = in_time(f)
        @test ex isa RemoteException && occursin(msg, sprint(showerror, ex))
    end

    for call in (remotecall_fetch, fetch∘remotecall, fetch∘remotecall_wait), target in (()->wrkr1, new_pool)
        # captured by the function
        w = target()
        v, define = only_here()
        f = let v = v; x->(v.x, x); end
        test_unread(()->call(f, w, 1))
        test_unread(()->call(f, w, 1))
        define()
        test_read(()->call(f, w, 1), (1, 1))

        # in a global
        w = target()
        global unread_v = 0
        f = x->(unread_v, x)
        test_read(()->call(f, w, 1), (0, 1))
        v, define = only_here()
        global unread_v = [v]
        test_unread(()->call(f, w, 1))
        test_unread(()->call(f, w, 1))
        define()
        test_read(()->call(f, w, 1), ([v], 1))

        # in the code of the function
        w = target()
        v, define = only_here()
        f = @eval (x::$(typeof(v)))->(y->y + x.x)(1)
        test_unread(()->call(f, w, v))
        define()
        test_read(()->call(f, w, v), 2)

        # in the arguments
        w = target()
        v, define = only_here()
        f = x->(unread_v, x)
        global unread_v = [2]
        test_unread(()->call(f, w, v))
        test_read(()->call(f, w, 1), ([2], 1))
    end

    # in the type of a function object. Because of the `#` in its name, all of the type is sent.
    v, define = only_here()
    name = Symbol("#OnlyHere")
    f = @eval begin
        struct $name <: Function
            v::$(typeof(v))
        end
        (f::$name)(x) = (f.v.x, x)
        $name($v)
    end
    test_unread(()->remotecall_fetch(f, wrkr1, 1))
    define()
    test_read(()->remotecall_fetch(f, wrkr1, 1), (1, 1))

    # each attempt of `pmap` gets the error
    v, define = only_here()
    f = let v = v; x->v.x + x; end
    attempts = 0
    check = (state, ex)->(attempts += 1; attempts == 2 && define(); ex isa UndefVarError)
    test_read(()->pmap(f, new_pool(), 1:3; retry_delays=[0.01, 0.01], retry_check=check), 2:4)
    @test attempts == 2

    # calls without an answer
    global unread_v = 0
    f = x->(unread_v, x)
    @test remotecall_fetch(f, wrkr1, 1) == (0, 1)
    v, define = only_here()
    global unread_v = [v]
    remote_do(f, wrkr1, 1)
    @test remotecall_fetch(+, wrkr1, 40, 2) == 42
    test_unread(()->remotecall_fetch(f, wrkr1, 1))

    # A call that was sent before this process heard of the error doesn't wait for the function.
    v, define = only_here()
    f = let v = v; x->(v.x, x); end
    worker = Distributed.worker_from_id(wrkr1)
    pool = new_pool()
    ref = @lock worker.msg_lock begin # the task that reads the messages from the worker needs it
        remote_do(f, pool, 1)
        remotecall(f, pool, 1)
    end
    test_unread(()->fetch(ref), "not on process $wrkr1")
    define()
    test_read(()->remotecall_fetch(f, pool, 1), (1, 1))

    # results
    in_worker(ex) = remotecall_wait(Core.eval, wrkr1, Main, ex)
    def = :(struct OnlyThere; x::Int; end)
    in_worker(def)
    in_worker(:(unread_v = 0; unread_f = ()->unread_v))
    get_f() = remotecall_fetch(Core.eval, wrkr1, Main, :unread_f)
    f = get_f()
    in_worker(:(unread_v = [OnlyThere(1)]))
    test_unread(get_f, "OnlyThere")
    test_unread(get_f, "OnlyThere")
    Core.eval(Main, def)
    @test f === get_f()
    @test invokelatest(f)[1].x == 1
end

# Messages of a type that the other process doesn't know are skipped.
struct UnknownMsg <: Distributed.AbstractMsg end
Distributed.serialize_msg(s::Serialization.AbstractSerializer, ::UnknownMsg) = write(s.io, 0xff)
Distributed.send_msg(Distributed.worker_from_id(wrkr1), Distributed.MsgHeader(), UnknownMsg())
@test remotecall_fetch(+, wrkr1, 40, 2) == 42

# A result that cannot be serialized: the caller gets an error, and the worker goes on.
let running_task = ()->(t = @async sleep(60); yield(); t), pid = remotecall_fetch(getpid, wrkr1)
    function test_remote_error(call, w, msgs...)
        ex = (@test_throws RemoteException call()).value
        @test ex.pid == w
        @test ex.captured.ex isa ErrorException
        @test all(msg->occursin(msg, ex.captured.ex.msg), msgs)
        return ex
    end
    unserializable = "cannot serialize a running Task"
    ch = RemoteChannel(wrkr1)
    other = remotecall(take!, wrkr1, ch)

    test_remote_error(()->remotecall_fetch(running_task, wrkr1), wrkr1, unserializable)
    ref = remotecall(running_task, wrkr1)
    test_remote_error(()->fetch(ref), wrkr1, unserializable)
    test_remote_error(()->fetch(ref), wrkr1, unserializable)

    # The call throws something that cannot be serialized
    not_method = "MethodError: no method matching sqrt(::Task)"
    for call in (remotecall_fetch, remotecall_wait, fetch∘remotecall)
        ex = test_remote_error(()->call(()->sqrt(running_task()), wrkr1), wrkr1, not_method, unserializable)
        @test !any(((frame, _),)->frame.func === :serialize, ex.captured.processed_bt)
    end
    expr = quote
        struct NoErrorText <: Exception
            task
        end
        Base.showerror(::IO, ::NoErrorText) = error("no text")
        throw(NoErrorText($running_task()))
    end
    test_remote_error(()->remotecall_fetch(()->eval(expr), wrkr1), wrkr1, "NoErrorText", unserializable)

    # Results for a worker, from this process and from another worker
    for w in (myid(), wrkr2)
        test_remote_error(w, unserializable) do
            remotecall_fetch(wrkr1) do
                try
                    remotecall_fetch(running_task, w)
                catch ex
                    ex  # thrown again by the outer `remotecall_fetch`, as it is
                end
            end
        end
    end

    put!(ch, :alive)
    @test fetch(other) === :alive
    @test remotecall_fetch(getpid, wrkr1) == pid
    @test remotecall_fetch(p->remotecall_fetch(myid, p), wrkr1, wrkr2) == wrkr2
end

# Large arrays are sent without a copy
let v = collect(1:10^5)
    m = Memory{Int}(undef, 10^5)
    copyto!(m, v)
    for x in Any[v, reshape(v, 100, :), view(v, 2:10^5), m, isodd.(v), Vector{Bool}(isodd.(v)),
                 tuple.(v, 0x01), Any[v, 1, copy(v), "a", zeros(10^5)]]
        y = remotecall_fetch(identity, wrkr1, x)
        @test typeof(y) == typeof(x) && y == x
    end
    @test remotecall_fetch((x, y)->x === y, wrkr1, v, v)

    # an array that is resized after it was serialized
    serializer = Distributed.ClusterSerializer(Distributed.MsgBuffer(IOBuffer()))
    parts = Distributed.serialize_to_parts(serializer, Distributed.MsgHeader(), Distributed.ResultMsg((v, 1)))
    push!(v, 0)
    io = IOBuffer()
    foreach(part->write(io, part), parts)
    seekstart(io)
    _, msg = Distributed.read_msg(io, Distributed.ClusterSerializer(io))
    @test msg.value == (1:10^5, 1)
    @test eof(io)
end

# A call that is interrupted while its message is being sent ends, and the message is still sent whole
@testset "interrupted while sending" begin
    # Returns when `pid`, which doesn't read until `file` exists, has got only a part of the message.
    # Windows can take a message of any size from us at once, so there it may have been sent already.
    function start_large_call(pid, file)
        remote_do(pid) do
            while !isfile(file)
                Libc.systemsleep(0.01)
            end
            rm(file)
        end
        source = Base.CancellationTokenSource()
        call = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
            @async remotecall_fetch(length, pid, zeros(8 * 10^6))
        end
        stream = Distributed.worker_from_id(pid).w_stream
        unsent() = ccall(:uv_stream_get_write_queue_size, Csize_t, (Ptr{Cvoid},), stream.handle)
        if Sys.iswindows()
            timedwait(() -> unsent() > 0, 1)
        else
            @test timedwait(() -> unsent() > 0, 60) === :ok
        end
        return call, source
    end
    mktempdir() do dir
        file = joinpath(dir, "read")
        pid = only(addprocs_with_testenv(1))
        @testset for by_token in (true, false)
            call, source = start_large_call(pid, file)
            by_token ? Base.cancel!(source) : schedule(call, InterruptException(); error=true)
            @test timedwait(() -> istaskdone(call), 60) === :ok
            @test call.result isa (by_token ? Base.CancellationRequest : InterruptException)
            next = @async remotecall_fetch(+, pid, 40, 2)
            touch(file)
            @test timedwait(() -> istaskdone(next), 60) === :ok
            @test istaskdone(next) && fetch(next) == 42
        end

        # interrupted before anything is sent: `f` doesn't count as sent
        f = () -> :arrived
        source = Base.CancellationTokenSource()
        Base.cancel!(source)
        Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
            @test_throws Base.CancellationRequest remotecall_fetch(f, pid)
        end
        @test remotecall_fetch(f, pid) === :arrived
        rmprocs(pid)

        # `rmprocs` doesn't wait for the rest of the message, whether it is called before or after
        # the interrupt
        @testset for rmprocs_first in (true, false)
            pid = only(addprocs_with_testenv(1))
            worker = Distributed.worker_from_id(pid)
            remotecall_wait(() -> redirect_stderr(devnull), pid)  # the lost connection is expected
            call, source = start_large_call(pid, file)
            if rmprocs_first
                removal = @async rmprocs(pid)
                @test timedwait(() -> (@atomic worker.state) === Distributed.W_TERMINATING, 60) === :ok
            end
            Base.cancel!(source)
            @test_throws TaskFailedException wait(call)
            rmprocs_first || (removal = @async rmprocs(pid))
            @test timedwait(() -> istaskdone(removal), 60) === :ok
            @test !(pid in procs())
            if Sys.iswindows()
                # If the whole message has been sent, `rmprocs` waited until the worker was killed. If
                # not, it closed the connection, and then the worker can lose the messages that it hasn't
                # read yet, such as the call that waits for the file. So maybe nothing removes the file.
                @test timedwait(() -> process_exited(worker.config.process), 60) === :ok
                rm(file; force=true)
            else
                touch(file)
                @test timedwait(() -> !isfile(file), 60) === :ok
            end
        end

        # ^C ends a script that is sending, although the exit hooks run in the task that writes the
        # message (with `-e`, ^C would be an exception instead)
        if !Sys.iswindows()
            script = joinpath(dir, "script.jl")
            write(script, """
                using Distributed
                pid = only(addprocs(1))
                a = zeros(8 * 10^6)
                remotecall_fetch(length, pid, a)
                remote_do(pid) do
                    while isdir($(repr(dir))) && !isfile($(repr(file)))
                        Libc.systemsleep(0.01)
                    end
                end
                println("sending")
                remotecall_fetch(length, pid, a)
                """)
            process = open(pipeline(`$test_exename $test_exeflags $script`; stderr=devnull))
            try
                @test readuntil(process, "sending\n") == ""
                sleep(1)
                kill(process, Base.SIGINT)
                sleep(1)
                touch(file)
                @test timedwait(() -> process_exited(process), 60) === :ok
            finally
                process_running(process) && kill(process, Base.SIGKILL)
                close(process)
            end
        end
    end
end

# Test the behaviour of remotecall(f, ::AbstractWorkerPool), this should
# keep the worker out of the pool until the underlying remotecall has
# finished.
for PoolType in (WorkerPool, CachingPool)
    let
        remotechan = RemoteChannel(wrkr1)
        pool = PoolType([wrkr1])
        put_future = remotecall(() -> wait(remotechan), pool)
        @test !isready(pool)
        put!(remotechan, 1)
        wait(put_future)
        # The task that waits on the future to put it back into the pool runs
        # asynchronously so we use timedwait() to check when the worker is back in.
        @test timedwait(() -> isready(pool), 10) === :ok
    end
end

# Test calling @everywhere from a module not defined on the workers
module LocalBar
    using Distributed
    bar() = @everywhere new_bar()=myid()
end
LocalBar.bar()
for p in procs()
    @test p == remotecall_fetch(new_bar, p)
end

# @everywhere (remotecall_eval) behaviors (#22589)
let (p, p2) = filter!(p -> p != myid(), procs())
    @test (myid() + 1) == @everywhere myid() (myid() + 1)
    @test (p * 2) == @everywhere p (myid() * 2)
    @test 1 == @everywhere p defined_on_p = 1
    @test !@isdefined defined_on_p
    @test !isdefined(Main, :defined_on_p)
    @test remotecall_fetch(isdefined, p, Main, :defined_on_p)
    @test !remotecall_fetch(isdefined, p2, Main, :defined_on_p)
    @test nothing === @everywhere [p, p] defined_on_p += 1
    @test 3 === @everywhere p defined_on_p
    let ref = Ref(0)
        @test nothing ===
            @everywhere [myid(), p, myid(), myid(), p] begin
                Test.@test Main === @__MODULE__
                $ref[] += 1
            end
        @test ref[] == 3
    end
    function test_throw_on(procs, msg)
        try
            @everywhere procs error($msg)
            error("test failed to throw")
        catch excpt
            if procs isa Int
                ex = Any[excpt]
            else
                ex = (excpt::CompositeException).exceptions
            end
            for (p, ex) in zip(procs, ex)
                local p
                if procs isa Int || p != myid()
                    @test (ex::RemoteException).pid == p
                    ex = ((ex::RemoteException).captured::CapturedException).ex
                else
                    ex = (ex::TaskFailedException).task.exception
                end
                @test (ex::ErrorException).msg == msg
            end
        end
    end
    test_throw_on(p, "everywhere on p")
    test_throw_on(myid(), "everywhere on myid")
    test_throw_on([p, myid()], "everywhere on myid and p")
    test_throw_on([p2, p], "everywhere on p and p2")
end

# Test addprocs enable_threaded_blas parameter

function get_remote_num_threads(processes_added)
    return [remotecall_fetch(BLAS.get_num_threads, proc_id) for proc_id in processes_added]
end

function test_blas_config(pid, expected)
    for worker in Distributed.PGRP.workers
        if worker.id == pid
            @test worker.config.enable_threaded_blas == expected
            return
        end
    end
end

function test_add_procs_threaded_blas()
    master_blas_thread_count = BLAS.get_num_threads()
    if master_blas_thread_count === nothing
        @warn "Skipping blas num threads tests due to unsupported blas version"
        return
    end

    # Test with default enable_threaded_blas false
    processes_added = addprocs_with_testenv(2)
    for proc_id in processes_added
        test_blas_config(proc_id, false)
    end

    # Master thread should not have changed
    @test BLAS.get_num_threads() == master_blas_thread_count

    # Threading disabled in children by default
    thread_counts_by_process = get_remote_num_threads(processes_added)
    for thread_count in thread_counts_by_process
        @test thread_count == 1
    end
    rmprocs(processes_added)

    processes_added = addprocs_with_testenv(2, enable_threaded_blas=true)
    for proc_id in processes_added
        test_blas_config(proc_id, true)
    end

    @test BLAS.get_num_threads() == master_blas_thread_count

    # BLAS.set_num_threads(`num`) doesn't  cause BLAS.get_num_threads to return `num`
    # depending on the machine, the BLAS version, and BLAS configuration, so
    # we need a very lenient test.
    thread_counts_by_process = get_remote_num_threads(processes_added)
    for thread_count in thread_counts_by_process
        @test thread_count >= 1
    end
    rmprocs(processes_added)
end
test_add_procs_threaded_blas()

#19687
if false ### TODO: The logic that is supposed to implement this is racy - Disabled for now
# ensure no race conditions between rmprocs and addprocs
for i in 1:5
    p = addprocs_with_testenv(1)[1]
    @spawnat p sleep(5)
    rmprocs(p; waitfor=0)
end

# Test if a wait has been called on rmprocs(...;waitfor=0), further remotecalls
# don't throw errors.
for i in 1:5
    p = addprocs_with_testenv(1)[1]
    np = nprocs()
    @spawnat p sleep(5)
    Base.wait(rmprocs(p; waitfor=0))
    for pid in procs()
        @test pid == remotecall_fetch(myid, pid)
    end
    @test nprocs() == np - 1
end

# Test that an exception is thrown if workers are unable to be removed within requested time.
if DoFullTest
    pids=addprocs_with_testenv(4);
    @test_throws ErrorException rmprocs(pids; waitfor=0.001);
    # wait for workers to be removed
    while any(in(procs()), pids)
        sleep(0.1)
    end
end
end

# Test addprocs/rmprocs from master node only
for f in [ ()->addprocs(1; exeflags=test_exeflags), ()->rmprocs(workers()) ]
    local f
    try
        remotecall_fetch(f, id_other)
        error("Unexpected")
    catch ex
        @test isa(ex, RemoteException)
        @test ex.captured.ex.msg == "Only process 1 can add and remove workers"
    end
end

# Workers start with `-q`, so their reports of precompilation are not relayed to the master
@test remotecall_fetch(() -> Base.JLOptions().quiet, id_other) == 1

# Test the following addprocs error conditions
# - invalid host name - github issue #20372
# - julia exe exiting with an error
# - timeout reading host:port from worker stdout
# - host:port not found in worker stdout in the first 1000 lines

struct ErrorSimulator <: ClusterManager
    mode
end

function launch(manager::ErrorSimulator, params::Dict, launched::Array, c::Condition)
    exename = params[:exename]
    dir = params[:dir]

    if manager.mode === :timeout
        exeflags = `--startup-file=no -e "sleep(10)"`
    elseif manager.mode === :ntries
        exeflags = `--startup-file=no -e "[println(x) for x in 1:1001]"`
    elseif manager.mode === :exit
        exeflags = `--startup-file=no -e "exit(-1)"`
    else
        error("Unknown mode")
    end
    # everything a local worker is launched with except for `--worker` itself
    io = open(detach(Distributed.local_julia_cmd(; exename, exeflags, dir)))

    wconfig = WorkerConfig()
    wconfig.process = io
    wconfig.io = io.out
    push!(launched, wconfig)
    notify(c)
end

# A failed `connect` to one worker must not leave the setup of workers with higher pids
# waiting for it forever
struct FailFirstConnect <: ClusterManager
    lm::Distributed.LocalManager
    failed::Threads.Atomic{Bool}
end
FailFirstConnect(np) = FailFirstConnect(Distributed.LocalManager(np, true), Threads.Atomic{Bool}(false))
launch(m::FailFirstConnect, params::Dict, launched::Array, c::Condition) = launch(m.lm, params, launched, c)
manage(m::FailFirstConnect, id::Integer, config::WorkerConfig, op::Symbol) = manage(m.lm, id, config, op)
function Distributed.connect(m::FailFirstConnect, pid::Int, config::WorkerConfig)
    if !Threads.atomic_xchg!(m.failed, true)
        try
            # give the other workers time to start waiting on this one
            sleep(10)
        finally
            kill(config.process)
        end
        error("simulated connection failure")
    end
    return Distributed.connect(m.lm, pid, config)
end

@testset "failed connect to a worker does not hang addprocs" begin
    before = workers()
    t = @async try
        addprocs_with_testenv(FailFirstConnect(3))
    catch ex
        ex
    end
    @test timedwait(() -> istaskdone(t), 120) === :ok
    if istaskdone(t)
        ex = fetch(t)
        @test ex isa CompositeException
        @test occursin("simulated connection failure", sprint(showerror, ex))
        added = setdiff(workers(), before)
        @test length(added) == 2
        @test all(p -> remotecall_fetch(myid, p) == p, added)
        rmprocs(added)
    end
end

# ^C cancels everything that the current evaluation has started. That must not include the tasks
# that serve the workers it has added.
@testset "cancel the evaluation that added workers" begin
    output = Channel{String}(Inf)
    Distributed.worker_output_hook[] = (ident, line) -> (put!(output, line); line)
    source = Base.CancellationTokenSource()
    a, b, c = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
        addprocs_with_testenv(3)
    end
    Base.cancel!(source)
    @test remotecall_fetch(+, a, 40, 2) == 42
    @test [a, b, c] ⊆ workers()
    remotecall_wait(println, a, "output after cancellation")
    @test timedwait(() -> isready(output), 60) === :ok

    # The same for connections between workers. The one with the higher pid opens them, during the
    # first request that needs them. The request is interrupted after `c` has connected to `a`, while
    # `c` connects to `b`, and while `b` connects to `a`. On Windows, `interrupt` ends the worker.
    if !Sys.iswindows()
        ready = RemoteChannel()
        for (pid, peer, connect_time) in ((c, a, 0), (c, b, 3), (a, b, 3))
            remotecall_wait(max(pid, peer)) do
                @eval function Distributed.connect(m::Distributed.DefaultClusterManager, pid::Int, config::WorkerConfig)
                    $connect_time > 0 && put!($ready, true)
                    sleep($connect_time)
                    return invoke(Distributed.connect, Tuple{ClusterManager, Int, WorkerConfig}, m, pid, config)
                end
            end
            request = @async remotecall_fetch(pid) do
                remotecall_fetch(myid, peer)
                put!(ready, true)
                sleep(60)
            end
            take!(ready)
            interrupt(pid)
            @test_throws "CancellationRequest" fetch(request)
            @test remotecall_fetch(() -> remotecall_fetch(myid, peer), pid) == peer
        end

        # only the requests have failed
        remotecall_wait(println, a, "end of output")
        lines = String[]
        @test timedwait(60) do
            while isready(output)
                push!(lines, take!(output))
            end
            return "end of output" in lines
        end === :ok
        @test filter(contains("UNHANDLED TASK ERROR"), lines) == []
    end
    Distributed.worker_output_hook[] = nothing
    rmprocs(a, b, c)
end

# Process 1 connects to all workers unasked. It must not ask itself to do so, over and over.
@testset "call a worker before it is connected" begin
    pids() = collect(keys(Distributed.map_pid_wrkr))
    before = pids()
    t = @async addprocs_with_testenv(1)
    @test timedwait(() -> pids() != before, 60; pollint=0.001) === :ok
    pid = only(setdiff(pids(), before))
    @test (@atomic Distributed.worker_from_id(pid).state) === Distributed.W_CREATED
    @test_nowarn begin
        @test remotecall_fetch(myid, pid) == pid
        @test fetch(t) == [pid]
        @test remotecall_fetch(myid, pid) == pid
    end
    rmprocs(pid)
end

@testset "cancel addprocs" begin
    before = workers()
    source = Base.CancellationTokenSource()
    t = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
        @async addprocs_with_testenv(FailFirstConnect(2))
    end
    # one worker is connected, but still has to wait for the other one
    @test timedwait(() -> workers() != before, 60) === :ok
    process = Distributed.worker_from_id(only(setdiff(workers(), before))).config.process
    Base.cancel!(source)
    @test_throws TaskFailedException wait(t)
    @test workers() == before
    kill(process, Base.SIGKILL)
end

testruns = Any[]

if DoFullTest
    append!(testruns, [(()->addprocs_with_testenv(["errorhost20372"]), "Unable to read host:port string from worker. Launch command exited with error?", ())])
end

append!(testruns, [
    (()->addprocs_with_testenv(ErrorSimulator(:exit)), "Unable to read host:port string from worker. Launch command exited with error?", ()),
    (()->addprocs_with_testenv(ErrorSimulator(:ntries)), "Unexpected output from worker launch command. Host:port string not found.", ()),
    (()->addprocs_with_testenv(ErrorSimulator(:timeout)), "Timed out waiting to read host:port string from worker.", ("JULIA_WORKER_TIMEOUT"=>"1",))
])

for (addp_testf, expected_errstr, env) in testruns
    old_stdout = stdout
    stdout_out, stdout_in = redirect_stdout()
    stdout_txt = @async filter!(readlines(stdout_out)) do s
            return !startswith(s, "\tFrom worker startup:\t")
        end
    try
        withenv(env...) do
            addp_testf()
        end
        error("Unexpected")
    catch ex
        redirect_stdout(old_stdout)
        close(stdout_in)
        @test isempty(fetch(stdout_txt))
        @test isa(ex, CompositeException)
        @test ex.exceptions[1].task.exception.msg == expected_errstr
    end
end


# Auto serialization of globals from Main.
# bitstypes
global v1 = 1
@test remotecall_fetch(()->v1, id_other) == v1
@test remotecall_fetch(()->isdefined(Main, :v1), id_other)
for i in 2:5
    global v1 = i
    @test remotecall_fetch(()->v1, id_other) == i
end

# non-bitstypes
global v2 = zeros(10)
for i in 1:5
    v2[i] = i
    @test remotecall_fetch(()->v2, id_other) == v2
end

# Different global bindings to the same object
global v3 = fill(1., 10)
global v4 = v3
@test remotecall_fetch(()->v3, id_other) == remotecall_fetch(()->v4, id_other)
@test remotecall_fetch(()->isdefined(Main, :v3), id_other)
@test remotecall_fetch(()->isdefined(Main, :v4), id_other)

# Global references to Types and Modules should work if they are locally defined
global v5 = Int
global v6 = Distributed
@test remotecall_fetch(()->v5, id_other) === Int
@test remotecall_fetch(()->v6, id_other) === Distributed

struct FooStructLocal end
module FooModLocal end
v5 = FooStructLocal
v6 = FooModLocal
@test_throws RemoteException remotecall_fetch(()->v5, id_other)
@test_throws RemoteException remotecall_fetch(()->v6, id_other)

@everywhere struct FooStructEverywhere end
@everywhere module FooModEverywhere end
v5 = FooStructEverywhere
v6 = FooModEverywhere
@test remotecall_fetch(()->v5, id_other) === FooStructEverywhere
@test remotecall_fetch(()->v6, id_other) === FooModEverywhere

# hash value same but different object instance
v7 = ones(10)
oid1 = objectid(v7)
hval1 = hash(v7)
@test v7 == @fetchfrom id_other v7
remote_oid1 = @fetchfrom id_other objectid(v7)

v7 = ones(10)
@test oid1 != objectid(v7)
@test hval1 == hash(v7)
@test remote_oid1 != @fetchfrom id_other objectid(v7)


# Github issue #31252
v31252 = :a
@test :a == @fetchfrom id_other v31252

v31252 = :b
@test :b == @fetchfrom id_other v31252

v31252 = :a
@test :a == @fetchfrom id_other v31252


# Test that a global is not being repeatedly serialized when
# a) referenced multiple times in the closure
# b) hash value has not changed.

@everywhere begin
    using Serialization
    global testsercnt_d = Dict()
    mutable struct TestSerCnt
        v
    end
    import Base.hash, Base.==
    hash(x::TestSerCnt, h::UInt) = hash(hash(x.v), h)
    ==(x1::TestSerCnt, x2::TestSerCnt) = (x1.v == x2.v)

    function Serialization.serialize(s::AbstractSerializer, t::TestSerCnt)
        Serialization.serialize_type(s, TestSerCnt)
        serialize(s, t.v)
        global testsercnt_d
        cnt = get!(testsercnt_d, objectid(t), 0)
        testsercnt_d[objectid(t)] = cnt+1
    end

    Serialization.deserialize(s::AbstractSerializer, ::Type{TestSerCnt}) = TestSerCnt(deserialize(s))
end

# hash value of tsc is not changed
global tsc = TestSerCnt(zeros(10))
for i in 1:5
    remotecall_fetch(()->tsc, id_other)
end
# should have been serialized only once
@test testsercnt_d[objectid(tsc)] == 1

# hash values are changed
n=5
testsercnt_d[objectid(tsc)] = 0
for i in 1:n
    tsc.v[i] = i
    remotecall_fetch(()->tsc, id_other)
end
# should have been serialized as many times as the loop
@test testsercnt_d[objectid(tsc)] == n

# Multiple references in a closure should be serialized only once.
global mrefs = TestSerCnt(fill(1.,10))
@test remotecall_fetch(()->(mrefs.v, 2*mrefs.v, 3*mrefs.v), id_other) == (fill(1.,10), fill(2.,10), fill(3.,10))
@test testsercnt_d[objectid(mrefs)] == 1


# Globals rebound to values involving a redefined type, or a type of a replaced module, are
# resent, although they can have the same hash and objectid as before.
@everywhere module ResendProbe
    struct T
        old::Int
    end
end
global resend_t = ResendProbe.T
global resend_u = (ResendProbe.T,)
global resend_v = Vector{ResendProbe.T}
@test remotecall_fetch(()->fieldnames(resend_t), id_other) == (:old,)
@test remotecall_fetch(()->fieldnames(resend_u[1]), id_other) == (:old,)
@test remotecall_fetch(()->fieldnames(eltype(resend_v)), id_other) == (:old,)
@everywhere Core.eval(ResendProbe, :(struct T
    new::Int
end))
global resend_t = ResendProbe.T
global resend_u = (ResendProbe.T,)
global resend_v = Vector{ResendProbe.T}
@test remotecall_fetch(()->fieldnames(resend_t), id_other) == (:new,)
@test remotecall_fetch(()->fieldnames(resend_u[1]), id_other) == (:new,)
@test remotecall_fetch(()->fieldnames(eltype(resend_v)), id_other) == (:new,)
@everywhere module ResendProbe
    struct T
        replaced::Int
    end
end
global resend_t = ResendProbe.T
@test remotecall_fetch(()->fieldnames(resend_t), id_other) == (:replaced,)

# nested anon functions
global f1 = x->x
global f2 = x->f1(x)
v = rand()
@test remotecall_fetch(f2, id_other, v) == v
@test remotecall_fetch(x->f2(x), id_other, v) == v

# Changed globals are resent if only an anonymous function inside of the one that is sent uses them.
global inner_v1 = 1
global inner_v2 = [1]
inner_glbs() = remotecall_fetch(x->sum(y->sum(z->z*inner_v1 + inner_v2[1], y), x), id_other, [[1, 2], [3]])
@test inner_glbs() == 9
inner_v1 = 10
@test inner_glbs() == 63
inner_v2 = [2]
@test inner_glbs() == 66
inner_v2[1] = 3
@test inner_glbs() == 69

# The inner function was sent before the outer one, or with another outer one.
global inner_f = y->y*inner_v1
global outer_f1 = @eval x->$inner_f(x)
global outer_f2 = @eval x->$inner_f(x) + 1
@test remotecall_fetch(inner_f, id_other, 1) == 10
@test remotecall_fetch((f, g)->(f(1), g(1)), id_other, outer_f1, outer_f2) == (10, 11)
inner_v1 = 20
@test remotecall_fetch(outer_f2, id_other, 1) == 21
inner_v1 = 30
@test remotecall_fetch(outer_f1, id_other, 1) == 30

# An unchanged global is still sent only once.
global inner_tsc = TestSerCnt(zeros(10))
for i in 1:5
    @test remotecall_fetch(()->sum(i->inner_tsc.v[i], 1:10), id_other) == 0
end
@test testsercnt_d[objectid(inner_tsc)] == 1

const inner_c = 2
for i in 1:2
    @test remotecall_fetch(x->sum(y->y*inner_c, x), id_other, [1, 2]) == 6
end

# Changed globals are resent if only a function in the unchanged value of another global uses them.
global stored_v = 1
global stored_vec = Function[y->y*stored_v]
global stored_dict = Dict("a"=>x->sum(y->stored_vec[1](y), x))
stored_glbs() = remotecall_fetch(x->stored_dict["a"](x), id_other, [1, 2])
@test stored_glbs() == 3
stored_v = 10
@test stored_glbs() == 30
stored_v = [20]
stored_vec[1] = y->y*stored_v[1]
@test stored_glbs() == 60
stored_v[1] = 30
@test stored_glbs() == 90

# The same if some of the value, or of its type, was in the message before, so that only a
# back-reference to it is sent: here arrays, the type of a closure, and that of an array element.
stored_v = 1
make_stored(a) = y->y*stored_v + a[1]
global stored_a1 = Any[y->y*stored_v]
global stored_a2 = (stored_a1, "")
global stored_b1 = make_stored([1])
global stored_b2 = make_stored([2])
global stored_c1 = [(1, make_stored(3))]
global stored_c2 = [(2, make_stored(4))]
global stored_c3 = (stored_c1, "")
@test remotecall_fetch(id_other, 1) do x
    (stored_a1[1](x), stored_b1(x), stored_c1[1][2](x)),
    (stored_a2[1][1](x), stored_b2(x), stored_c2[1][2](x), stored_c3[1][1][2](x))
end == ((1, 2, 4), (1, 3, 5, 4))
stored_v = 10
@test remotecall_fetch(x->stored_a2[1][1](x), id_other, 1) == 10
stored_v = 20
@test remotecall_fetch(x->stored_b2(x), id_other, 1) == 22
stored_v = 30
@test remotecall_fetch(x->stored_c2[1][2](x), id_other, 1) == 34
stored_v = 40
@test remotecall_fetch(x->stored_c3[1][1][2](x), id_other, 1) == 43

# The value was in the message before the function that uses the global.
global stored_arg = Any[y->y*stored_v]
@test remotecall_fetch((a, f)->f(1), id_other, stored_arg, x->stored_arg[1](x)) == 40
stored_v = 50
@test remotecall_fetch(x->stored_arg[1](x), id_other, 1) == 50

# A global that a function does not use is not sent with it.
global stored_n = 1
global stored_two = Any[y->y + stored_n, y->y]
@test remotecall_fetch(x->stored_two[1](x) + stored_two[2](x), id_other, 1) == 3
@test remotecall_fetch(Core.eval, id_other, Main, :(global stored_n = 5)) == 5
@test remotecall_fetch(stored_two[2], id_other, 1) == 1
@test remotecall_fetch(Core.eval, id_other, Main, :stored_n) == 5

# Unchanged globals are still sent only once.
global stored_tsc = TestSerCnt(zeros(10))
global stored_cnt = TestSerCnt(Any[()->sum(stored_tsc.v)])
for i in 1:5
    @test remotecall_fetch(()->stored_cnt.v[1](), id_other) == 0
end
@test testsercnt_d[objectid(stored_tsc)] == 1
@test testsercnt_d[objectid(stored_cnt)] == 1

# A bits value is sent with each message, but only once.
global stored_bits = 0x0123456789abcdef
let s = Distributed.ClusterSerializer(IOBuffer())
    for i in 1:2
        Distributed.reset_state(s)
        serialize(s, (()->stored_bits, ()->stored_bits + 1))
        @test length(findall(reinterpret(UInt8, [stored_bits]), take!(s.io))) == 1
    end
end

# Globals that are defined after a function was first sent are sent with the later calls.
global late_f = ()->@isdefined(late_v) ? late_v : 0
@test remotecall_fetch(late_f, id_other) == 0
global late_v = 1
@test remotecall_fetch(late_f, id_other) == 1
late_v = [2]
@test remotecall_fetch(late_f, id_other) == [2]
late_v[1] = 3
@test remotecall_fetch(late_f, id_other) == [3]

# The same if only an inner function uses them, and if another function was sent with them before.
global late_g = x->sum(y->y*late_w, x)
@test_throws RemoteException remotecall_fetch(late_g, id_other, [1, 2])
global late_w = 10
@test remotecall_fetch(()->late_w, id_other) == 10
late_w = 20
@test remotecall_fetch(late_g, id_other, [1, 2]) == 60

global late_h = ()->late_c
@test_throws RemoteException remotecall_fetch(late_h, id_other)
const late_c = 4
@test remotecall_fetch(late_h, id_other) == 4
@test remotecall_fetch(()->isconst(Main, :late_c), id_other)

# A name of another module is not sent, but it is once Main defines it.
module LateNames
    export late_name
    late_name = 1
end
using .LateNames
global late_n = ()->@isdefined(late_name) ? late_name : 0
@test late_n() == 1
@test remotecall_fetch(late_n, id_other) == 0
global late_name = 2
@test remotecall_fetch(late_n, id_other) == 2

# What only the worker defines is left alone.
@test remotecall_fetch(Core.eval, id_other, Main, :(global late_own = 5)) == 5
for i in 1:2
    @test remotecall_fetch(()->late_own, id_other) == 5
end

# Neither is a constant that Main has from two modules (the same value in both).
module LateConst1
    export late_const
    const late_const = 1
end
module LateConst2
    export late_const
    const late_const = 1
end
global late_m = ()->@isdefined(late_const) ? late_const : 0
@test remotecall_fetch(late_m, id_other) == 0
using .LateConst1, .LateConst2
@test late_m() == 1
@test remotecall_fetch(late_m, id_other) == 0
@test remotecall_fetch(()->@isdefined(late_const) ? late_const : 0, id_other) == 0

# A global that isn't of a bits type is sent again if it had such a value in between.
global alt_f = ()->alt_v
let a = [1]
    for v in (a, 2, a, nothing, a)
        global alt_v = v
        @test remotecall_fetch(alt_f, id_other) == v
    end
end

# A CachingPool sends a function only once, but later calls send the globals that have changed.
global pool_k = 1
global pool_v = [1, 2]
global pool_fs = [y->y * pool_k]
global pool_f = x->(x * pool_k, pool_v[1], sum(y->y + pool_k, [x]), pool_fs[1](x), @isdefined(pool_late) ? pool_late : 0)
global pool_calls = let pool = CachingPool([id_other])
    (()->pmap(pool_f, pool, 1:3),
     ()->pmap(pool_f, pool, 1:3; batch_size=2),
     ()->map(x->remotecall_fetch(pool_f, pool, x), 1:3),
     ()->map(remote(pool, pool_f), 1:3),
     ()->map(x->fetch(remotecall(pool_f, pool, x)), 1:3))
end
function test_pool_calls()
    for call in pool_calls
        @test call() == map(pool_f, 1:3)
        global pool_k += 1
        @test call() == map(pool_f, 1:3)
        global pool_v = [pool_k, 0]
        @test call() == map(pool_f, 1:3)
        pool_v[1] += 1
        @test call() == map(pool_f, 1:3)
    end
end
test_pool_calls()
global pool_late = 1
test_pool_calls()

# Values that have not changed are not sent, so what the worker has assigned stays.
@test remotecall_fetch(Core.eval, id_other, Main, :(pool_v[1] = -1; pool_k = -1)) == -1
for call in pool_calls
    @test call() == [(-x, -1, x - 1, -x, 1) for x in 1:3]
end
pool_v[1] = 5
for call in pool_calls
    @test call() == [(-x, 5, x - 1, -x, 1) for x in 1:3]
end

# A function in the arguments of a call through a pool sends its numbers, changed or not.
global pool_n = 0
let pool = CachingPool([id_other]), inc = g->(global pool_n += 1; g()), get_n = ()->pool_n
    @test [remotecall_fetch(inc, pool, get_n) for _ in 1:3] == [1, 1, 1]
    @test pmap(inc, pool, fill(get_n, 3)) == [1, 1, 1]
end

# One pmap looks for changes only once per worker.
@everywhere mutable struct PoolHashed
    x::Int
end
global pool_nhash = 0
Base.hash(a::PoolHashed, h::UInt) = (global pool_nhash += 1; hash(a.x, h))
global pool_h = PoolHashed(1)
global pool_g = x->x + pool_h.x
let pool = CachingPool([id_other])
    @test pmap(pool_g, pool, 1:10) == 2:11
    for kwargs in ((;), (; batch_size=2))
        pool_h.x += 1
        @test pmap(pool_g, pool, 1:10; kwargs...) == (1:10) .+ pool_h.x
        global pool_nhash = 0
        @test pmap(pool_g, pool, 1:10; kwargs...) == (1:10) .+ pool_h.x
        @test pool_nhash == 1
    end
end

# consts
const c1 = fill(1., 10)
@test remotecall_fetch(()->c1, id_other) == c1
@test remotecall_fetch(()->isconst(Main, :c1), id_other)

# Globals with the name of an export of Base, which the worker's Main has through `using`.
global im = [1, 2]
@test remotecall_fetch(()->im, id_other) == [1, 2]
im = 3
@test remotecall_fetch(()->im, id_other) === 3
const cis = fill(1., 10)
@test remotecall_fetch(()->cis, id_other) == cis
@test remotecall_fetch(()->isconst(Main, :cis), id_other)
# An explicit import can't be redefined, but the same value is ok.
remotecall_wait(Core.eval, id_other, Main, :(import Base: cispi))
const cispi = Base.cispi
@test remotecall_fetch(()->cispi(1), id_other) == -1

# Test same calls with local vars
function wrapped_var_ser_tests()
    # bitstypes
    local lv1 = 1
    @test remotecall_fetch(()->lv1, id_other) == lv1
    @test !remotecall_fetch(()->isdefined(Main, :lv1), id_other)
    for i in 2:5
        lv1 = i
        @test remotecall_fetch(()->lv1, id_other) == i
    end

    # non-bitstypes
    local lv2 = zeros(10)
    for i in 1:5
        lv2[i] = i
        @test remotecall_fetch(()->lv2, id_other) == lv2
    end

    # nested anon functions
    local lf1 = x->x
    local lf2 = x->lf1(x)
    v = rand()
    @test remotecall_fetch(lf2, id_other, v) == v
    @test remotecall_fetch(x->lf2(x), id_other, v) == v
end

wrapped_var_ser_tests()

# A function that comes back in a result does not change globals that this process has defined itself.
function eval_other(ex)
    remotecall_fetch(Core.eval, id_other, Main, Expr(:block, ex, nothing))
end
global own_n = 1
global own_v = [1]
global own_f = ()->(own_n, own_v)
@everywhere struct OwnGlobalsProbe
    f
end
for wrap in (identity, f->(f,), OwnGlobalsProbe, f->throw(OwnGlobalsProbe(f)))
    global own_n = 1
    global own_v = [1]
    go = RemoteChannel(id_other)
    fut = remotecall((wrap, f)->(take!(go); wrap(f)), id_other, wrap, own_f)
    global own_n = 2
    global own_v = [2]
    put!(go, nothing)
    try
        fetch(fut)
    catch ex
        @test (ex::RemoteException).captured.ex isa OwnGlobalsProbe
    end
    @test (own_n, own_v) == (2, [2])
end
# also if the function was made on the worker
eval_other(:(own_n = 3; own_v = [3]; make_own_f() = ()->(own_n, own_v)))
@test invokelatest(remotecall_fetch(()->Main.make_own_f(), id_other)) == (2, [2])
# A call still brings the values of its caller, although a result has brought them before.
eval_other(:(own_from_call = remotecall_fetch(()->(own_n, own_v), 1)))
@test remotecall_fetch(()->Main.own_from_call, id_other) == (3, [3])
# They are still globals that this process has defined.
eval_other(:(own_n = 4; own_v = [4]))
@test invokelatest(remotecall_fetch(()->Main.make_own_f(), id_other)) == (3, [3])

# Globals that only the worker has are set here, and set again until this process assigns them.
eval_other(:(only_n = 1; only_v = [1]; make_only_f() = ()->(only_n, only_v)))
get_only() = invokelatest(remotecall_fetch(()->Main.make_only_f(), id_other))
@test get_only() == (1, [1])
eval_other(:(only_n = 2; only_v = [2]))
@test get_only() == (2, [2])
eval_other(:(only_n = 3; only_v[1] = 3))
@test get_only() == (3, [3])
global only_n = 4
global only_v = nothing
eval_other(:(only_n = 5; only_v = [5]))
GC.gc()
@test get_only() == (4, nothing)
clear!([:only_n, :only_v], 1)
eval_other(:(only_v = [6]))
@test get_only() == (5, [6])

# They are also set if Main has another global of this name through `using`.
module OwnGlobalsUsing
    export using_n
    using_n = 1
end
using .OwnGlobalsUsing
eval_other(:(using_n = 2; make_using_f() = ()->using_n))
@test invokelatest(remotecall_fetch(()->Main.make_using_f(), id_other)) == 2
@test OwnGlobalsUsing.using_n == 1

# A worker keeps its own globals, too, but not if process 1 gives it the function.
@everywhere own_id = myid()
@everywhere make_id_f() = ()->own_id
let other2 = first(p for p in workers() if p != id_other)
    @test remotecall_fetch(p->(remotecall_fetch(make_id_f, p); getglobal(Main, :own_id)), id_other, other2) == id_other
end
let jobs = RemoteChannel(()->Channel{Any}(1))
    for i in 1:3
        global own_id = -i
        put!(jobs, ()->own_id)
        @test remotecall_fetch(ch->invokelatest(take!(ch)), id_other, jobs) == -i
    end
    # what has been sent with a result is not sent again with a call
    global own_cnt = TestSerCnt([1])
    put!(jobs, ()->own_cnt.v)
    @test remotecall_fetch(ch->invokelatest(take!(ch)), id_other, jobs) == [1]
    @test remotecall_fetch(()->own_cnt.v, id_other) == [1]
    @test testsercnt_d[objectid(own_cnt)] == 1
end

# Test internal data structures being cleaned up upon gc.
global ids_cleanup = fill(1., 6)
global ids_func = ()->ids_cleanup

clust_ser = (Distributed.worker_from_id(id_other)).w_serializer
@test remotecall_fetch(ids_func, id_other) == ids_cleanup

# TODO Add test for cleanup from `clust_ser.tnobj_parts`

# reported github issues - Mostly tests with globals and various distributed macros
#2669, #5390
v2669=10
@test fetch(@spawnat :any (1+v2669)) == 11

#12367
refs = []
if true
    n = 10
    for p in procs()
        push!(refs, @spawnat p begin
            @sync for i in 1:n
                nothing
            end
        end)
    end
end
foreach(wait, refs)

#6760
if true
    a = 2
    x = @distributed (vcat) for k=1:2
        sin(a)
    end
end
@test x == map(_->sin(2), 1:2)

let thrown = false
    try
        remotecall_fetch(sqrt, 2, -1)
    catch e
        thrown = true
        local b = IOBuffer()
        showerror(b, e)
        @test occursin("sqrt was called with a negative real argument", String(take!(b)))
    end
    @test thrown
end

# issue #34333
let
    @test fetch(remotecall(Float64, id_other, 1)) == Float64(1)
    @test fetch(remotecall_wait(Float64, id_other, 1)) == Float64(1)
    @test remotecall_fetch(Float64, id_other, 1) == Float64(1)
end

#19463
function foo19463()
    w1 = workers()[1]
    w2 = workers()[2]
    w3 = workers()[3]

    b1 = () -> 1
    b2 = () -> fetch(@spawnat w1 b1()) + 1
    b3 = () -> fetch(@spawnat w2 b2()) + 1
    b4 = () -> fetch(@spawnat w3 b3()) + 1
    b4()
end
@test foo19463() == 4

# Testing clear!
function setup_syms(n, pids)
    syms = []
    for i in 1:n
        symstr = string("clrtest", randstring())
        sym = Symbol(symstr)
        eval(:(global $sym = rand()))
        for p in pids
            eval(:(@test $sym == remotecall_fetch(()->$sym, $p)))
            eval(:(@test remotecall_fetch(isdefined, $p, Main, Symbol($symstr))))
        end
        push!(syms, sym)
    end
    syms
end

function test_clear(syms, pids)
    for p in pids
        for sym in syms
            remote_val = remotecall_fetch(()->getfield(Main, sym), p)
            @test remote_val === nothing
            @test remote_val != getfield(Main, sym)
        end
    end
end

syms = setup_syms(1, [id_other])
clear!(syms[1], id_other)
test_clear(syms, [id_other])

syms = setup_syms(1, workers())
clear!(syms[1], workers())
test_clear(syms, workers())

syms = setup_syms(3, [id_other])
clear!(syms, id_other)
test_clear(syms, [id_other])

syms = setup_syms(3, workers())
clear!(syms, workers())
test_clear(syms, workers())

# A global that was cleared is sent again with the next call that uses it.
global clr_a = [1, 2]
global clr_s = "text"
global clr_f = ()->(clr_a, clr_s)
const clr_c = "const"
@test remotecall_fetch(clr_f, id_other) == ([1, 2], "text")
@test remotecall_fetch(()->clr_c, id_other) == "const"
for clear in (()->clear!([:clr_a, :clr_s], id_other),
              ()->clear!((:clr_a, :clr_s)),
              # This clears the first two, although the constant can't be cleared.
              ()->@test_throws CompositeException clear!([:clr_a, :clr_s, :clr_c], id_other))
    clear()
    @test remotecall_fetch(getfield, id_other, Main, :clr_a) === nothing
    @test remotecall_fetch(clr_f, id_other) == ([1, 2], "text")
    @test remotecall_fetch(()->clr_a, id_other) == [1, 2]
end

# But only once, and only to the processes where it was cleared.
let other = first(filter(!=(id_other), workers()))
    @test remotecall_fetch(clr_f, other) == ([1, 2], "text")
    for p in (id_other, other)
        @test remotecall_fetch(Core.eval, p, Main, :(clr_a[1] = 3)) == 3
    end
    @test remotecall_fetch(clr_f, id_other) == ([3, 2], "text")
    clear!(:clr_a, id_other)
    @test remotecall_fetch(clr_f, id_other) == ([1, 2], "text")
    @test remotecall_fetch(clr_f, other) == ([3, 2], "text")
end

# The same if the global is used by an inner function, or by a function in the value of another one.
global clr_g = x->sum(y->y * length(clr_a), x)
global clr_h = [y->y * length(clr_a)]
global clr_k = x->clr_h[1](x)
@test remotecall_fetch(clr_g, id_other, [1, 2]) == 6
@test remotecall_fetch(clr_k, id_other, 2) == 4
clear!(:clr_a, id_other)
@test remotecall_fetch(clr_g, id_other, [1, 2]) == 6
clear!(:clr_a, id_other)
@test remotecall_fetch(clr_k, id_other, 2) == 4

# The same with a CachingPool that has sent the function before, also for a number.
global clr_n = 1
let pool = CachingPool([id_other]), f = ()->(clr_a, clr_n)
    @test remotecall_fetch(f, pool) == ([1, 2], 1)
    clear!([:clr_a, :clr_n], id_other)
    @test remotecall_fetch(f, pool) == ([1, 2], 1)
end

# Test partial recovery from a deserialization error in CapturedException
try
    expr = quote
                mutable struct DontExistOn1
                    x
                end
                throw(BoundsError(DontExistOn1(1), 1))
           end

    remotecall_fetch(()->eval(expr), id_other)
    error("unexpected")
catch ex
    @test isa(ex.captured.ex.exceptions[1].ex, ErrorException)
    @test occursin("BoundsError", ex.captured.ex.exceptions[1].ex.msg)
    ex = ex.captured.ex.exceptions[2].ex
    @test (ex::UndefVarError).var === :DontExistOn1
end

let
    # creates a new worker in a different folder and tries to include file
    tmp_dir = mktempdir()
    tmp_dir2 = joinpath(tmp_dir, "2")
    tmp_file = joinpath(tmp_dir2, "testfile")
    tmp_file2 = joinpath(tmp_dir2, "testfile2")
    proc = addprocs_with_testenv(1, dir=tmp_dir)
    try
        mkdir(tmp_dir2)
        write(tmp_file, "23.32 + 32 + myid() + include(\"testfile2\")")
        write(tmp_file2, "myid() * 2")
        function test_include_fails_to_open_file(fname)
            try
                include(fname)
            catch exc
                path = joinpath(@__DIR__, fname)
                @test exc isa SystemError
                @test exc.prefix == "opening file $(repr(path))"
            end
        end
        test_include_fails_to_open_file("testfile")
        test_include_fails_to_open_file("testfile2")
        test_include_fails_to_open_file(joinpath("2", "testfile2"))
        @test include(tmp_file) == 58.32
        @test remotecall_fetch(include, proc[1], joinpath("2", "testfile")) == 55.32 + proc[1] * 3
    finally
        rmprocs(proc)
        rm(tmp_file, force=true)
        rm(tmp_file2, force=true)
        rm(tmp_dir2, force=true)
        #rm(tmp_dir, force=true)
    end
end
# cookie and command line option `--worker` tests. remove workers, set cookie and test
struct WorkerArgTester <: ClusterManager
    worker_opt
    write_cookie
end

function launch(manager::WorkerArgTester, params::Dict, launched::Array, c::Condition)
    dir = params[:dir]
    exename = params[:exename]
    exeflags = params[:exeflags]

    cmd = `$exename $exeflags --bind-to $(Distributed.LPROC.bind_addr) $(manager.worker_opt)`
    cmd = pipeline(detach(setenv(cmd, dir=dir)))
    io = open(cmd, "r+")
    manager.write_cookie && Distributed.write_cookie(io)

    wconfig = WorkerConfig()
    wconfig.process = io
    wconfig.io = io.out
    push!(launched, wconfig)

    notify(c)
end
manage(::WorkerArgTester, ::Integer, ::WorkerConfig, ::Symbol) = nothing

nprocs()>1 && rmprocs(workers())

npids = addprocs_with_testenv(WorkerArgTester(`--worker`, true))
@test remotecall_fetch(myid, npids[1]) == npids[1]
rmprocs(npids)

cluster_cookie("")  # An empty string is a valid cookie
npids = addprocs_with_testenv(WorkerArgTester(`--worker=`, false))
@test remotecall_fetch(myid, npids[1]) == npids[1]
rmprocs(npids)

cluster_cookie("foobar") # custom cookie
npids = addprocs_with_testenv(WorkerArgTester(`--worker=foobar`, false))
@test remotecall_fetch(myid, npids[1]) == npids[1]

# tests for start_worker options to retain stdio (issue #31035)
struct RetainStdioTester <: ClusterManager
    close_stdin::Bool
    stderr_to_stdout::Bool
end

function launch(manager::RetainStdioTester, params::Dict, launched::Array, c::Condition)
    dir = params[:dir]
    exename = params[:exename]
    exeflags = params[:exeflags]

    jlcmd = "using Distributed; start_worker(\"\"; close_stdin=$(manager.close_stdin), stderr_to_stdout=$(manager.stderr_to_stdout));"
    cmd = detach(setenv(`$exename $exeflags --bind-to $(Distributed.LPROC.bind_addr) -e $jlcmd`, dir=dir))
    proc = open(cmd, "r+")

    wconfig = WorkerConfig()
    wconfig.process = proc
    wconfig.io = proc.out
    push!(launched, wconfig)

    notify(c)
end
manage(::RetainStdioTester, ::Integer, ::WorkerConfig, ::Symbol) = nothing


nprocs()>1 && rmprocs(workers())
cluster_cookie("")

for close_stdin in (true, false), stderr_to_stdout in (true, false)
    local npids = addprocs_with_testenv(RetainStdioTester(close_stdin,stderr_to_stdout))
    @test remotecall_fetch(myid, npids[1]) == npids[1]
    if close_stdin
        @test remotecall_fetch(()->stdin === devnull && !isreadable(stdin), npids[1])
    else
        @test remotecall_fetch(()->stdin !== devnull && isopen(stdin) && isreadable(stdin), npids[1])
    end
    @test stderr_to_stdout == remotecall_fetch(()->(stderr === stdout), npids[1])
    rmprocs(npids)
end

# Issue # 22865
# Must be run on a new cluster, i.e., all workers must be in the same state.
@assert nprocs() == 1
p1,p2 = addprocs_with_testenv(2)
@everywhere f22865(p) = remotecall_fetch(x->x.*2, p, fill(1.,2))
@test fill(2.,2) == remotecall_fetch(f22865, p1, p2)
rmprocs(p1, p2)

function reuseport_tests()
    # Run the test on all processes.
    results = asyncmap(procs()) do p
        remotecall_fetch(p) do
            ports_lower = []        # ports of pids lower than myid()
            ports_higher = []       # ports of pids higher than myid()
            for w in Distributed.PGRP.workers
                w.id == myid() && continue
                port = Sockets._sockname(w.r_stream, true)[2]
                if (w.id == 1)
                    # master connects to workers
                    push!(ports_higher, port)
                elseif w.id < myid()
                    push!(ports_lower, port)
                elseif w.id > myid()
                    push!(ports_higher, port)
                end
            end
            @assert (length(ports_lower) + length(ports_higher)) == nworkers()
            for portset in [ports_lower, ports_higher]
                if (length(portset) > 0) && (length(unique(portset)) != 1)
                    @warn "SO_REUSEPORT TESTS FAILED. UNSUPPORTED/OLDER UNIX VERSION?"
                    return 0
                end
            end
            return myid()
        end
    end

    # Ensure that the code has indeed been successfully executed everywhere
    return all(in(results), procs())
end

# Test that the client port is reused. SO_REUSEPORT may not be supported on
# all UNIX platforms, Linux kernels prior to 3.9 and older versions of OSX
@assert nprocs() == 1
addprocs_with_testenv(4; lazy=false)

skip_reuseexport = ccall(:jl_has_so_reuseport, Int32, ()) != 1
skip_reuseexport && @debug "SO_REUSEPORT support missing, reuseport_tests skipped"
@test reuseport_tests() skip = skip_reuseexport

# issue #27933
a27933 = :_not_defined_27933
@test remotecall_fetch(()->a27933, first(workers())) === a27933

# PR #28651
for T in (UInt8, Int8, UInt16, Int16, UInt32, Int32, UInt64)
    local n = @distributed (+) for i in Base.OneTo(T(10))
        i
    end
    @test n == 55
end

# issue #28966
let code = """
    import Distributed
    Distributed.addprocs(1)
    Distributed.@everywhere f() = myid()
    for w in Distributed.workers()
        @assert Distributed.remotecall_fetch(f, w) == w
    end
    """
    @test success(`$(Base.julia_cmd()) --startup-file=no -e $code`)
end

# PR 32431: tests for internal Distributed.head_and_tail
let (h, t) = Distributed.head_and_tail(1:10, 3)
    @test h == 1:3
    @test collect(t) == 4:10
end
let (h, t) = Distributed.head_and_tail(1:10, 0)
    @test h == []
    @test collect(t) == 1:10
end
let (h, t) = Distributed.head_and_tail(1:3, 5)
    @test h == 1:3
    @test collect(t) == []
end
let (h, t) = Distributed.head_and_tail(1:3, 3)
    @test h == 1:3
    @test collect(t) == []
end
let (h, t) = Distributed.head_and_tail(Int[], 3)
    @test h == []
    @test collect(t) == []
end
let (h, t) = Distributed.head_and_tail(Int[], 0)
    @test h == []
    @test collect(t) == []
end

# issue #35937
let e = @test_throws RemoteException pmap(1) do _
            wait(@async error(42))
        end
    # check that the inner TaskFailedException is correctly formed & can be printed
    es = sprint(showerror, e.value)
    @test contains(es, ":\nTaskFailedException\nStacktrace:\n")
    @test contains(es, "\n\n    nested task error:")
    @test contains(es, "\n\n    nested task error: 42\n")
end

# issue #27429, propagate relative `include` path to workers
@everywhere include("includefile.jl")
for p in procs()
    @test @fetchfrom(p, i27429) == 27429
end

# Propagation of package environments for local workers (#28781)
let julia = `$(Base.julia_cmd()) --startup-file=no`; mktempdir() do tmp
    project = mkdir(joinpath(tmp, "project"))
    depots = [mkdir(joinpath(tmp, "depot1")), mkdir(joinpath(tmp, "depot2"))]
    load_path = [mkdir(joinpath(tmp, "load_path")), "@stdlib", "@"]
    shipped_depots = String[] # stdlib caches
    Base.append_bundled_depot_path!(shipped_depots)

    env = Dict(
        # needs a trailing pathsep to access the stdlib depot
        "JULIA_DEPOT_PATH" => join(depots, pathsep) * pathsep,
        "JULIA_LOAD_PATH" => join(load_path, pathsep),
        # Explicitly propagate `TMPDIR`, in the event that we're running on a
        # CI system where `TMPDIR` is special.
        "TMPDIR" => dirname(tmp),
    )
    setupcode = """
    using Distributed, Test
    @everywhere begin
        depot_path() = DEPOT_PATH
        load_path() = LOAD_PATH
        active_project() = Base.ACTIVE_PROJECT[]
    end
    """
    testcode = setupcode * """
    for w in workers()
        @test remotecall_fetch(depot_path, w)          == DEPOT_PATH
        @test remotecall_fetch(load_path, w)           == LOAD_PATH
        @test remotecall_fetch(Base.load_path, w)      == Base.load_path()
        @test remotecall_fetch(active_project, w)      == Base.ACTIVE_PROJECT[]
        @test remotecall_fetch(Base.active_project, w) == Base.active_project()
    end
    """
    # No active project
    extracode = """
    for w in workers()
        @test remotecall_fetch(active_project, w) === Base.ACTIVE_PROJECT[] === nothing
    end
    """
    cmd = setenv(`$(julia) -p1 -e $(testcode * extracode)`, env)
    @test success(pipeline(cmd; stdout, stderr))
    # --project
    extracode = """
    for w in workers()
        @test remotecall_fetch(active_project, w) == Base.ACTIVE_PROJECT[] ==
              $(repr(project))
    end
    """
    cmd = setenv(`$(julia) --project=$(project) -p1 -e $(testcode * extracode)`, env)
    @test success(pipeline(cmd; stdout, stderr))
    # JULIA_PROJECT
    cmd = setenv(`$(julia) -p1 -e $(testcode * extracode)`,
                 (env["JULIA_PROJECT"] = project; env))
    @test success(pipeline(cmd; stdout, stderr))
    # Pkg.activate(...)
    activateish = """
    Base.ACTIVE_PROJECT[] = $(repr(project))
    using Distributed
    addprocs(1)
    """
    cmd = setenv(`$(julia) -e $(activateish * testcode * extracode)`, env)
    @test success(pipeline(cmd; stdout, stderr))
    # JULIA_(LOAD|DEPOT)_PATH
    shufflecode = """
    function reverse_first_two(depots)
        custom_depots = depots[1:2]
        standard_depots = depots[3:end]
        custom_depots = reverse(custom_depots)
        return append!(custom_depots, standard_depots)
    end
    new_depots = reverse_first_two(DEPOT_PATH)
    append!(empty!(DEPOT_PATH), new_depots)
    l = reverse(LOAD_PATH)
    append!(empty!(LOAD_PATH), l)
    """
    addcode = """
    using Distributed
    addprocs(1) # after shuffling
    """
    extracode = """
    for w in workers()
        @test remotecall_fetch(load_path, w) == $(repr(reverse(load_path)))
        @test remotecall_fetch(depot_path, w) == $(repr(vcat(reverse(depots), shipped_depots)))
    end
    """
    cmd = setenv(`$(julia) -e $(shufflecode * addcode * testcode * extracode)`, env)
    @test success(pipeline(cmd; stdout, stderr))
    # Mismatch when shuffling after proc addition
    failcode = shufflecode * setupcode * """
    for w in workers()
        @test remotecall_fetch(load_path, w) == reverse(LOAD_PATH) == $(repr(load_path))
        @test remotecall_fetch(depot_path, w) == reverse_first_two(DEPOT_PATH) == $(repr(vcat(depots, shipped_depots)))
    end
    """
    cmd = setenv(`$(julia) -p1 -e $(failcode)`, env)
    @test success(pipeline(cmd; stdout, stderr))
    # Passing env or exeflags to addprocs(...) to override defaults
    envcode = """
    using Distributed
    project = mktempdir()
    env = Dict(
        "JULIA_LOAD_PATH" => string(LOAD_PATH[1], $(repr(pathsep)), "@stdlib"),
        "JULIA_DEPOT_PATH" => DEPOT_PATH[1] * $(repr(pathsep)),
        "TMPDIR" => ENV["TMPDIR"],
    )
    addprocs(1; env = env, exeflags = `--project=\$(project)`)
    env["JULIA_PROJECT"] = project
    addprocs(1; env = env)
    """ * setupcode * """
    for w in workers()
        @test remotecall_fetch(depot_path, w)          == vcat(DEPOT_PATH[1], $(repr(shipped_depots)))
        @test remotecall_fetch(load_path, w)           == [LOAD_PATH[1], "@stdlib"]
        @test remotecall_fetch(active_project, w)      == project
        @test remotecall_fetch(Base.active_project, w) == joinpath(project, "Project.toml")
    end
    """
    cmd = setenv(`$(julia) -e $(envcode)`, env)
    @test success(pipeline(cmd; stdout, stderr))
end end

include("splitrange.jl")

# Clear all workers for timeout tests (issue #45785)
nprocs() > 1 && rmprocs(workers())
begin
    # First, assert that we get no messages when we close a cooperative worker
    w = only(addprocs(1))
    @test_nowarn begin
        wait(rmprocs([w]))
    end

    # Next, ensure we get a log message when a worker does not cleanly exit
    w = only(addprocs(1))
    @test_logs (:warn, r"Sending SIGQUIT") match_mode=:any begin
        remote_do(w) do
            # Cause the 'exit()' message that `rmprocs()` sends to do nothing
            Core.eval(Base, :(exit() = nothing))
            # Hide the trace that `rmprocs()` will cause this worker to show
            redirect_stderr(devnull)
            # The SIGQUIT is expected, do not dump core (RLIMIT_CORE == 4)
            Sys.isunix() && ccall(:setrlimit, Cint, (Cint, Ref{NTuple{2,Int64}}), 4, (0, 0))
        end
        wait(rmprocs([w]))
    end
end

# Runs the exit hook while a message is read
struct ExitOnArrival end
function Serialization.deserialize(::Serialization.AbstractSerializer, ::Type{ExitOnArrival})
    Distributed.terminate_all_workers()
    return ExitOnArrival()
end

# A message to a worker that doesn't read is never complete. Removing the worker must not wait for it.
@testset "remove a worker while sending to it" begin
    worker = Distributed.worker_from_id(only(addprocs(1)))
    process = worker.config.process
    try
        remote_do(worker.id) do
            # This process will get a SIGQUIT, see above
            redirect_stderr(devnull)
            Sys.isunix() && ccall(:setrlimit, Cint, (Cint, Ref{NTuple{2,Int64}}), 4, (0, 0))
            while true
                Libc.systemsleep(0.01)
            end
        end
        call = @async remotecall_fetch(length, worker.id, zeros(8 * 10^6))
        unsent() = ccall(:uv_stream_get_write_queue_size, Csize_t, (Ptr{Cvoid},), worker.w_stream.handle)
        if Sys.iswindows() # can take a message of any size from us at once
            timedwait(() -> unsent() > 0, 1)
        else
            @test timedwait(() -> unsent() > 0, 60) === :ok
        end

        removal = @async rmprocs(worker.id; waitfor=1)
        @test timedwait(() -> istaskdone(removal), 60) === :ok
        @test_throws "not terminated after 1 seconds" istaskdone(removal) && throw(removal.result)
        @test !istaskdone(call)

        # the signals are sent although `exit` can't be
        @async kill(worker.manager, worker.id, worker.config; exit_timeout=1, profile_wait=1)
        @test timedwait(() -> process_exited(process), 60) === :ok
        @test timedwait(() -> istaskfailed(call), 60) === :ok
    finally
        process_running(process) && kill(process, Base.SIGKILL)
    end

    # The same when the process exits. With `-e`, ^C would be an exception.
    mktempdir() do dir
        @testset for by_signal in (Sys.iswindows() ? (false,) : (false, true))
            file = joinpath(dir, "read$by_signal")
            script = joinpath(dir, "script.jl")
            write(script, """
                using Distributed
                pid = only(addprocs(1))
                a = zeros(8 * 10^6)
                remotecall_fetch(length, pid, a)
                remote_do(pid) do
                    redirect_stderr(devnull)  # losing the connection is an error
                    while isdir($(repr(dir))) && !isfile($(repr(file)))
                        Libc.systemsleep(0.01)
                        Base.@cancel_check  # `exit` interrupts it
                    end
                end
                println("sending")
                $(by_signal ? "" : "@async") remotecall_fetch(length, pid, a)
                sleep(1)
                exit(7)
                """)
            err = joinpath(dir, "stderr")
            process = open(pipeline(`$test_exename $test_exeflags $script`; stderr=err))
            try
                @test readuntil(process, "sending\n") == ""
                if by_signal
                    sleep(1)
                    kill(process, Base.SIGINT)
                end
                @test timedwait(() -> process_exited(process), 60) === :ok
                @test by_signal ? process.termsignal == Base.SIGINT : process.exitcode == 7
                by_signal || @test occursin("Forcibly interrupting busy workers", read(err, String))
            finally
                process_running(process) && kill(process, Base.SIGKILL)
                touch(file)  # so that the worker ends
                close(process)
            end
        end
    end

    # exit hooks on top of the task that reads from the worker
    @test_logs min_level=Base.CoreLogging.Warn begin
        worker = Distributed.worker_from_id(only(addprocs(1)))
        remotecall_wait(() -> redirect_stderr(devnull), worker.id)
        Distributed.remotecall_eval(Main, worker.id, :(struct ExitOnArrival end))
        remote_do(() -> remote_do(identity, 1, Main.ExitOnArrival()), worker.id)
        @test timedwait(() -> process_exited(worker.config.process), 60) === :ok
        @test timedwait(() -> worker.id in Distributed.map_del_wrkr, 60) === :ok
    end

    # exit hooks on top of the task that writes the message, or of its caller: there is nothing to wait for
    for held_lock in (:w_stream, :send_lock)
        worker = Distributed.worker_from_id(only(addprocs(1)))
        remotecall_wait(() -> redirect_stderr(devnull), worker.id)  # losing the connection is an error
        @test_logs min_level=Base.CoreLogging.Warn begin
            @lock getproperty(worker, held_lock) Distributed.terminate_all_workers()
        end
        @test timedwait(() -> process_exited(worker.config.process), 60) === :ok
    end

    # The task that tells a worker about dropped references can wait for the same lock. The exit doesn't
    # wait for that task then.
    process = open(`$test_exename $test_exeflags -e '
        using Distributed
        pid = only(addprocs(1))
        remotecall_wait(() -> redirect_stderr(devnull), pid)
        lock(Distributed.worker_from_id(pid).w_stream)
        finalize(Future(pid))
        sleep(1)
        exit(7)'`)
    @test timedwait(() -> process_exited(process), 60) === :ok
    @test process_exited(process) && process.exitcode == 7
    process_running(process) && kill(process, Base.SIGKILL)
    close(process)

    # an interrupt of `rmprocs` ends only the wait
    pid = only(addprocs(1))
    source = Base.CancellationTokenSource()
    Base.cancel!(source)
    Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
        @test_throws Base.CancellationRequest rmprocs(pid)
    end
    @test timedwait(() -> pid in Distributed.map_del_wrkr, 60) === :ok
end

# What `exit()` does with workers that are busy, but with a shorter time limit
@testset "exit with busy workers" begin
    # `manage` does nothing for the last one, and it isn't known to run on this host
    pids = [addprocs(3); addprocs(WorkerArgTester(`--worker`, true))]
    interruptible, busy, idle, foreign = Distributed.worker_from_id.(pids)
    processes = [w.config.process for w in (interruptible, busy, idle)]
    dir = mktempdir()
    file = joinpath(dir, "interrupted")
    try
        foreach(pid -> remotecall_wait(() -> redirect_stderr(devnull), pid), pids)
        remote_do(interruptible.id) do
            try
                while true
                    Base.@cancel_check
                end
            finally
                touch(file)
            end
        end
        for w in (busy, foreign)
            remote_do(() -> while true; Libc.systemsleep(0.01); end, w.id)
        end
        rmprocs(busy.id; waitfor=0)  # waits in another task, and ends the worker after 21 s
        @async remotecall_fetch(length, foreign.id, zeros(8 * 10^6))

        @test_logs (:warn, r"Forcibly interrupting") (:error, r"Unable to terminate") match_mode=:any begin
            exiting = @async Distributed.terminate_all_workers(; waitfor=1)
            @test timedwait(() -> istaskdone(exiting), 15) === :ok
        end
        @test timedwait(() -> all(process_exited, processes), 5) === :ok
        # On Windows, an interrupt ends the process
        Sys.iswindows() || @test isfile(file)
        @test !isopen(foreign.w_stream)
    finally
        for w in (interruptible, busy, idle, foreign)
            kill(w.config.process, Base.SIGKILL)
        end
        rm(dir; recursive=true)
    end
end

# Test that a worker doesn't outlive its connection to master. The misbehaving master is simulated here.
let io = Distributed.launch_local_worker(; exename=test_exename)
    try
        host, port = Distributed.read_worker_host_port(io.out)
        sock = connect(host, port)

        # act like pid 1 on the wire, without registering a `Worker` for it here; nothing
        # local refers to the pid we hand it
        Distributed.send_connection_hdr(sock, true)
        hdr = Distributed.MsgHeader(Distributed.RRID(0, 0), Distributed.RRID(0, 0))
        join_message = Distributed.JoinPGRPMsg(maximum(procs()) + 1, [], :all_to_all, false, false)
        Distributed.write_msg(sock, Distributed.ClusterSerializer(sock), hdr, join_message)
        flush(sock)

        # the worker is primed once it answers
        @test Distributed.process_hdr(sock, false) isa VersionNumber
        _, msg = Distributed.read_msg(sock, Distributed.ClusterSerializer(sock))
        @test msg isa Distributed.JoinCompleteMsg
        @test process_running(io)

        close(io)     # nothing reads its stderr pipe now, so reporting throws EPIPE
        close(sock)   # and pid 1 is gone, so its message loop sees an EOFError

        watchdog = Timer(_ -> kill(io, Base.SIGKILL), 60)   # never hang the suite on this
        wait(io)
        close(watchdog)
        @test io.exitcode == 1
    finally
        # don't leak the worker if anything above threw
        process_running(io) && kill(io, Base.SIGKILL)
        close(io)
    end
end

# The same if the master is gone before it has connected, so that the worker waits for it in vain.
let io = Distributed.launch_local_worker(; exename=test_exename,
                                         env=Distributed.local_worker_env(Dict("JULIA_WORKER_TIMEOUT" => "2")))
    try
        Distributed.read_worker_host_port(io.out)
        close(io)     # as above, reporting throws EPIPE

        watchdog = Timer(_ -> kill(io, Base.SIGKILL), 60)   # never hang the suite on this
        wait(io)
        close(watchdog)
        @test io.exitcode == 1
    finally
        process_running(io) && kill(io, Base.SIGKILL)
        close(io)
    end
end

# If a message cannot be read, the reader skips it, up to the boundary after it. That starts with the
# byte of a 'y', which the message can also end with.
@testset "unreadable message that ends with the first byte of the boundary" begin
    pid = only(addprocs(1))
    try
        remotecall_wait(Core.eval, pid, Main, :(struct OnlyDefinedThere; x::Int; end))
        for str in ("happx", "happy", "yyy", "y")
            call = @async remotecall_fetch(Core.eval, pid, Main, :((OnlyDefinedThere(1), $str)))
            @test timedwait(() -> istaskdone(call), 30) === :ok
            @test istaskfailed(call)
            next = @async remotecall_fetch(+, pid, 40, 2)
            @test timedwait(() -> istaskdone(next), 30) === :ok && fetch(next) == 42
        end
    finally
        rmprocs(pid)
    end
end

# Run topology tests last after removing all workers, since a given
# cluster at any time only supports a single topology.
if nprocs() > 1
    rmprocs(workers())
end
include("threads.jl")
include("topology.jl")
