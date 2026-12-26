using Test
using Distributed
using Base.Iterators: product

exeflags = ("--startup-file=no",
            "--check-bounds=yes",
            "--depwarn=error",
            "--threads=2")

function call_on(f, wid, tid)
    remotecall(wid) do
        t = Task(f)
        ccall(:jl_set_task_tid, Cvoid, (Any, Cint), t, tid - 1)
        schedule(t)
        @assert Threads.threadid(t) == tid
        t
    end
end

# Run function on process holding the data to only serialize the result of f.
# This becomes useful for things that cannot be serialized (e.g. running tasks)
# or that would be unnecessarily big if serialized.
fetch_from_owner(f, rr) = remotecall_fetch(f ∘ fetch, rr.where, rr)

isdone(rr) = fetch_from_owner(istaskdone, rr)
isfailed(rr) = fetch_from_owner(istaskfailed, rr)

@testset "RemoteChannel allows put!/take! from thread other than 1" begin
    ws = ts = product(1:2, 1:2)

    # We want (the default) laziness, so that we wait for `Worker.c_state`!
    procs_added = addprocs(2; exeflags, lazy=true)

    @testset "from worker $w1 to $w2 via 1" for (w1, w2) in ws
        @testset "from thread $w1.$t1 to $w2.$t2" for (t1, t2) in ts
            p1 = procs_added[w1]
            p2 = procs_added[w2]
            chan_id = first(procs_added)
            chan = RemoteChannel(chan_id)
            send = call_on(p1, t1) do
                put!(chan, nothing)
            end
            recv = call_on(p2, t2) do
                take!(chan)
            end

            # Wait on the spawned tasks on the owner. Note that we use
            # timedwait() instead of @sync to avoid deadlocks.
            t1 = Threads.@spawn fetch_from_owner(wait, recv)
            t2 = Threads.@spawn fetch_from_owner(wait, send)
            @test timedwait(() -> istaskdone(t1), 60) == :ok
            @test timedwait(() -> istaskdone(t2), 60) == :ok

            # Check the tasks
            @test isdone(send)
            @test isdone(recv)

            @test !isfailed(send)
            @test !isfailed(recv)
        end
    end

    rmprocs(procs_added)
end

# JuliaLang/julia#29932
@testset "Reuse an array after put! on an unbuffered RemoteChannel" begin
    owner, taker = addprocs(2; exeflags=(exeflags[1:end-1]..., "--threads=4"))
    rc = RemoteChannel(() -> Channel{Vector{Int}}(0), owner)
    nproducers, nvalues = 4, 500
    producers = remotecall(owner) do
        @sync for p in 1:nproducers
            Threads.@spawn begin
                a = zeros(Int, 10^4)
                for i in 1:nvalues
                    put!(rc, fill!(a, i))
                    fill!(a, 0)
                end
            end
        end
    end
    takers = [remotecall(taker) do
                  map(_ -> (a = take!(rc); allequal(a) ? a[1] : 0), 1:(nproducers * nvalues ÷ 2))
              end for _ in 1:2]
    @test timedwait(() -> isready(producers), 60) === :ok
    if isready(producers)
        fetch(producers)
        @test sort!(reduce(vcat, fetch.(takers))) == repeat(1:nvalues; inner=nproducers)
    end
    rmprocs(owner, taker)
end

@testset "Concurrent construction of one remote reference" begin
    pid = only(addprocs(1; exeflags=(exeflags[1:end-1]..., "--threads=4")))
    ndups = remotecall_fetch(pid) do
        n = Threads.nthreads()
        count(1:1000) do _
            rrid = Distributed.RRID()
            arrived = Threads.Atomic{Int}(0)
            rs = Vector{Any}(undef, n)
            Threads.@threads :static for i in 1:n
                Threads.atomic_add!(arrived, 1)
                while arrived[] < n
                    GC.safepoint()
                end
                # what deserializing a reference does
                rs[i] = Future(myid(), rrid)
            end
            any(r -> r !== rs[1], rs)
        end
    end
    @test ndups == 0
    rmprocs(pid)
end

@testset "Concurrent numbering of objects for serialization" begin
    pid = only(addprocs(1; exeflags=(exeflags[1:end-1]..., "--threads=4")))
    # what sending functions to several workers and receiving functions from them does
    nambiguous, nreused, nlost = remotecall_fetch(pid) do
        nthreads = Threads.nthreads()
        n = 1000
        shared = [Ref(0) for _ in 1:n]
        own = [Ref(0) for _ in 1:nthreads, _ in 1:n]
        shared_numbers = zeros(UInt64, nthreads, n)
        own_numbers = zeros(UInt64, nthreads, n)
        arrived = Threads.Atomic{Int}(0)
        Threads.@threads :static for i in 1:nthreads
            s = Distributed.ClusterSerializer(IOBuffer())
            for j in 1:n
                Threads.atomic_add!(arrived, 1)
                while arrived[] < nthreads * j
                    GC.safepoint()
                end
                shared_numbers[i, j] = Distributed.object_number(s, shared[j])
                own_numbers[i, j] = Distributed.object_number(s, own[i, j])
            end
            for j in 1:n
                Distributed.remember_object(s, own[i, j], own_numbers[i, j])
            end
        end
        s = Distributed.ClusterSerializer(IOBuffer())
        return (count(!allequal, eachcol(shared_numbers)),
                length(own) - length(unique(own_numbers)),
                count(i -> Distributed.lookup_object_number(s, own_numbers[i]) !== own[i], eachindex(own)))
    end
    @test nambiguous == 0  # one object with several numbers
    @test nreused == 0     # one number for several objects
    @test nlost == 0
    rmprocs(pid)
end
