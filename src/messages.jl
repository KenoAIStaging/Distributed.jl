# This file is a part of Julia. License is MIT: https://julialang.org/license

abstract type AbstractMsg end


## Wire format description
#
# Each message has three parts, which are written in order to the worker's stream.
#  1) A header of type MsgHeader is serialized to the stream (via `serialize`).
#  2) A message of type AbstractMsg is then serialized.
#  3) Finally, a fixed boundary of 10 bytes is written.
#
# A process that cannot read a message skips it, with an error for the caller if the header names one.
# This includes types of messages that it does not know. So a new type can be added to the end of
# `msgtypes`, if older versions of Distributed can do without it.

# Message header stored separately from body to be able to send back errors if
# a deserialization error occurs when reading the message body.
struct MsgHeader
    response_oid::RRID
    notify_oid::RRID
    MsgHeader(respond_oid=RRID(0,0), notify_oid=RRID(0,0)) =
        new(respond_oid, notify_oid)
end

# Special oid (0,0) uses to indicate a null ID.
# Used instead of Union{Int, Nothing} to decrease wire size of header.
null_id(id) =  id == RRID(0, 0)

struct CallMsg{Mode} <: AbstractMsg
    f::Any
    args::Tuple
    kwargs
end
struct CallWaitMsg <: AbstractMsg
    f::Any
    args::Tuple
    kwargs
end
struct RemoteDoMsg <: AbstractMsg
    f::Any
    args::Tuple
    kwargs
end
struct ResultMsg <: AbstractMsg
    value::Any
end
# The process that gets this message has sent messages that could not be read, see `handle_unread`.
struct UnreadMsg <: AbstractMsg
    numbers::Vector{Int}
end


# Worker initialization messages
struct IdentifySocketMsg <: AbstractMsg
    from_pid::Int
end

struct IdentifySocketAckMsg <: AbstractMsg
end

struct JoinPGRPMsg <: AbstractMsg
    self_pid::Int
    other_workers::Array
    topology::Symbol
    enable_threaded_blas::Bool
    lazy::Bool
end
struct JoinCompleteMsg <: AbstractMsg
    cpu_threads::Int
    ospid::Int
end

# Avoiding serializing AbstractMsg containers results in a speedup
# of approximately 10%. Can be removed once module Serialization
# has been suitably improved.

const msgtypes = Any[CallWaitMsg, IdentifySocketAckMsg, IdentifySocketMsg,
                     JoinCompleteMsg, JoinPGRPMsg, RemoteDoMsg, ResultMsg,
                     CallMsg{:call}, CallMsg{:call_fetch}, UnreadMsg]

set_in_result!(s::AbstractSerializer, in_result::Bool) = nothing
set_in_result!(s::ClusterSerializer, in_result::Bool) = (s.in_result = in_result; nothing)

for (idx, tname) in enumerate(msgtypes)
    exprs = Any[ :(serialize(s, o.$fld)) for fld in fieldnames(tname) ]
    @eval function serialize_msg(s::AbstractSerializer, o::$tname)
        write(s.io, UInt8($idx))
        set_in_result!(s, $(tname === ResultMsg))
        $(exprs...)
        return nothing
    end
end

let msg_cases = :(@assert false "Message type index ($idx) expected to be between 1:$($(length(msgtypes)))")
    for i = length(msgtypes):-1:1
        mti = msgtypes[i]
        msg_cases = :(if idx == $i
                          $(Expr(:call, QuoteNode(mti), fill(:(deserialize(s)), fieldcount(mti))...))
                      else
                          $msg_cases
                      end)
    end
    @eval function deserialize_msg(s::AbstractSerializer)
        idx = read(s.io, UInt8)
        set_in_result!(s, idx == $(findfirst(==(ResultMsg), msgtypes)))
        return $msg_cases
    end
end

function send_msg_unknown(s::IO, header, msg)
    error("attempt to send to unknown socket")
end

function send_msg(s::IO, header, msg)
    id = worker_id_from_socket(s)
    if id > -1
        return send_msg(worker_from_id(id)::Worker, header, msg)
    end
    send_msg_unknown(s, header, msg)
end

function send_msg_now(s::IO, header, msg::AbstractMsg)
    id = worker_id_from_socket(s)
    if id > -1
        return send_msg_now(worker_from_id(id)::Worker, header, msg)
    end
    send_msg_unknown(s, header, msg)
end
function send_msg_now(w::Worker, header, msg)
    send_msg_(w, header, msg, true)
end

function send_msg(w::Worker, header, msg)
    send_msg_(w, header, msg, false)
end

function flush_gc_msgs(w::Worker)
    if !isdefined(w, :w_stream)
        return
    end
    add_msgs = nothing
    del_msgs = nothing
    @lock w.msg_lock begin
        if !w.gcflag # No work needed for this worker
            return
        end
        @atomic w.gcflag = false
        if !isempty(w.add_msgs)
            add_msgs = w.add_msgs
            w.add_msgs = Any[]
        end

        if !isempty(w.del_msgs)
            del_msgs = w.del_msgs
            w.del_msgs = Any[]
        end
    end
    if add_msgs !== nothing
        remote_do(add_clients, w, add_msgs)
    end
    if del_msgs !== nothing
        remote_do(del_clients, w, del_msgs)
    end
    return
end

# Boundary inserted between messages on the wire, used for recovering
# from deserialization errors. Picked arbitrarily.
# A size of 10 bytes indicates ~ ~1e24 possible boundaries, so chance of collision
# with message contents is negligible.
const MSG_BOUNDARY = UInt8[0x79, 0x8e, 0x8e, 0xf5, 0x6e, 0x9b, 0x2e, 0x97, 0xd5, 0x7d]

# Faster serialization/deserialization of MsgHeader and RRID
function serialize_hdr_raw(io, hdr)
    write(io, hdr.response_oid.whence, hdr.response_oid.id, hdr.notify_oid.whence, hdr.notify_oid.id)
end

function deserialize_hdr_raw(io)
    data = read!(io, Ref{NTuple{4,Int}}())[]
    return MsgHeader(RRID(data[1], data[2]), RRID(data[3], data[4]))
end

# Write one message in the wire format described at the top of this file. Takes a plain stream
# rather than a `Worker`, since the connection setup protocol (see `create_worker`) runs before
# either end has a `Worker` for the other. Locking and flushing `io` is the caller's job.
function write_msg(io::IO, serializer::AbstractSerializer, header, msg)
    reset_state(serializer)
    serialize_hdr_raw(io, header)
    invokelatest(serialize_msg, serializer, msg)  # io is wrapped in serializer
    write(io, MSG_BOUNDARY)
    return nothing
end

# The inverse, for readers that can let a deserialization error propagate. `message_handler_loop`
# reads its messages inline instead, so that it can recover from one by resynchronizing on the
# boundary.
function read_msg(io::IO, serializer::AbstractSerializer, boundary::Vector{UInt8}=similar(MSG_BOUNDARY))
    reset_state(serializer)
    header = deserialize_hdr_raw(io)
    msg = deserialize_msg(serializer)
    readbytes!(io, boundary, length(MSG_BOUNDARY))
    return header, msg
end

# The `io` of a worker's serializer. It keeps a message until all of it has been serialized, because
# `serialize` can throw at any point. If the first part of a message had been sent by then, the
# reader would take the next message for the rest of it.
mutable struct MsgBuffer{I<:IO} <: IO
    const stream::I
    const parts::Vector{Vector}
    buf::IOBuffer  # what follows `parts`
end
MsgBuffer(stream::IO) = MsgBuffer(stream, Vector[], IOBuffer())

write(io::MsgBuffer, b::UInt8) = write(io.buf, b)
unsafe_write(io::MsgBuffer, p::Ptr{UInt8}, n::UInt) = unsafe_write(io.buf, p, n)
isopen(io::MsgBuffer) = isopen(io.stream)
worker_id_from_socket(io::MsgBuffer) = worker_id_from_socket(io.stream)

# Large arrays are not copied. The new `Vector` keeps its length if `a` is resized before it is sent.
# `Bool`s are not written as they are in memory.
function serialize_array_data(io::MsgBuffer, a::Union{Array, Memory})
    if eltype(a) === Bool || sizeof(a) < SZ_UNBUFFERED_IO
        return serialize_array_data(io.buf, a)
    end
    push!(io.parts, take!(io.buf), a isa Array ? reshape(a, length(a)) : wrap(Array, a))
    return sizeof(a)
end

# Empty the buffer and return what was in it, to be written in this order.
function take_parts!(io::MsgBuffer)
    parts = push!(copy(io.parts), take!(io.buf))
    empty!(io.parts)
    io.buf = IOBuffer()  # the old one refers to its data until it is written to
    return parts
end

function serialize_to_parts(serializer::ClusterSerializer, header, msg)
    buffer = serializer.io::MsgBuffer
    empty!(serializer.msg_tnobjs)
    empty!(serializer.msg_glbs)
    try
        write_msg(buffer, serializer, header, msg)
        Base.@cancel_check  # once it is being sent, it is too late
    catch
        take_parts!(buffer)
        forget_msg(serializer)
        rethrow()
    end
    serializer.msg_number += 1
    return take_parts!(buffer)
end

# The caller waits for a result, so if it cannot be serialized, send the error instead.
function serialize_to_parts(serializer::ClusterSerializer, header, msg::ResultMsg)
    value = msg.value
    try
        return @invoke serialize_to_parts(serializer, header, msg::Any)
    catch e
        if !(value isa RemoteException)
            value = RemoteException(CapturedException(e, catch_backtrace()))
        elseif !(value.captured.ex isa ErrorException)
            # An exception that cannot be serialized. Send its text, as `e` alone doesn't tell why
            # the call failed.
            (; ex, processed_bt) = value.captured
            text = string(exception_text(ex), "\n(text of an exception of type ", typeof(ex),
                          " that cannot be serialized: ", exception_text(e), ")")
            value = RemoteException(value.pid, CapturedException(ErrorException(text), processed_bt))
        else
            rethrow()  # not even a text can be sent
        end
        return serialize_to_parts(serializer, header, ResultMsg(value))
    end
end

function exception_text(ex)
    try
        return invokelatest(sprint, showerror, ex; context=:limit=>true)
    catch
        return string(typeof(ex))
    end
end

# If `msg` is `nothing`, this only sends what has to go before the next message.
function send_msg_(w::Worker, header, msg, now::Bool)
    check_worker_state(w)
    opens_connection = msg isa Union{IdentifySocketMsg, IdentifySocketAckMsg}
    if myid() != 1 && !opens_connection
        wait(w.initialized)
    end
    cut_off_send(w) && return nothing
    @lock w.send_lock begin
        # the caller of the last message may have been interrupted while this waited for the lock
        cut_off_send(w) && return nothing
        pending = @atomic w.pending_send
        if pending !== nothing
            wait(pending[1]; throw=false)
            if istaskfailed(pending[1])
                (@atomic w.state) === W_CONNECTED && throw(ProcessExitedException(w.id))
                return nothing  # `w` is being removed, see `cut_off_send`
            end
            @atomic w.pending_send = nothing
        end
        handle_unread(w, now)
        opens_connection || send_abandoned_calls(w, now)
        msg === nothing && return nothing
        send_parts(w, serialize_to_parts(w.w_serializer, header, msg), now)
        !now && w.gcflag && flush_gc_msgs(w)
    end
    return nothing
end

function send_parts(w::Worker, parts::Vector{Vector}, now::Bool)
    now || return write_parts_in_task(w, parts)
    # The task that sends a result is only there for this, so nothing but its scope could
    # interrupt it. Don't wait for another task here: if `synctake` is a lock, as for stores
    # that are not a `Channel`, then the later it is unlocked, the more likely the next
    # `take_ref` locks it before `put_ref` does, and both hang.
    Base.ScopedValues.with(Base.CANCEL_TOKEN => nothing) do
        write_parts(w.w_stream, parts)
    end
    return nothing
end

# If a process cannot read a message, what the message was to bring must not count as sent. It tells the
# sender before it sends anything else. So when a caller gets the error, or any later answer, its next
# message brings all of that again.
function handle_unread(w::Worker, now::Bool)
    here, there = @lock w.msg_lock begin
        isempty(w.unread_here) && isempty(w.unread_there) && return nothing
        copy(w.unread_here), splice!(w.unread_there, 1:length(w.unread_there))
    end
    forget_unread(w.w_serializer, there)
    if !isempty(here)
        parts = serialize_to_parts(w.w_serializer, MsgHeader(), UnreadMsg(here))
        @lock w.msg_lock deleteat!(w.unread_here, 1:length(here))
        send_parts(w, parts, now)
    end
    return nothing
end

# A `take!` that was interrupted has to end before `w` gets what is sent later, such as a `put!`, and
# the other way round. The order in which tasks get `send_lock` doesn't ensure this, so whoever has it
# sends this first.
function send_abandoned_calls(w::Worker, now::Bool)
    calls = @lock w.msg_lock begin
        isempty(w.abandoned_calls) && return nothing
        copy(w.abandoned_calls)
    end
    parts = serialize_to_parts(w.w_serializer, MsgHeader(), RemoteDoMsg(cancel_calls, (calls,), (;)))
    @lock w.msg_lock deleteat!(w.abandoned_calls, 1:length(calls))
    send_parts(w, parts, now)
    return nothing
end

# This flushes the stream also if `flush_gc_msgs` is to follow: while the caller waits for this, another
# task can take over the messages that `flush_gc_msgs` sends, and that task may wait for `send_lock`.
function write_parts(io::IO, parts::Vector{Vector})
    @lock io begin
        for part in parts
            write(io, part)
        end
        flush(io)
    end
    return nothing
end

# If the caller is interrupted, this ends only the wait for the task, which goes on: if the rest of a
# message were missing, the reader would take the next message for it.
function write_parts_in_task(w::Worker, parts::Vector{Vector})
    source = Base.CancellationTokenSource()
    task = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(source)) do
        Threads.@spawn :samepool write_parts(w.w_stream, parts)
    end
    @atomic w.pending_send = (task, source, false)
    try
        wait(task; throw=false)
    catch
        @atomic w.pending_send = (task, source, true)
        rethrow()
    end
    @atomic w.pending_send = nothing
    istaskfailed(task) && throw(task.result)
    return nothing
end

# `rmprocs` and `exit` must not wait for the rest of a message whose caller was interrupted. Then close
# the connection instead of sending `exit`. The worker exits when it loses the connection.
function cut_off_send(w::Worker)
    pending = @atomic w.pending_send
    (@atomic w.state) === W_TERMINATING && pending !== nothing || return false
    task, source, interrupted = pending
    interrupted && !istaskdone(task) || return false
    Base.cancel!(source)
    close(w.w_stream)
    return true
end

function flush_gc_msgs()
    try
        for w in (PGRP::ProcessGroup).workers
            if isa(w,Worker) && ((@atomic w.state) == W_CONNECTED) && w.gcflag
                flush_gc_msgs(w)
            end
        end
    catch e
        bt = catch_backtrace()
        @async showerror(stderr, e, bt)
    end
end

function send_connection_hdr(io::IO, cookie=true)
    # For a connection initiated from the remote side to us, we only send the version,
    # else when we initiate a connection we first send the cookie followed by our version.
    # The remote side validates the cookie.
    if cookie
        write(io, LPROC.cookie)
    end
    write(io, rpad(VERSION_STRING, HDR_VERSION_LEN)[1:HDR_VERSION_LEN])
end
send_connection_hdr(w::Worker, cookie=true) = send_connection_hdr(w.w_stream, cookie)
