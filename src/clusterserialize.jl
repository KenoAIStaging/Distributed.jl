# This file is a part of Julia. License is MIT: https://julialang.org/license

using Serialization: deserialize_cycle, writetag,
                     serialize_typename, deserialize_typename, should_send_whole_type,
                     TYPENAME_TAG, TASK_TAG, serialize_type
using Serialization.__deserialized_types__

import Serialization: object_number, lookup_object_number, remember_object, reset_state,
                      serialize_cycle, serialize_array_data

# A part of what is sent to a worker: the code of an anonymous function, the value of a global, or
# the rest of a message. It records which globals have to be checked for changes.
struct SentPart
    isfunction::Bool
    glbs::Vector{Symbol}     # Globals of Main that the function uses, defined or not.
    parts::Vector{SentPart}  # Anonymous functions in this part, and other parts that it refers back to.
end
SentPart(isfunction::Bool) = SentPart(isfunction, Symbol[], SentPart[])

const SentGlobal = Tuple{UInt64, Any, SentPart, Bool, Int}

mutable struct ClusterSerializer{I<:IO} <: AbstractSerializer
    io::I
    counter::Int
    table::IdDict{Any,Any}
    pending_refs::Vector{Int}

    pid::Int                                     # Worker we are connected to.
    # What has been sent, with the number of the last message that brought it, see `forget_unread`.
    tn_obj_sent::Dict{UInt64, Int}               # TypeName objects
    cached_sent::WeakKeyDict{Any, Int}           # `CachedFunction`s
    # symbol -> (hash, weak reference, value, false if the worker may have kept its own value, message)
    # For bits types: (0, the value itself, value, ...)
    glbs_sent::Dict{Symbol, SentGlobal}
    tnobj_parts::Dict{UInt64, SentPart}          # Track globals referenced in anonymous functions.

    # State of the current message
    msg_number::Int                              # The first one on a connection is 1, on both ends.
    in_result::Bool                              # Is it a ResultMsg?
    part::SentPart                               # What is being sent.
    part_starts::Vector{Tuple{Int, SentPart}}    # `counter` at each change of `part`
    glbs_checked::Set{Symbol}                    # Globals that have been checked for changes.

    # What the current message changes in the fields above, for `forget_msg`.
    msg_tnobjs::Vector{UInt64}                   # TypeName objects that it sends whole
    msg_glbs::Dict{Symbol, Union{Nothing, SentGlobal}}  # entries of glbs_sent before it

    msg_objects::Vector{UInt64}                  # What it has added to `known_object_data`.

    function ClusterSerializer{I}(io::I) where I<:IO
        s = new(io, 0, IdDict(), Int[], worker_id_from_socket(io),
            Dict{UInt64, Int}(), WeakKeyDict{Any, Int}(), Dict{Symbol, SentGlobal}(), Dict{UInt64, SentPart}(),
            1, false, SentPart(false), Tuple{Int, SentPart}[], Set{Symbol}(),
            UInt64[], Dict{Symbol, Union{Nothing, SentGlobal}}(), UInt64[])
        return reset_state(s)
    end
end
ClusterSerializer(io::IO) = ClusterSerializer{typeof(io)}(io)

function reset_state(s::ClusterSerializer)
    invoke(reset_state, Tuple{AbstractSerializer}, s)
    empty!(s.part_starts)
    empty!(s.glbs_checked)
    empty!(s.msg_objects)
    switch_part(s, SentPart(false))
    return s
end

const object_numbers = WeakKeyDict()
const obj_number_salt = Ref(0)
const known_object_data = Dict{UInt64,Any}()
# All connections share these tables, and several threads can serialize and deserialize messages at
# the same time.
const object_numbers_lock = ReentrantLock()

function object_number(s::ClusterSerializer, @nospecialize(l))
    global obj_number_salt, object_numbers
    @lock object_numbers_lock begin
        if haskey(object_numbers, l)
            return object_numbers[l]
        end
        # a hash function that always gives the same number to the same
        # object on the same machine, and is unique over all machines.
        ln = obj_number_salt[]+(UInt64(myid())<<44)
        obj_number_salt[] += 1
        object_numbers[l] = ln
        return ln::UInt64
    end
end

function lookup_object_number(s::ClusterSerializer, n::UInt64)
    return @lock object_numbers_lock get(known_object_data, n, nothing)
end

function remember_object(s::ClusterSerializer, @nospecialize(o), n::UInt64)
    @lock object_numbers_lock begin
        haskey(known_object_data, n) || push!(s.msg_objects, n)
        known_object_data[n] = o
        if isa(o, Core.TypeName) && !haskey(object_numbers, o)
            # set up reverse mapping for serialize
            object_numbers[o] = n
        end
    end
    return nothing
end

function deserialize(s::ClusterSerializer, ::Type{Core.TypeName})
    full_body_sent = deserialize(s)
    number = read(s.io, UInt64)
    if !full_body_sent
        tn = lookup_object_number(s, number)
        tn === nothing && error("the code of a function in this message was in an earlier one, " *
                                "which could not be read")
        tn = tn::Core.TypeName
        remember_object(s, tn, number)
        deserialize_cycle(s, tn)
    else
        nknown = length(s.msg_objects)
        tn = try
            deserialize_typename(s, number)
        catch
            # It is incomplete, so don't take it for the type when it is sent again.
            incomplete = splice!(s.msg_objects, nknown+1:length(s.msg_objects))
            @lock object_numbers_lock foreach(n->delete!(known_object_data, n), incomplete)
            rethrow()
        end
    end

    # retrieve arrays of global syms sent if any and deserialize them all.
    foreach(sym->deserialize_global_from_main(s, sym), deserialize(s))
    return tn
end

# Change the part that is being sent, and return the previous one.
function switch_part(s::ClusterSerializer, part::SentPart)
    prev = s.part
    s.part = part
    push!(s.part_starts, (s.counter, part))
    return prev
end

function note_part(s::ClusterSerializer, part::SentPart)
    parts = s.part.parts
    part in parts || push!(parts, part)
    return nothing
end

function note_functions_in_type(s::ClusterSerializer, @nospecialize(t))
    t isa DataType || return nothing
    should_send_whole_type(t) && note_part(s, function_part(s, object_number(s, t.name)))
    for p in t.parameters
        note_functions_in_type(s, p isa Type ? p : typeof(p))
    end
    return nothing
end

function_part(s::ClusterSerializer, identifier) = get!(() -> SentPart(true), s.tnobj_parts, identifier)

# If an object is in the message already, only a back-reference to it is sent. The anonymous functions
# in it were noted for the part that it was sent with, and have to be noted for the current one, too.
function serialize_cycle(s::ClusterSerializer, @nospecialize(x))
    invoke(serialize_cycle, Tuple{AbstractSerializer, Any}, s, x) || return false
    x isa Union{Symbol, String, Core.TypeName} && return true
    part = s.part_starts[searchsortedlast(s.part_starts, s.table[x]::Int; by=first)][2]
    if part !== s.part
        if x isa Type
            note_functions_in_type(s, x)
        elseif x isa Union{Array, Memory} && isbitstype(eltype(x))
            note_functions_in_type(s, eltype(x))
        else
            note_part(s, part)
        end
    end
    return true
end

function serialize(s::ClusterSerializer, t::Core.TypeName)
    identifier = object_number(s, t)
    part = function_part(s, identifier)
    note_part(s, part)
    serialize_cycle(s, t) && return
    writetag(s.io, TYPENAME_TAG)

    send_whole = !haskey(s.tn_obj_sent, identifier)
    serialize(s, send_whole)
    write(s.io, identifier)
    if send_whole
        push!(s.msg_tnobjs, identifier)
        # Track globals referenced in this anonymous function, and other anonymous functions
        # inside of it. This information is used to resend modified globals when we
        # only send the identifier.
        prev = switch_part(s, part)
        serialize_typename(s, t)
        switch_part(s, prev)
        s.tn_obj_sent[identifier] = s.msg_number
        finalizer(t) do x
            cleanup_tname_part(s, identifier)
        end
    end

    # Send global refs if required.
    syms = syms_2b_sent(s, part)
    serialize(s, syms)
    foreach(sym->serialize_global_from_main(s, sym), syms)
    nothing
end

function serialize(s::ClusterSerializer, g::GlobalRef)
    # Record if required and then invoke the default GlobalRef serializer.
    # The code is sent only once, so this includes globals that are not defined yet.
    sym = g.name
    if g.mod === Main && s.part.isfunction && !(sym in s.part.glbs) &&
        !startswith(string(sym), "#") # Anonymous functions are handled via FULL_GLOBALREF_TAG

        push!(s.part.glbs, sym)
    end

    invoke(serialize, Tuple{AbstractSerializer, GlobalRef}, s, g)
end

# Send/resend a global binding if
# a) has not been sent previously, i.e., we are seeing this binding for the first time, or,
# b) hash value has changed or
# c) it is bound to a different object, or
# d) is a bits type, unless `resend_bits` is false, or
# e) this is not a result, and the value was sent with a result, so that the receiver may have kept
#    its own (see `deserialize_global_from_main`)
# Non-isbits values are tracked by a weak reference, as a different value can have the same hash
# and objectid (e.g. a redefined type).
# This checks the globals of the function itself, of functions inside of it, and of functions in the
# values of globals that are not sent again, at any depth. Each global is checked once per message.
function syms_2b_sent(s::ClusterSerializer, part::SentPart; resend_bits::Bool=true)
    lst = Symbol[]
    parts = [part]
    for part in parts # grows in the loop
        for inner in part.parts
            inner in parts || push!(parts, inner)
        end
        for sym in part.glbs
            sym in s.glbs_checked && continue
            push!(s.glbs_checked, sym)
            # Skip what Main does not define itself. It may do so before a later message.
            isdefinedglobal(Main, sym, false) || continue
            v = getfield(Main, sym)

            if !(isbits(v) && resend_bits) && haskey(s.glbs_sent, sym)
                # We have sent this binding before, see if it has changed.
                hval, ref, value, taken, _ = s.glbs_sent[sym]
                unchanged = isbits(v) ? ref === v :
                    ref isa WeakRef && ref.value === v && hval == hash(sym, hash(v))
                if unchanged && (taken || s.in_result)
                    value in parts || push!(parts, value)
                    # Functions in the arguments of the call still send it.
                    isbits(v) && delete!(s.glbs_checked, sym)
                    continue
                end
            end
            push!(lst, sym)
        end
    end
    return lst
end

function serialize_global_from_main(s::ClusterSerializer, sym)
    v = getfield(Main, sym)

    value = SentPart(false)
    taken = !s.in_result || myid() == 1
    get!(s.msg_glbs, sym, get(s.glbs_sent, sym, nothing))
    s.glbs_sent[sym] = isbits(v) ? (UInt64(0), v, value, taken, s.msg_number) :
        (hash(sym, hash(v)), WeakRef(v), value, taken, s.msg_number)

    serialize(s, isconst(Main, sym))
    prev = switch_part(s, value)
    serialize(s, v)
    switch_part(s, prev)
    nothing
end

# Globals of `Main` that exist here because another process sent them, with the value that it sent.
const received_globals = Dict{Symbol, Any}()
const received_globals_lock = ReentrantLock()

function note_received_global(sym::Symbol, @nospecialize(v))
    @lock received_globals_lock received_globals[sym] = isbits(v) ? Some(v) : WeakRef(v)
    return nothing
end

# Has this process defined the global `sym` of `Main` itself, or assigned it after it was received?
function is_own_global(sym::Symbol)
    isdefined(Main, sym) || return false
    # `Main` only has the name through `using`, which does not stop it from defining the global.
    Base.is_some_implicit(Base.binding_kind(Main, sym)) && return false
    v = getglobal(Main, sym)
    received = @lock received_globals_lock get(received_globals, sym, nothing)
    return isbits(v) ? received !== Some(v) : !(received isa WeakRef && received.value === v)
end

function deserialize_global_from_main(s::ClusterSerializer, sym)
    sym_isconst = deserialize(s)
    v = deserialize(s)
    # A name that Main only has through `using`, such as an export of Base, can be redefined.
    if isdefined(Main, sym) && (sym_isconst || isconst(Main, sym)) &&
            !Base.is_some_implicit(Base.binding_kind(Main, sym))
        if isequal(getfield(Main, sym), v)
            # same value; ok
            return nothing
        else
            @warn "Cannot transfer global variable $sym; it already has a value."
            return nothing
        end
    end
    # invokelatest: the variable may have been defined after this message began to arrive.
    is_own = invokelatest(is_own_global, sym)
    # A function in a call runs here with the globals of the caller. But a function that comes back in
    # a result must not change the variables of the process that made the call. If a worker gets a
    # function from process 1, e.g. out of a channel, it does not come back: it goes to the worker.
    if is_own && s.in_result && worker_id_from_socket(s.io) != 1
        return nothing
    end
    if sym_isconst
        # Note that the post-lowering const form is not allowed in value
        # position, so there needs to be a dummy `nothing` argument to drop the
        # return value.
        Core.eval(Main, Expr(:block,
            Expr(:const, GlobalRef(Main, sym), v),
            nothing))
    else
        Core.eval(Main, Expr(:global, sym))
        invokelatest(setglobal!, Main, sym, v)
        is_own || note_received_global(sym, v)
    end
    return nothing
end

function cleanup_tname_part(s::ClusterSerializer, identifier)
    delete!(s.tnobj_parts, identifier)
end

# TODO: cleanup from s.tn_obj_sent

# If a message is not sent after all, what it was to bring must not count as sent.
function forget_msg(s::ClusterSerializer)
    for identifier in s.msg_tnobjs
        delete!(s.tn_obj_sent, identifier)
        cleanup_tname_part(s, identifier)
    end
    filter!(((_, number),)->number != s.msg_number, s.cached_sent)
    for (sym, sent_before) in s.msg_glbs
        if sent_before === nothing
            delete!(s.glbs_sent, sym)
        else
            s.glbs_sent[sym] = sent_before
        end
    end
    return nothing
end

# The same for messages that have been sent, but that the receiver could not read. It may have got a
# part of them, so the values that it had before are not on record any more.
function forget_unread(s::ClusterSerializer, numbers)
    isempty(numbers) && return nothing
    numbers = Set{Int}(numbers)
    filter!(((_, number),)->!(number in numbers), s.tn_obj_sent)
    filter!(((_, number),)->!(number in numbers), s.cached_sent)
    filter!(((_, sent),)->!(last(sent) in numbers), s.glbs_sent)
    return nothing
end

# Specialized serialize-deserialize implementations for CapturedException to partially
# recover from any deserialization errors in `CapturedException.ex`

function serialize(s::ClusterSerializer, ex::CapturedException)
    serialize_type(s, typeof(ex))
    serialize(s, string(typeof(ex.ex))) # String type should not result in a deser error
    serialize(s, ex.processed_bt)       # Currently should not result in a deser error
    serialize(s, ex.ex)                 # can result in a UndefVarError on the remote node
                                        # if a type used in ex.ex is undefined on the remote node.
end

function original_ex(s::ClusterSerializer, ex_str, remote_stktrace)
    local pid_str = ""
    try
        pid_str = string(" from worker ", worker_id_from_socket(s.io))
    catch
    end

    stk_str = remote_stktrace ? "Remote" : "Local"
    ErrorException(string("Error deserializing a remote exception", pid_str, "\n",
                          "Remote(original) exception of type ", ex_str, "\n",
                          stk_str,  " stacktrace : "))
end

function deserialize(s::ClusterSerializer, t::Type{<:CapturedException})
    ex_str = deserialize(s)
    local bt
    local capex
    try
        bt = deserialize(s)
    catch e
        throw(CompositeException([
            original_ex(s, ex_str, false),
            CapturedException(e, catch_backtrace())
        ]))
    end

    try
        capex = deserialize(s)
    catch e
        throw(CompositeException([
            CapturedException(original_ex(s, ex_str, true), bt),
            CapturedException(e, catch_backtrace())
        ]))
    end

    return CapturedException(capex, bt)
end

"""
    clear!(syms, pids=workers(); mod=Main)

Clears global bindings in modules by initializing them to `nothing`.
`syms` should be of type [`Symbol`](@ref) or a collection of `Symbol`s . `pids` and `mod`
identify the processes and the module in which global variables are to be
reinitialized. Only those names found to be defined under `mod` are cleared.

An exception is raised if a global constant is requested to be cleared.

If the process that called `clear!` later makes a remote call that uses a cleared global under
`Main`, it sends its own value again.
"""
function clear!(syms, pids=workers(); mod=Main)
    @sync for p in pids
        @async_unwrap try
            remotecall_wait(clear_impl!, p, syms, mod)
        finally # some are cleared even if one of them can't be
            mod === Main && forget_sent_globals(p, syms)
        end
    end
end
clear!(sym::Symbol, pid::Int; mod=Main) = clear!([sym], [pid]; mod=mod)
clear!(sym::Symbol, pids=workers(); mod=Main) = clear!([sym], pids; mod=mod)
clear!(syms, pid::Int; mod=Main) = clear!(syms, [pid]; mod=mod)

clear_impl!(syms, mod::Module) = foreach(x->clear_impl!(x,mod), syms)
function clear_impl!(sym::Symbol, mod::Module)
    if isdefined(mod, sym)
        @eval(mod, global $sym = nothing)
        # `nothing` is not a value to keep if a result brings this global again.
        mod === Main && note_received_global(sym, nothing)
    end
    return nothing
end

# Drop the record of what was sent to process `p` for the globals `syms` of `Main`, so that
# `syms_2b_sent` lists them again.
function forget_sent_globals(p, syms)
    w = get(map_pid_wrkr, p, nothing)
    if w isa Worker && isdefined(w, :w_serializer)
        @lock w.send_lock for sym in syms
            # `p` still has the constants, they can't be cleared
            sym isa Symbol && !isconst(Main, sym) && delete!(w.w_serializer.glbs_sent, sym)
        end
    end
    return nothing
end
