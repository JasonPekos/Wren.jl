using Random: Random
using Logging: Logging
using LoggingExtras: LoggingExtras
using MCMCProgress:
    MCMCProgress, TermBackend, ProgressLoggingBackend, PlainTextBackend, AbstractBackend
using ProgressLogging: ProgressLogging
using Term: Term
using TerminalLoggers: TerminalLoggers

const ProgressSpec = Union{Bool,AbstractBackend,Tuple{Vararg{AbstractBackend}}}

progress_backends(show_progress::Bool) = show_progress ? (TermBackend(),) : ()
progress_backends(backend::AbstractBackend) = (backend,)
progress_backends(backends::Tuple{Vararg{AbstractBackend}}) = backends

function with_progress(f, backends::Tuple, label::AbstractString, nchains::Integer)
    isempty(backends) && return f(nothing)
    # The refresh task must not change the chains' random streams.
    caller_rng = copy(Random.TaskLocalRNG())
    return with_progress_logger(backends) do
        MCMCProgress.progress(; label, nchains, backend=backends) do run
            copy!(Random.TaskLocalRNG(), caller_rng)
            return f(run)
        end
    end
end

# ProgressLogging records are only displayed by a logger that handles them. If the current
# logger drops them (e.g. the default `ConsoleLogger` in a terminal), route them to a
# `TerminalLogger` and pass all other records to the current logger.
function with_progress_logger(f, backends::Tuple)
    any(backend -> backend isa ProgressLoggingBackend, backends) || return f()
    current_logger = Logging.current_logger()
    handles_progress(current_logger) && return f()
    progress_records = LoggingExtras.EarlyFilteredLogger(
        is_progress_record,
        TerminalLoggers.TerminalLogger(),
    )
    other_records = LoggingExtras.EarlyFilteredLogger(!is_progress_record, current_logger)
    return Logging.with_logger(f, LoggingExtras.TeeLogger(progress_records, other_records))
end

handles_progress(logger) = Logging.min_enabled_level(logger) ≤ ProgressLogging.ProgressLevel
is_progress_record(log) = log.level == ProgressLogging.ProgressLevel
