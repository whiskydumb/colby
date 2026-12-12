golden masters
==============

this directory holds frozen outputs produced by the Rust implementation before
the src -> rust rename. they are the safety net for the C++ port: each ported
subsystem is compared against these files as it starts producing the same kind
of output.

do not regenerate or edit these fixtures as part of the port. additions from
richer scenes may be frozen as new files, but the originals stay immutable.
read manifest.txt for the exact machine, commands, hashes, comparison rules,
and the pieces deliberately deferred.
