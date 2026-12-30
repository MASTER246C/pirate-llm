# Public release boundary and model provenance

The MIT license applies to this application's code and original SVG artwork.
No training dataset, tokenizer, model weights, private notebook or private
service integration is distributed by this repository.

An earlier private Pirate experiment used mixed source material and generated
FSM lore. That legacy checkpoint and tokenizer are held apart from the clean
training lineage. Removing text from later token files does not erase learning
from an existing checkpoint. Public source-code release is a separate decision
from licensing a model trained on outside material.

A replacement model must be built from a reviewed document allowlist, with
exact source identities, edition and rights evidence, content hashes, a new
tokenizer trained only on its clean training split, independent validation,
and no held binary replay or checkpoint initialization. Only after those
checks and model evaluations can any model distribution be considered.

Dependencies keep their own licenses. Cargo.lock and a resolved dependency
license inventory must be reviewed before the first public release.
