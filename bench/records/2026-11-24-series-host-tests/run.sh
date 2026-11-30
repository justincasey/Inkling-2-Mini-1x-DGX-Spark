#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Reproduces raw/ of this record: the test targets that the engine series adds, run on the host at the series head, and what they showed.
#   sh run.sh SERIES_WORKTREE DEV_HEAD [BINARY_RUNS] [CARGO_RUNS]
# SERIES_WORKTREE  a checkout of the series head: tracked tree clean, nothing untracked, Rust 1.89.0, dependencies fetched
# DEV_HEAD         the 40-hex id of the private dev head (the commit that holds the 25 withheld files); it must be in the object store of
#                  SERIES_WORKTREE. Only the four attention-oracle goldens are read from it (step 2), read only.
# Host only: REXL3_NO_CUDA=1, --locked; no GPU, no pack, no node. The script adds two things to the worktree for a while and always removes
# them: the four goldens (step 2) and an untracked probe test (steps 4 and 4b); steps 5 and 5b extract the base and the series head into scratch
# directories outside the worktree (each with its own target directory) and remove them. It stops if the worktree is not clean at the start and
# says so if it is not clean at the end. The absolute path of the worktree is replaced by <series-worktree> in every saved output.
set -u
[ $# -ge 2 ] || { echo "usage: sh run.sh SERIES_WORKTREE DEV_HEAD [BINARY_RUNS] [CARGO_RUNS]"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$1" && pwd) || exit 2
DEV_HEAD=$2
BIN_RUNS=${3:-1000}
CARGO_RUNS=${4:-200}
OUT=$HERE/raw
BASE=02ef8cba920e1a86b911c6e20c248c43724ddd66   # the series' base (REXL3_UPSTREAM_BASE)
GOLDENS="testdata/inkling2/attn_oracle_global.bin testdata/inkling2/attn_oracle_local.bin testdata/inkling2_loop/attn_oracle_global.bin testdata/inkling2_loop/attn_oracle_local.bin"
PROBE=crates/server/tests/zz_probe_backlog.rs
BASE_TMP=   # step 5's scratch extraction of the base; the cleanup removes it
STREAM=$(mktemp)   # the saved output of one `cargo test --nocapture` run, read by `announced` and `otherhits`; the cleanup removes it

mkdir -p "$OUT"
cd "$WT" || exit 2
export REXL3_NO_CUDA=1
norm() { sed "s|$WT|<series-worktree>|g"; }
cleanup() { cd "$WT" && rm -f $GOLDENS "$PROBE" "$STREAM"; [ -z "$BASE_TMP" ] || rm -rf "$BASE_TMP"; }
trap cleanup EXIT INT TERM

# `announced PREFIX` and `otherhits PREFIX` read the output of `cargo test ... -- --nocapture --test-threads=1` (libtest then prints `test NAME ... `
# and what the test printed, in order) and print PREFIX + `NAME ... line`. announced: for each test whose output has `not run`, `skipping`, or a line
# starting `skip: ` or `skipped: `: a test that returned without running its checks and said so. otherhits: for each test whose output has a broader
# skip-like word (case-insensitive: skip, not run, no cuda, no device, unavailable, not set, unset, cannot run, missing) and is NOT announced: lines to
# read, to see that the matcher missed no announcement. A test can also return early without a word.
scan() {
    awk -v mode="$1" -v prefix="$2" '
        function strict(s) { return index(s, "not run") > 0 || index(s, "skipping") > 0 || s ~ /^skip(ped)?: / }
        function broad(s) { s = tolower(s); return s ~ /skip|not run|no cuda|no device|unavailable|not set|unset|cannot run|missing/ }
        function chk(s) { if (a == "" && strict(s)) a = s; if (b == "" && broad(s)) b = s }
        function flush() {
            if (name == "") return
            if (mode == "announced" && a != "") print prefix name " ... " a
            if (mode == "other" && a == "" && b != "") print prefix name " ... " b
        }
        /^test [^ ]+ \.\.\. / { flush(); name = $2; a = ""; b = ""; rest = $0; sub(/^test [^ ]+ \.\.\. /, "", rest); chk(rest); next }
        { chk($0) }
        END { flush() }'
}
announced() { scan announced "$1"; }
otherhits() { scan other "$1"; }
# self-test on a fixed input in libtest's single-thread order: one test for each phrase `announced` must catch, tests it must not flag (a plain ok, a
# log line that only says `skipped`, which `otherhits` must list instead), an announcement on a later line of a test's output, and the closing result
# line. A dropped phrase stops the script, so a matcher that quietly loses a form (as an earlier version lost `skip: ` and `no draft pack: skipping`)
# cannot undercount again.
FIXED=$(printf '%s\n' \
    'test a ... not run: x' 'ok' \
    'test b ... no CUDA device: skipping' 'ok' \
    'test c ... skip: no CUDA device' 'ok' \
    'test d ... skipped: X is not set' 'ok' \
    'test e ... no draft pack: skipping' 'ok' \
    'test f ... LOOP_X=1 unset: not run' 'ok' \
    'test g ... ok' \
    'test h ... rexl3 level=warn event=snapshot_skipped reason=guard' 'ok' \
    'test i ... first line' 'not run: later line' 'ok' \
    'test j ... Snapshot Skipped by a guard' 'ok' \
    'test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out')
self=$(printf '%s\n' "$FIXED" | announced "" | cut -d' ' -f1 | tr '\n' ' ')
[ "$self" = "a b c d e f i " ] || { echo "the early-return matcher is broken: it flagged [$self], expected [a b c d e f i ]"; exit 2; }
self=$(printf '%s\n' "$FIXED" | otherhits "" | cut -d' ' -f1 | tr '\n' ' ')
[ "$self" = "h j " ] || { echo "the other-hits matcher is broken: it listed [$self], expected [h j ]"; exit 2; }

[ -z "$(git status --porcelain --untracked-files=all)" ] || { echo "the worktree is not clean"; exit 2; }
git cat-file -e "$DEV_HEAD^{commit}" || { echo "the dev head is not in the object store"; exit 2; }
git rev-parse HEAD > "$OUT/series-head.txt"
{ rustc --version; cargo --version; uname -sm; } > "$OUT/toolchain.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/started-utc.txt"

# 1. the lib tests of the two families, `cargo check`, and every added test target, one at a time
{
    for f in inkling2 'families::inkling2::' 'families::inkling2_loop::'; do
        printf 'gb-model --lib %s\t' "$f"
        cargo test -p gb-model --lib --locked "$f" 2>&1 | grep -m1 '^test result:' || echo "no test result line"
    done
    printf 'cargo check -p gb-model -p gb-cuda --lib\t'
    if cargo check -p gb-model -p gb-cuda --lib --locked >/dev/null 2>&1; then echo "exit 0"; else echo "FAILED"; fi
} > "$OUT/lib-and-check.txt"
: > "$OUT/targets.txt"
git diff --name-only --diff-filter=A "$BASE" HEAD -- 'crates/*/tests/*.rs' | grep -v '/mod\.rs$' | sort | while read -r p; do
    crate=$(echo "$p" | cut -d/ -f2)
    stem=$(basename "$p" .rs)
    out=$(cargo test -p "gb-$crate" --test "$stem" --locked 2>&1 | norm)
    line=$(printf '%s\n' "$out" | grep -m1 '^test result:')
    printf 'gb-%s\t%s\t%s\n' "$crate" "$stem" "${line:-no test result line}" >> "$OUT/targets.txt"
    printf '%s\n' "$out" | awk -v c="gb-$crate" -v s="$stem" -F' [.][.][.] ' '$2 == "FAILED" && $1 ~ /^test / { n = $1; sub(/^test /, "", n); printf "%s\t%s\tFAILED\t%s\n", c, s, n }' >> "$OUT/targets.txt"
done

# 1b. which passes of those targets did not run their checks: the same targets one test at a time with the tests' own output shown (see `announced`
# above and step 4c'): one `crate<TAB>target<TAB>test name ... line` for each test that said it did not run (targets-notrun.txt), and for each test
# whose output has a broader skip-like word without announcing an early return (targets-otherhits.txt, `otherhits`). The goldens are still absent here.
: > "$OUT/targets-notrun.txt"
: > "$OUT/targets-otherhits.txt"
git diff --name-only --diff-filter=A "$BASE" HEAD -- 'crates/*/tests/*.rs' | grep -v '/mod\.rs$' | sort | while read -r p; do
    crate=$(echo "$p" | cut -d/ -f2)
    stem=$(basename "$p" .rs)
    cargo test -p "gb-$crate" --test "$stem" --locked -- --nocapture --test-threads=1 2>&1 | norm > "$STREAM"
    announced "$(printf 'gb-%s\t%s\t' "$crate" "$stem")" < "$STREAM" >> "$OUT/targets-notrun.txt"
    otherhits "$(printf 'gb-%s\t%s\t' "$crate" "$stem")" < "$STREAM" >> "$OUT/targets-otherhits.txt"
done

# 2. the attention oracle without and with its four withheld goldens
cargo test -p gb-cuda --test inkling2_attn_oracle --locked 2>&1 | norm | grep -E '^test |^test result:|panicked at|No such file' > "$OUT/attn-oracle-without-goldens.txt"
git restore --source="$DEV_HEAD" --worktree -- $GOLDENS || { echo "cannot restore the goldens"; exit 2; }
wc -c $GOLDENS > "$OUT/attn-oracle-goldens-bytes.txt"
cargo test -p gb-cuda --test inkling2_attn_oracle --locked 2>&1 | norm | grep -E '^test |^test result:|panicked at|No such file' > "$OUT/attn-oracle-with-goldens.txt"
cargo test -p gb-cuda --test inkling2_attn_oracle --locked -- --nocapture --test-threads=1 2>&1 | norm | announced "" > "$OUT/attn-oracle-with-goldens-notrun.txt"
rm -f $GOLDENS

# 3. the intermittent failure of inkling2_format: the same test target run many times
BIN=$(cargo test -p gb-server --test inkling2_format --locked --no-run 2>&1 | grep -o 'target/debug/deps/inkling2_format-[0-9a-f]*' | head -1)
[ -x "$BIN" ] || { echo "no test binary"; exit 2; }
loop() {   # loop NAME RUNS COMMAND...: one line a run; a failing run also keeps its failing test names and panic lines
    name=$1; n=$2; shift 2
    f=0; i=1; : > "$OUT/$name.txt"
    while [ "$i" -le "$n" ]; do
        res=$("$@" 2>&1); rc=$?
        if [ $rc -eq 0 ]; then
            echo "run $i ok" >> "$OUT/$name.txt"
        else
            f=$((f + 1))
            echo "run $i FAILED $(printf '%s\n' "$res" | sed -n 's/^---- \(.*\) stdout ----$/\1/p' | paste -sd, -)" >> "$OUT/$name.txt"
            printf '%s\n' "$res" | norm | grep -E 'panicked at|left:|right:|^assertion' | head -4 | sed 's/^/    /' >> "$OUT/$name.txt"
        fi
        i=$((i + 1))
    done
    echo "summary: $f failures in $n runs" >> "$OUT/$name.txt"
}
loop flake-cargo-loop "$CARGO_RUNS" cargo test -p gb-server --test inkling2_format --locked
loop flake-binary-default "$BIN_RUNS" "$BIN"
loop flake-binary-single-thread "$BIN_RUNS" "$BIN" --test-threads=1

# 4. the probe: the test file without its inner doc lines, plus probe.patch (replies of chosen lengths, and an optional pause per token)
sed '/^\/\/!/d' crates/server/tests/inkling2_format.rs > "$PROBE"
patch -s "$PROBE" "$HERE/probe.patch" || { echo "the probe patch does not apply"; exit 2; }
PBIN=$(cargo test -p gb-server --test zz_probe_backlog --locked --no-run 2>&1 | grep -o 'target/debug/deps/zz_probe_backlog-[0-9a-f]*' | head -1)
[ -x "$PBIN" ] || { echo "no probe binary"; exit 2; }
"$PBIN" probe_backlog --nocapture 2>&1 | grep '^PROBE' > "$OUT/probe-lengths.txt"
: > "$OUT/probe-paced.txt"
for us in none 200 1000; do
    if [ "$us" = none ]; then env -u PROBE_SLEEP_US "$PBIN" probe_paced --nocapture 2>&1 | grep '^PROBE' >> "$OUT/probe-paced.txt"
    else PROBE_SLEEP_US=$us "$PBIN" probe_paced --nocapture 2>&1 | grep '^PROBE' >> "$OUT/probe-paced.txt"; fi
done
# 4b. what a long scripted reply really generates: the test helper's request carries max_tokens, which caps it; one paced request per length
# (no overflow), the server's own usage and finish_reason, and the max_tokens of the helper
patch -s "$PROBE" "$HERE/probe-usage.patch" || { echo "the usage patch does not apply"; exit 2; }
UBIN=$(cargo test -p gb-server --test zz_probe_backlog --locked --no-run 2>&1 | grep -o 'target/debug/deps/zz_probe_backlog-[0-9a-f]*' | head -1)
[ -x "$UBIN" ] || { echo "no usage probe binary"; exit 2; }
PROBE_SLEEP_US=1000 "$UBIN" probe_usage --nocapture 2>&1 | grep '^PROBE' > "$OUT/probe-usage.txt"
grep -o '"max_tokens": *[0-9]*' crates/server/tests/inkling2_format.rs | head -1 > "$OUT/probe-max-tokens.txt"
rm -f "$PROBE"

# 4c. the whole lib suites (no filter) of the shared crates the touch list of the document names, at the series head: a failure is the
# series' or the base's, and step 5 says which. A suite with failures keeps its failures section, one without keeps its result line.
for c in gb-sched gb-spec gb-vision gb-engine gb-server gb-cuda gb-model; do
    r=$(cargo test -p "$c" --lib --locked 2>&1 | norm)
    f=$(printf '%s\n' "$r" | sed -n '/^failures:/,$p')
    if [ -n "$f" ]; then printf '%s\n' "$f"; else printf '%s\n' "$r" | grep -m1 '^test result:' || echo "no test result line"; fi > "$OUT/lib-$c.txt"
done

# 4c'. which of those passes did not run their checks: the same suites one test at a time with the tests' own output shown (libtest then prints
# `test NAME ... ` followed by what the test printed, so a test that announces an early return is told from one that ran). A test can also return
# early without a word; `lib-<crate>-notrun.txt` lists the ones that say so (`announced`, above) and `lib-<crate>-otherhits.txt` the tests whose
# output has a broader skip-like word without announcing an early return (`otherhits`): lines to read.
for c in gb-sched gb-spec gb-vision gb-engine gb-server gb-cuda gb-model; do
    cargo test -p "$c" --lib --locked -- --nocapture --test-threads=1 2>&1 | norm > "$STREAM"
    announced "" < "$STREAM" > "$OUT/lib-$c-notrun.txt"
    otherhits "" < "$STREAM" > "$OUT/lib-$c-otherhits.txt"
done

# 4d. the CPU models of the MoE plan (pure integers, no device): the legacy plan against the parallel plan, a base test file that the series
# extends. The whole output is kept (one `test NAME ... ok` line each) so that the two legacy bit-identity tests can be named in the result.
cargo test -p gb-cuda --test moe_plan_parallel_cpu --locked 2>&1 | norm | grep -E '^test |^test result:' > "$OUT/test-moe_plan_parallel_cpu.txt"

# 4e. GLM's prefill-chunk bounds, in a scratch extraction (a function: it is used by steps 5 and 5b). The base's test
# `the_chunk_scratch_is_priced_by_name_and_a_window_sized_chunk_adds_nothing` returns before its first assertion on a build without kernels, so
# glm_chunk_probe.rs (public items only; added as families/glm/zz_probe.rs plus a `mod zz_probe;` line) prints what its refusals depend on.
probe() {   # probe EXTRACTION LABEL
    cp "$HERE/glm_chunk_probe.rs" "$1/crates/model/src/families/glm/zz_probe.rs"
    printf '\n#[cfg(test)]\nmod zz_probe;\n' >> "$1/crates/model/src/families/glm/mod.rs"
    (cd "$1" && CARGO_TARGET_DIR="$1/target" cargo test -p gb-model --lib --locked zz_probe_glm_chunk_bounds -- --nocapture 2>&1 | grep '^PROBE') > "$OUT/glm-chunk-probe-$2.txt"
}

# 5. the same gb-model lib run on the base: `git archive` (read only) into a scratch directory with its own target directory. Two empty files
# stand in for the two Nemotron fixtures that `include_bytes!` needs to compile (they are git-excluded in the series worktree too). The probe of
# step 4e then runs in the same extraction.
BASE_TMP=$(mktemp -d)
git archive "$BASE" | tar -x -C "$BASE_TMP"
mkdir -p "$BASE_TMP/testdata/nemotron_omni/moe"
: > "$BASE_TMP/testdata/nemotron_omni/moe/layer1_fixture.safetensors"
: > "$BASE_TMP/testdata/nemotron_omni/moe/layer1_fixture_repaired.safetensors"
r=$(cd "$BASE_TMP" && CARGO_TARGET_DIR="$BASE_TMP/target" cargo test -p gb-model --lib --locked 2>&1 | sed "s|$BASE_TMP|<base-extract>|g")
f=$(printf '%s\n' "$r" | sed -n '/^failures:/,$p')
if [ -n "$f" ]; then printf '%s\n' "$f"; else printf '%s\n' "$r" | grep -m1 '^test result:' || echo "no test result line"; fi > "$OUT/lib-gb-model-base.txt"
probe "$BASE_TMP" base
rm -rf "$BASE_TMP"; BASE_TMP=

# 5b. the probe on the series head, in the same way (`git archive HEAD` of the worktree).
BASE_TMP=$(mktemp -d)
git archive HEAD | tar -x -C "$BASE_TMP"
mkdir -p "$BASE_TMP/testdata/nemotron_omni/moe"
: > "$BASE_TMP/testdata/nemotron_omni/moe/layer1_fixture.safetensors"
: > "$BASE_TMP/testdata/nemotron_omni/moe/layer1_fixture_repaired.safetensors"
probe "$BASE_TMP" series
rm -rf "$BASE_TMP"; BASE_TMP=

date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/finished-utc.txt"
if [ -z "$(git status --porcelain --untracked-files=all)" ]; then echo "worktree clean at the end"; else echo "WARNING: the worktree is not clean at the end"; fi
echo "done: $OUT"
