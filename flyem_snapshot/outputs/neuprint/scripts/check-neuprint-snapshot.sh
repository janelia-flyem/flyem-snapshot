#!/bin/bash
##
## check-neuprint-snapshot.sh <neo4j-export-dir>
##
## Launches a neuprint snapshot's neo4j database in a container and runs a
## series of validation checks against it, then shuts it down.
##
## Exits 0 if every check passed, 1 otherwise, so it is usable from CI or a
## post-ingestion hook.
##
## Usage:
##   pixi run bash check-neuprint-snapshot.sh 2026-05-12-32c9ac/neo4j
##
## The dataset name is read from the :Meta node, so this works on any dataset
## (wasp, hemibrain, fish2, ...) without configuration.
##
## Environment overrides, all optional:
##
##   NEO4J_DB     Database to check. Default 'data', which is what this
##                pipeline builds under neo4j 5.x / CalVer. Use 'neo4j' to
##                check a pre-upgrade 4.4-era database, e.g. to capture a
##                baseline before swapping in a new one:
##                  NEO4J_DB=neo4j NEO4J_IMAGE=docker://neo4j:4.4.16 \
##                      check-neuprint-snapshot.sh <dir>
##
##   NEO4J_IMAGE  Container image. Default docker://neo4j:2026.08.1. Must be
##                able to open the store you are pointing it at -- neo4j has
##                no downgrade path, so an older image cannot read a newer
##                store.
##
##   CHECK_CSV_COUNTS
##                Set to 0 to skip reconciling label counts against the
##                exported CSV row counts. On by default; it is the strongest
##                check here, but reads every CSV, which is slow on a large
##                dataset over network storage.
##
##                This setting also gates three further reconciliations, which
##                need pyarrow on the HOST (not in the container) to read the
##                snapshot's feather files:
##
##                  * Neuprint_Neurons.feather vs its CSVs
##                  * Neuprint_Neuron_Connections.feather vs its CSV
##                      Both tables are written twice from one DataFrame, so
##                      this checks the CSV batching rather than the data: an
##                      error upstream of that DataFrame lands in both.
##                  * every Neuron's type vs tables/body-annotations-*.feather
##                      This one does span a transformation -- the annotations
##                      are fetched from DVID and written out before being
##                      merged into the neuron table -- so a type lost or
##                      altered in that merge is caught here.
##
##                If pyarrow is not importable, the three are skipped with a
##                notice on stderr and the total drops by three. Run this via
##                'pixi run' so the environment's python is used; a bare
##                python3 on PATH generally will not have pyarrow.
##
##   MAX_QUERY_MS Turn the complex-query timing into an assertion instead of
##                an informational line. Milliseconds, because the whole
##                plausible range at snapshot scale sits under one second.
##                Unset by default: a threshold picked without baselines
##                fails for environmental reasons more often than for real
##                regressions.
##
##   QUERY_SEARCH_TERM
##                Search term for the complex query. This, not the bodyId,
##                determines how long that query takes. Defaults to the
##                commonest letter in the dataset's type names.
##
##   QUERY_SEARCH_TERMS
##                Comma-separated terms to time in one run ('a,in,LC'), for
##                finding a term heavy enough to assert on. neo4j is booted
##                once and each term timed in turn.
##
##   QUERY_BODY_ID
##                bodyId for the complex query. Defaults to the lowest one
##                carrying a type; has almost no effect on the timing.
##
##   SHOW_QUERY   Set to 1 to print the generated Cypher. Printed anyway
##                when the query errors or exceeds MAX_QUERY_MS.
##
##   HEAP_SIZE    Override the database's own neo4j.conf memory sizing, which
##   MAX_MEMORY   is otherwise respected as-is. Needed only when checking a
##                cluster-sized snapshot on a smaller machine:
##                  HEAP_SIZE=4G MAX_MEMORY=8G check-neuprint-snapshot.sh <dir>
##
## Version-dependent checks (Cypher default language, default database name)
## downgrade to informational when they do not apply, so the suite stays
## meaningful against an older database.
##

set -euo pipefail

# Print the header block above as help. Keeps one copy of the documentation
# rather than a second one that drifts from it.
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    awk 'NR==1 {next} /^##/ {sub(/^## ?/, ""); print; next} {exit}' "$0"
    exit 0
fi

if [[ $# -lt 1 ]]; then
    echo "Usage: check-neuprint-snapshot.sh <neo4j-export-dir>" 1>&2
    echo "  where <neo4j-export-dir> contains: conf data logs plugins" 1>&2
    exit 2
fi

if [[ ! -d "$1" ]]; then
    echo "Error: no such directory: $1" 1>&2
    exit 2
fi

NEO4J_DIR=$(cd -- "$1" && pwd)
NEO4J_IMAGE=${NEO4J_IMAGE:-docker://neo4j:2026.08.1}
NEO4J_DB=${NEO4J_DB:-data}

for d in conf data logs plugins; do
    if [[ ! -d "${NEO4J_DIR}/${d}" ]]; then
        echo "Error: ${NEO4J_DIR} does not contain a '${d}' subdirectory." 1>&2
        exit 2
    fi
done

# Every jar in plugins/ is copied onto the server's classpath before it starts,
# so a stale one breaks startup rather than degrading gracefully. Two apoc jars
# is never right: the shaded "-all" builds bundle their own dependencies --
# including ANTLR -- and an older one shadows the runtime neo4j's own Cypher
# lexer needs, so the server aborts while registering procedures with an
# InvalidClassException about ATN versions rather than anything mentioning
# plugins. Catch it here, where the fix is obvious.
APOC_JARS=$(find "${NEO4J_DIR}/plugins" -maxdepth 1 -name 'apoc-*.jar' | sort)
APOC_JAR_COUNT=$(grep -c . <<<"${APOC_JARS}"); [[ -z "${APOC_JARS}" ]] && APOC_JAR_COUNT=0
if [[ "${APOC_JAR_COUNT}" -gt 1 ]]; then
    echo "Error: ${APOC_JAR_COUNT} apoc jars in ${NEO4J_DIR}/plugins -- only one may be present:" 1>&2
    sed 's|^|  |' <<<"${APOC_JARS}" 1>&2
    echo "Remove the ones that do not match ${NEO4J_IMAGE}, then re-run." 1>&2
    exit 2
fi

WORK=$(mktemp -d)
trap 'rm -rf "${WORK}"' EXIT

##
## The in-container half. Quoted heredoc: nothing here is expanded by the host.
##
cat > "${WORK}/checks.sh" <<'CHECKS'
#!/bin/bash
set -uo pipefail

# Which database to open. The host always forwards this as APPTAINERENV_NEO4J_DB;
# defaulted here as well so this half is runnable standalone and so 'set -u'
# can never trip on it.
NEO4J_DB=${NEO4J_DB:-data}

cp /conf/neo4j.conf ${NEO4J_HOME}/conf/neo4j.conf
ls /plugins/* > /dev/null 2>&1 && cp /plugins/* ${NEO4J_HOME}/plugins/

# Respect the snapshot's own sizing unless explicitly overridden.
if [[ -n "${HEAP_SIZE:-}" ]]; then
    sed -i -e "s|^server\.memory\.heap\.initial_size=.*|server.memory.heap.initial_size=${HEAP_SIZE}|" \
           -e "s|^server\.memory\.heap\.max_size=.*|server.memory.heap.max_size=${HEAP_SIZE}|" \
           ${NEO4J_HOME}/conf/neo4j.conf
fi
if [[ -n "${MAX_MEMORY:-}" ]]; then
    sed -i -e "s|^server\.memory\.pagecache\.size=.*|server.memory.pagecache.size=${MAX_MEMORY}|" \
           ${NEO4J_HOME}/conf/neo4j.conf
fi

echo "Starting neo4j..."

# The log lives in the snapshot directory and PERSISTS between runs, so a
# stale 'Started.' from an earlier successful run would make the check below
# pass even when this start failed -- and then every query returns nothing,
# which looks like a corrupt database rather than a server that never came up.
# Truncate first so what we grep for can only have come from this run.
: > /logs/neo4j.log

START_OUT=$(neo4j start 2>&1)
for _ in $(seq 120); do
    grep -q 'Started\.' /logs/neo4j.log 2>/dev/null && break
    sleep 1
done
if ! grep -q 'Started\.' /logs/neo4j.log 2>/dev/null; then
    echo "ERROR: neo4j did not start." 1>&2
    # A jar in plugins/ shadowing one of neo4j's own dependencies produces a
    # classloading failure that never mentions plugins, so say so explicitly
    # rather than leaving a 30-line stack trace to be interpreted.
    if grep -qE 'InvalidClassException|Could not deserialize ATN|NoSuchMethodError|NoClassDefFoundError|ClassCastException' \
            /logs/neo4j.log 2>/dev/null; then
        echo "Likely cause: a jar in the snapshot's plugins/ dir is incompatible" 1>&2
        echo "with this server and is shadowing one of its own dependencies." 1>&2
        echo "Jars copied onto the classpath:" 1>&2
        ls -1 "${NEO4J_HOME}"/plugins/ 2>/dev/null | sed 's|^|  |' 1>&2
    fi
    echo "--- neo4j start output ---" 1>&2
    echo "${START_OUT}" | tail -30 1>&2
    echo "--- /logs/neo4j.log (tail) ---" 1>&2
    tail -30 /logs/neo4j.log 1>&2
    exit 1
fi
trap 'neo4j stop > /dev/null 2>&1' EXIT

# Constrain cypher-shell's thread pools.
#
# The JVM and Netty both size their pools from availableProcessors(), so on a
# many-core machine each cypher-shell invocation tries to spawn ~80 G1 GC
# threads plus a Netty event-loop group of 2x the core count. Observed on a
# 128-core node: every invocation died with
#
#   pthread_create failed (EAGAIN) ... epollEventLoopGroup-3-88
#   java.lang.OutOfMemoryError: unable to create native thread
#
# and this script makes dozens of invocations. ActiveProcessorCount is a single
# lever that shrinks everything derived from the CPU count at once. Nothing
# cypher-shell does here is CPU-bound -- it issues a query and prints a row.
#
# Set AFTER the server has started, so only the client is affected.
export JAVA_OPTS="${JAVA_OPTS:-} -XX:ActiveProcessorCount=4"

CS=/var/lib/neo4j/bin/cypher-shell

# Run a query, strip the header row and surrounding quotes.
#
# The grep is a safety net: if the JVM writes warnings or a stack trace to
# stdout, they would otherwise be treated as query results and embedded into
# the check messages, turning one failure into hundreds of lines of noise.
# Drop JVM unified-logging lines, stack-trace frames, and log4j errors.
q() {
    ${CS} -d "${NEO4J_DB}" --format plain "$1" 2>/dev/null \
        | grep -vE '^\[[0-9]+\.[0-9]+s\]\[|^[[:space:]]+at |^java\.lang\.|^[0-9]{4}-[0-9]{2}-[0-9]{2}T.*(ERROR|WARN)|Failed to (start|submit)' \
        | tail -n +2 | tr -d '"'
}

PASSES=0
FAILURES=0
WARNINGS=0
WARNING_LINES=""
ok()   { printf '  PASS  %s\n' "$1"; PASSES=$((PASSES+1)); }
bad()  { printf '  FAIL  %s\n' "$1"; FAILURES=$((FAILURES+1)); }
# A quality signal rather than a broken snapshot: something worth a human
# looking at, but not a reason to fail the ingest gate. Counted and repeated
# in the summary so it cannot be lost in the scroll.
warn() { printf '  WARN  %s\n' "$1"; WARNINGS=$((WARNINGS+1)); WARNING_LINES="${WARNING_LINES}${WARNING_LINES:+$'\n'}  ${1}"; }
skip() { printf '  SKIP  %s\n' "$1"; }
info() { printf '  ....  %s\n' "$1"; }

# expect_eq <description> <actual> <expected>
expect_eq() {
    if [[ "$2" == "$3" ]]; then ok "$1 (= $2)"; else bad "$1 -- expected '$3', got '$2'"; fi
}

# expect_gt <description> <actual> <minimum>
expect_gt() {
    if [[ -n "$2" && "$2" =~ ^[0-9]+$ && "$2" -gt "$3" ]]; then
        ok "$1 (= $2)"
    else
        bad "$1 -- expected > $3, got '$2'"
    fi
}

echo
echo "=============================================================="
echo " Dataset / topology"
echo "=============================================================="

DS=$(q "MATCH (m:Meta) RETURN m.dataset;" | head -1)
if [[ -z "${DS}" ]]; then
    # Distinguish "the database is empty/odd" from "the server or database is
    # not actually usable", which otherwise present identically.
    echo "ERROR: could not read the dataset name from the :Meta node." 1>&2
    echo "--- SHOW DATABASES ---" 1>&2
    ${CS} -d system "SHOW DATABASES;" 2>&1 | tail -20 1>&2
    echo "--- raw response to the :Meta query ---" 1>&2
    ${CS} -d "${NEO4J_DB}" "MATCH (m:Meta) RETURN m.dataset;" 2>&1 | tail -20 1>&2
    exit 1
fi
info "dataset: ${DS}"
expect_eq "exactly one :Meta node" "$(q "MATCH (m:Meta) RETURN count(m);")" "1"

SEG_COUNT=$(q "MATCH (n:\`${DS}_Segment\`) RETURN count(n);")
expect_gt ":${DS}_Segment nodes"    "${SEG_COUNT}" 0
expect_gt ":${DS}_Neuron nodes"     "$(q "MATCH (n:\`${DS}_Neuron\`)     RETURN count(n);")" 0
SYN_COUNT=$(q "MATCH (n:\`${DS}_Synapse\`)    RETURN count(n);")
SS_COUNT=$( q "MATCH (n:\`${DS}_SynapseSet\`) RETURN count(n);")
expect_gt ":${DS}_Synapse nodes"    "${SYN_COUNT}" 0
expect_gt ":${DS}_SynapseSet nodes" "${SS_COUNT}" 0

# :Synapse is a specialization of :Element, and :SynapseSet of :ElementSet --
# the same nesting as :Neuron within :Segment. Every dataset measured so far
# labels every synapse as an element whether or not the config declares element
# tables (wasp, yakuba and fish2 all do), so the raw Element count merely
# restates the Synapse count and asserting it is > 0 proves nothing.
#
# The informative number is the remainder: elements that are not synapses,
# such as somas. That is the population 'non-synaptic-bodies: element-presence'
# selects on in a report config -- fish2 uses it and has 190,774; wasp and
# yakuba have none. Were it to reach zero on a dataset that expects it,
# element-presence would degrade to 'none' and every report's body ranking
# would change with nothing failing here.
#
# Reported rather than asserted, since zero is correct for most datasets.
# Note these two are label scans, not count-store lookups, so they cost more
# than the counts beside them.
ELM_COUNT=$(q "MATCH (n:\`${DS}_Element\`)    RETURN count(n);")
ELMSET_COUNT=$(q "MATCH (n:\`${DS}_ElementSet\`) RETURN count(n);")
NONSYN_ELM=$(q "MATCH (n:\`${DS}_Element\`)    WHERE NOT n:\`${DS}_Synapse\`    RETURN count(n);")
NONSYN_ELMSET=$(q "MATCH (n:\`${DS}_ElementSet\`) WHERE NOT n:\`${DS}_SynapseSet\` RETURN count(n);")

info ":${DS}_Element nodes: ${ELM_COUNT} (${NONSYN_ELM} non-synaptic)"
info ":${DS}_ElementSet nodes: ${ELMSET_COUNT} (${NONSYN_ELMSET} non-synaptic)"

# The nesting itself, asserted for free from the numbers already collected.
# |Element AND Synapse| = Element - non-synaptic. If every synapse carries
# :Element then that equals the Synapse count, i.e. Element - Synapse ==
# non-synaptic. A synapse missing its :Element label breaks the identity.
# Phrased as the identity being tested rather than "every X is also a Y",
# because expect_eq prints the value it compared -- the non-synaptic count, not
# a violation count. On a dataset with real elements the old wording rendered as
# "every :fish2_Synapse is also an :fish2_Element (= 190774)", which reads as
# 190,774 violations. It only surfaced on fish2; the other datasets print 0.
expect_eq ":${DS}_Element minus :${DS}_Synapse equals the non-synaptic count" \
    "$(( ELM_COUNT - SYN_COUNT ))" "${NONSYN_ELM}"
expect_eq ":${DS}_ElementSet minus :${DS}_SynapseSet equals the non-synaptic count" \
    "$(( ELMSET_COUNT - SS_COUNT ))" "${NONSYN_ELMSET}"

# Every node should carry one of the labels we know about. Nodes with several
# labels (a :Neuron is also a :Segment) are counted once by the single MATCH,
# so this catches stray or mislabeled nodes without double-counting.
TOTAL_NODES=$(q "MATCH (n) RETURN count(n);")
ACCOUNTED=$(q "MATCH (n)
               WHERE n:\`${DS}_Segment\` OR n:\`${DS}_Synapse\` OR n:\`${DS}_SynapseSet\`
                  OR n:Meta OR n:\`${DS}_Element\` OR n:\`${DS}_ElementSet\`
               RETURN count(n);")
info "total nodes: ${TOTAL_NODES}"
expect_eq "every node accounted for by a known label" "${ACCOUNTED}" "${TOTAL_NODES}"

REL_CONNECTSTO=$(q "MATCH ()-[r:ConnectsTo]->() RETURN count(r);")
REL_SYNAPSESTO=$(q "MATCH ()-[r:SynapsesTo]->() RETURN count(r);")
REL_CONTAINS=$(  q "MATCH ()-[r:Contains]->()   RETURN count(r);")
# CloseTo is produced from Neuprint_Elements_CloseTo_*.csv. No dataset measured
# so far has any, so this is reported rather than asserted to be non-zero.
REL_CLOSETO=$(   q "MATCH ()-[r:CloseTo]->()    RETURN count(r);")
expect_gt "ConnectsTo relationships" "${REL_CONNECTSTO}" 0
expect_gt "SynapsesTo relationships" "${REL_SYNAPSESTO}" 0
expect_gt "Contains relationships"   "${REL_CONTAINS}" 0
info "CloseTo relationships: ${REL_CLOSETO}"

expect_eq "every :Neuron is also a :Segment" \
    "$(q "MATCH (n:\`${DS}_Neuron\`) WHERE NOT n:\`${DS}_Segment\` RETURN count(n);")" "0"

echo
echo "=============================================================="
echo " Reconciliation against the import"
echo "=============================================================="

# The count checks above only assert "> 0", which would pass a truncated
# import as long as it was internally consistent. Reconcile against what the
# importer itself reported instead. import.out.log is persisted next to the
# database, so this costs nothing.
#
#   Imported:
#     5278783 nodes
#     10702773 relationships
#     26561538 properties
IMPORT_LOG=/logs/import.out.log
if [[ ! -r "${IMPORT_LOG}" ]]; then
    skip "no import.out.log next to the database -- cannot reconcile against the import"
else
    IMP_NODES=$(grep -A3 '^Imported:' "${IMPORT_LOG}" | grep -oE '[0-9]+ nodes'         | tail -1 | grep -oE '[0-9]+')
    IMP_RELS=$( grep -A3 '^Imported:' "${IMPORT_LOG}" | grep -oE '[0-9]+ relationships' | tail -1 | grep -oE '[0-9]+')

    if [[ -z "${IMP_NODES}" || -z "${IMP_RELS}" ]]; then
        skip "could not parse counts out of ${IMPORT_LOG}"
    else
        expect_eq "node count matches the import report" "${TOTAL_NODES}" "${IMP_NODES}"
        TOTAL_RELS=$(q "MATCH ()-[r]->() RETURN count(r);")
        info "total relationships: ${TOTAL_RELS}"
        expect_eq "relationship count matches the import report" "${TOTAL_RELS}" "${IMP_RELS}"

        # Mirror of the node-label accounting above. Without this a
        # relationship type nobody thought to count would inflate the total
        # silently -- which is the position CloseTo was in until now.
        expect_eq "every relationship accounted for by a known type" \
            "$(( REL_CONNECTSTO + REL_SYNAPSESTO + REL_CONTAINS + REL_CLOSETO ))" \
            "${TOTAL_RELS}"
    fi

    # A tolerated bad record is silent data loss: --bad-tolerance permits some
    # number of malformed rows to be skipped and merely logged. Match on the
    # phrase rather than trying to parse a count out of it -- neo4j writes
    # "There were bad entries which were skipped and logged into <file>",
    # so a pattern expecting a leading number silently reports success.
    if grep -qi 'bad entries' "${IMPORT_LOG}"; then
        bad "the import skipped bad entries -- rows were silently dropped"
        grep -i 'bad entries' "${IMPORT_LOG}" | head -3 | sed 's/^/          /'
    else
        ok "the import reported no bad entries"
    fi
fi

# Opt-in: compare label counts against the exported CSV row counts, forwarded
# in by the host when CHECK_CSV_COUNTS is set. Stronger than the import log,
# because it notices rows the importer dropped as bad entries.
if [[ -n "${CSV_SEGMENTS:-}" ]]; then
    expect_eq "Segment count matches Neuprint_Neurons CSV rows" \
        "${SEG_COUNT}" "${CSV_SEGMENTS}"
    expect_eq "Synapse count matches Neuprint_Synapses CSV rows" \
        "${SYN_COUNT}" "${CSV_SYNAPSES}"
    expect_eq "SynapseSet count matches Neuprint_SynapseSet.csv rows" \
        "${SS_COUNT}" "${CSV_SYNAPSESETS}"

    # Relationships, which until now were only ever checked against the import
    # log -- the importer's own account of its own work. These come from the
    # exported CSVs instead, which is an independent source.
    expect_eq "ConnectsTo count matches CSV rows" "${REL_CONNECTSTO}" "${CSV_CONNECTSTO}"
    expect_eq "SynapsesTo count matches CSV rows" "${REL_SYNAPSESTO}" "${CSV_SYNAPSESTO}"
    expect_eq "Contains count matches CSV rows"   "${REL_CONTAINS}"   "${CSV_CONTAINS}"
    expect_eq "CloseTo count matches CSV rows"    "${REL_CLOSETO}"    "${CSV_CLOSETO}"
fi

# Two tables are exported twice over, as feather and as CSV, from one
# DataFrame. Comparing them checks the CSV batching in segment.py rather than
# the data: an error upstream of that DataFrame lands in both and passes here.
# Weaker than the CSV-vs-graph checks above, which span a different program.
if [[ -n "${FEATHER_NEURONS:-}" ]]; then
    expect_eq "Neuprint_Neurons.feather rows match its CSVs" \
        "${CSV_SEGMENTS}" "${FEATHER_NEURONS}"
fi
if [[ -n "${FEATHER_CONNECTIONS:-}" ]]; then
    expect_eq "Neuprint_Neuron_Connections.feather rows match its CSV" \
        "${CSV_NEURON_CONNECTIONS}" "${FEATHER_CONNECTIONS}"
fi

# Every type in the graph against the annotation table it came from. Unlike the
# feather/CSV comparison above, this spans a real transformation: the
# annotations are fetched from DVID and written to tables/ before being merged
# into neuron_df, so a type lost or altered in that merge shows up here.
#
# Row counts are NOT comparable -- the annotation table covers every annotated
# body, most of which are not exported as Neurons -- so this is a subset check
# over the bodies the graph actually carries a type for.
if [[ -n "${ANN_TYPES:-}" && -r "${ANN_TYPES}" ]]; then
    q "MATCH (n:\`${DS}_Neuron\`) WHERE n.type IS NOT NULL
       RETURN toString(n.bodyId) + '\t' + n.type;" \
        | sed '/^$/d' | sort -t"$(printf '\t')" -k1,1 > /checks/graph-types.tsv
    sort -t"$(printf '\t')" -k1,1 "${ANN_TYPES}" > /checks/ann-types.tsv

    GRAPH_TYPED=$(wc -l < /checks/graph-types.tsv | tr -d ' ')
    if [[ "${GRAPH_TYPED}" -eq 0 ]]; then
        skip "no Neuron carries a type, so there is nothing to reconcile"
    else
        join -t"$(printf '\t')" -j 1 -o 1.1,1.2,2.2 \
            /checks/graph-types.tsv /checks/ann-types.tsv > /checks/joined-types.tsv
        PAIRED=$(wc -l < /checks/joined-types.tsv | tr -d ' ')
        DISAGREE=$(awk -F"\t" '$2 != $3' /checks/joined-types.tsv | wc -l | tr -d ' ')
        # A type in the graph for a body the annotation fetch never returned.
        ABSENT=$(join -t"$(printf '\t')" -j 1 -v 1 \
            /checks/graph-types.tsv /checks/ann-types.tsv | wc -l | tr -d ' ')

        info "${GRAPH_TYPED} Neurons carry a type; ${PAIRED} found in the annotation table"
        if [[ "${DISAGREE}" -eq 0 ]]; then
            ok "every Neuron type agrees with the annotation table it came from"
        else
            bad "${DISAGREE} Neuron type(s) disagree with the annotation table"
            awk -F"\t" '$2 != $3 {printf "          body %s: graph %s, annotations %s\n", $1, $2, $3}' \
                /checks/joined-types.tsv | head -5
        fi
        # Not a failure: a dataset can take annotations from a config-supplied
        # table or from point annotations as well as from DVID, in which case a
        # type legitimately has no row here.
        if [[ "${ABSENT}" -gt 0 ]]; then
            warn "${ABSENT} Neuron type(s) have no row in the annotation table"
            info "  expected only if this dataset draws annotations from another"
            info "  source (body-annotations-table, or point-annotations)"
        fi
    fi
fi

# Meta.totalPreCount / totalPostCount are what neuPrintExplorer displays as the
# dataset's synapse totals. Nothing else here looks at them, so a snapshot can
# advertise wrong numbers in the UI and still pass every other check.
#
# They are NOT simply the synapse counts. meta.py sets them from
# dataset_totals, which segment.py restricts to in-bounds ROIs when the config
# declares any -- so they may legitimately be smaller than the number of
# :Synapse nodes. Asserting equality would fail such a dataset for being
# configured normally. What must always hold is that Meta cannot advertise more
# synapses than exist; the shortfall is reported so an unexpected one is
# visible.
#
# One scan of the :Synapse label with property access, so this is among the
# more expensive checks here. Both totals come from a single pass.
printf '  ....  scanning %s Synapses for pre/post totals...\n' "${SYN_COUNT}"
SYN_TYPES=$(q "MATCH (n:\`${DS}_Synapse\`)
               RETURN sum(CASE WHEN n.type = 'pre'  THEN 1 ELSE 0 END) AS pre,
                      sum(CASE WHEN n.type = 'post' THEN 1 ELSE 0 END) AS post;")
ACTUAL_PRE=$( awk -F, 'NR==1{gsub(/[^0-9]/,"",$1); print $1}' <<<"${SYN_TYPES}")
ACTUAL_POST=$(awk -F, 'NR==1{gsub(/[^0-9]/,"",$2); print $2}' <<<"${SYN_TYPES}")
META_PRE=$( q "MATCH (m:\`${DS}_Meta\`) RETURN m.totalPreCount;"  | head -1 | tr -cd '0-9')
META_POST=$(q "MATCH (m:\`${DS}_Meta\`) RETURN m.totalPostCount;" | head -1 | tr -cd '0-9')

info "synapses by type: ${ACTUAL_PRE:-?} pre, ${ACTUAL_POST:-?} post"
info "Meta advertises: ${META_PRE:-unset} pre, ${META_POST:-unset} post"

# The property name is carried explicitly rather than built with ${var^},
# which needs bash 4 and is absent on macOS's bash 3.2.
for _kind in pre post; do
    if [[ "${_kind}" == "pre" ]]; then
        _meta="${META_PRE}";  _actual="${ACTUAL_PRE}";  _prop="totalPreCount"
    else
        _meta="${META_POST}"; _actual="${ACTUAL_POST}"; _prop="totalPostCount"
    fi

    if [[ -z "${_meta}" ]]; then
        bad "Meta.${_prop} is missing -- the dataset page will show no total"
    elif [[ -z "${_actual}" ]]; then
        bad "could not count ${_kind} synapses"
    elif [[ "${_meta}" -gt "${_actual}" ]]; then
        bad "Meta.${_prop} (${_meta}) exceeds the ${_kind} synapses that exist (${_actual})"
    elif [[ "${_meta}" -eq "${_actual}" ]]; then
        ok "Meta.${_prop} matches the ${_kind} synapse count (= ${_meta})"
    else
        ok "Meta.${_prop} within the ${_kind} synapse count (${_meta} of ${_actual})"
        info "  shortfall of $(( _actual - _meta )) -- expected when the config restricts to in-bounds ROIs"
    fi
done

echo
echo "=============================================================="
echo " Integrity"
echo "=============================================================="

expect_eq "no duplicate Segment bodyIds" \
    "$(q "MATCH (n:\`${DS}_Segment\`) WITH n.bodyId AS b, count(*) AS c WHERE c > 1 RETURN count(b);")" "0"

expect_eq "no Segment with a null bodyId" \
    "$(q "MATCH (n:\`${DS}_Segment\`) WHERE n.bodyId IS NULL RETURN count(n);")" "0"

# Counting constraints would pass with two constraints on the wrong thing.
# This branch changed their syntax (ON ... ASSERT -> FOR ... REQUIRE) and named
# them, so check the result is what was intended: UNIQUENESS on bodyId for both
# the Segment and Neuron labels.
for _lbl in Segment Neuron; do
    expect_eq "UNIQUENESS constraint on :${DS}_${_lbl}(bodyId)" \
        "$(q "SHOW CONSTRAINTS YIELD type, labelsOrTypes, properties
              WHERE type = 'UNIQUENESS'
                AND '${DS}_${_lbl}' IN labelsOrTypes
                AND 'bodyId' IN properties
              RETURN count(*);")" "1"
done

echo
echo "=============================================================="
echo " Indexes"
echo "=============================================================="

expect_eq "no index in a non-ONLINE state" \
    "$(q "SHOW INDEXES YIELD state WHERE state <> 'ONLINE' RETURN count(state);")" "0"

expect_eq "no index below 100% populated" \
    "$(q "SHOW INDEXES YIELD populationPercent WHERE populationPercent < 100.0 RETURN count(populationPercent);")" "0"

info "total indexes: $(q "SHOW INDEXES YIELD name RETURN count(name);")"

# Which property names actually exist on Segment nodes?
# (ROI booleans are sparse, so this must span all Segments, not a sample.
# That means a full scan -- slow on a large dataset, hence the notice.)
printf '  ....  scanning property keys across all %s Segments...\n' "${SEG_COUNT}"
SEG_PROPS=$(q "MATCH (n:\`${DS}_Segment\`) UNWIND keys(n) AS k RETURN DISTINCT k;" | sort -u)

# Which property names do the Segment RANGE indexes claim to index?
IDX_PROPS=$(q "SHOW INDEXES YIELD labelsOrTypes, properties, entityType, type
               WHERE entityType = 'NODE' AND type = 'RANGE' AND '${DS}_Segment' IN labelsOrTypes
               RETURN properties[0];" | sort -u)

# Which Segment properties did the snapshot's own index script ask to have
# indexed? The host copies create-indexes.cypher in when it can find it. Not
# every ROI is in there: neuprint.indexes.exclude-roisets leaves whole
# roi-sets out, so this list -- not Meta.roiInfo -- says which ROIs were meant
# to get an index. Matched as a fixed string, since a dataset name is free to
# contain characters a regex would interpret.
SCRIPT_IDX_PROPS=""
if [[ -n "${INDEX_SCRIPT:-}" && -r "${INDEX_SCRIPT}" ]]; then
    SCRIPT_IDX_PROPS=$(awk -v pre="CREATE INDEX FOR (n:\`${DS}_Segment\`) ON (n.\`" '
        index($0, pre) == 1 {
            s = substr($0, length(pre) + 1)
            sub(/`\);[ \t\r]*$/, "", s)
            print s
        }' "${INDEX_SCRIPT}" | sort -u | sed '/^$/d')
    info "create-indexes.cypher asks for $(grep -c . <<<"${SCRIPT_IDX_PROPS}") Segment property indexes"
else
    info "no create-indexes.cypher found beside this database"
fi

# An index on a label no node carries is invisible by every other measure:
# state ONLINE, populationPercent 100.0, and zero nodes behind it -- the same
# shape as the ROI property-name mismatch this suite already guards against,
# but on the label axis. It matters here because create-indexes.cypher builds
# indexes on both dataset-prefixed labels (`${DS}_Segment`) and unprefixed ones
# (:Segment, :Neuron, :Synapse), and nodes are expected to carry both. A wrong
# prefix would produce a fully populated index over nothing.
#
# Few distinct labels are involved, so this is one cheap count-store lookup
# each rather than a scan.
IDX_LABELS=$(q "SHOW INDEXES YIELD labelsOrTypes, entityType
                WHERE entityType = 'NODE' AND labelsOrTypes IS NOT NULL
                RETURN labelsOrTypes[0];" | sort -u | sed '/^$/d')
EMPTY_LABELS=""
while IFS= read -r _lbl; do
    [[ -z "${_lbl}" ]] && continue
    _n=$(q "MATCH (n:\`${_lbl}\`) RETURN count(n);")
    [[ "${_n}" =~ ^[0-9]+$ ]] && [[ "${_n}" -gt 0 ]] \
        || EMPTY_LABELS="${EMPTY_LABELS}${EMPTY_LABELS:+, }${_lbl}"
done <<< "${IDX_LABELS}"

if [[ -z "${EMPTY_LABELS}" ]]; then
    ok "every indexed label is carried by at least one node ($(grep -c . <<<"${IDX_LABELS}") labels)"
else
    bad "indexes on labels no node carries: ${EMPTY_LABELS}"
    info "  such an index reports ONLINE at 100% while covering nothing"
fi

INERT=$(comm -23 <(echo "${IDX_PROPS}") <(echo "${SEG_PROPS}") | sed '/^$/d')
if [[ -z "${INERT}" ]]; then
    ok "every Segment index refers to a property that exists"
else
    bad "indexes referring to non-existent properties: $(echo "${INERT}" | wc -l | tr -d ' ')"
    echo "${INERT}" | head -10 | sed 's/^/          /'
fi

echo
echo "=============================================================="
echo " ROI naming consistency"
echo "=============================================================="

# The Meta node's roiInfo is the contract clients rely on. Every ROI it
# advertises should exist as a property on at least one Segment. This is the
# regression test for the sanitize_roi_name mismatch.
#
# Reading it requires apoc.convert.fromJsonMap to execute, which makes this
# read its own APOC check: a non-empty result is proof the plugin loaded. That
# matters because the plugin comes from the snapshot's own plugins/ dir and its
# jar is version-coupled to the server, so a snapshot built for one neo4j
# release can silently fail to load it under another.
#
# The failure used to be invisible. q() sends stderr to /dev/null, so an APOC
# error looked identical to an empty result, this took a skip, and skip does
# not count as a failure -- losing every ROI assertion and the whole
# index-usability section while the run still printed RESULT: OK.
META_ROIS=$(q "MATCH (m:\`${DS}_Meta\`)
               UNWIND keys(apoc.convert.fromJsonMap(m.roiInfo)) AS r
               RETURN DISTINCT r;" | sort -u | sed '/^$/d')

# The ROIs with a Segment index behind them, and the ones without. Set below;
# the index-usability section reads both.
INDEXED_ROIS=""
UNINDEXED_ROIS=""

if [[ -z "${META_ROIS}" ]]; then
    # Two different faults with two different fixes, so say which. This query
    # only asks whether the function is installed; it executes nothing.
    if [[ "$(q "SHOW FUNCTIONS YIELD name WHERE name = 'apoc.convert.fromJsonMap' RETURN count(*);")" == "1" ]]; then
        bad "Meta.roiInfo is empty or unreadable, though APOC provides fromJsonMap"
    else
        bad "APOC is not loaded -- apoc.convert.fromJsonMap is unavailable"
        info "the apoc jar in the snapshot's plugins/ dir must match the server version"
    fi
else
    ok "APOC loaded (Meta.roiInfo parsed by apoc.convert.fromJsonMap)"
    info "ROIs advertised by Meta.roiInfo: $(echo "${META_ROIS}" | wc -l | tr -d ' ')"
    MISSING=$(comm -23 <(echo "${META_ROIS}") <(echo "${SEG_PROPS}") | sed '/^$/d')
    if [[ -z "${MISSING}" ]]; then
        ok "every ROI in Meta.roiInfo exists as a Segment property"
    else
        bad "ROIs in Meta.roiInfo with no matching Segment property: $(echo "${MISSING}" | wc -l | tr -d ' ')"
        echo "${MISSING}" | head -10 | sed 's/^/          /'
    fi

    # Every ROI the index script covers should have a Segment index backing it.
    # This is deterministic, unlike asking whether the planner *chooses* that
    # index for a given query -- that is a cost decision based on selectivity,
    # and a label scan is legitimately cheaper for an ROI covering a large
    # fraction of Segments.
    #
    # An ROI the script leaves out is unindexed on purpose, not a fault. On
    # male-cns that is 5,212 of the 5,619 ROIs Meta advertises: the optic lobe
    # column roi-sets are listed under neuprint.indexes.exclude-roisets.
    # Asserting an index for every advertised ROI reported all of them as
    # missing.
    INDEXED_ROIS=$(comm -12 <(echo "${META_ROIS}") <(echo "${IDX_PROPS}") | sed '/^$/d')
    UNINDEXED_ROIS=$(comm -23 <(echo "${META_ROIS}") <(echo "${IDX_PROPS}") | sed '/^$/d')
    if [[ -z "${UNINDEXED_ROIS}" ]]; then
        ok "every ROI in Meta.roiInfo has a Segment index"
    elif [[ -n "${SCRIPT_IDX_PROPS}" ]]; then
        MISSING_IDX=$(comm -12 <(echo "${UNINDEXED_ROIS}") <(echo "${SCRIPT_IDX_PROPS}") | sed '/^$/d')
        if [[ -z "${MISSING_IDX}" ]]; then
            ok "every ROI that create-indexes.cypher indexes has a Segment index ($(grep -c . <<<"${INDEXED_ROIS}") ROIs)"
        else
            bad "ROIs that create-indexes.cypher indexes but the database does not: $(echo "${MISSING_IDX}" | wc -l | tr -d ' ')"
            echo "${MISSING_IDX}" | head -10 | sed 's/^/          /'
        fi
        BY_DESIGN=$(comm -23 <(echo "${UNINDEXED_ROIS}") <(echo "${SCRIPT_IDX_PROPS}") | sed '/^$/d')
        if [[ -n "${BY_DESIGN}" ]]; then
            info "ROIs left unindexed by configuration: $(echo "${BY_DESIGN}" | wc -l | tr -d ' ') (not in create-indexes.cypher)"
        fi
    else
        # No index script to consult, so there is no telling a deliberate
        # exclusion from an index that failed to build. Worth a look, but not
        # grounds to fail a database on.
        warn "$(echo "${UNINDEXED_ROIS}" | wc -l | tr -d ' ') ROIs in Meta.roiInfo have no Segment index, and no create-indexes.cypher was found to say whether that is intended"
        echo "${UNINDEXED_ROIS}" | head -10 | sed 's/^/          /'
    fi

    # Informational only: report whether the planner picks an index seek for a
    # ROI whose name contains characters that naive sanitizing would rewrite.
    # A scan here is not a failure -- see above.
    #
    # Taken from the indexed ROIs: for one with no index the answer is a scan
    # by construction, and counting it costs a pass over every Segment.
    TRICKY=$(echo "${INDEXED_ROIS}" | grep -F '(' | head -1 || true)
    if [[ -n "${TRICKY}" ]]; then
        TRICKY_N=$(q "MATCH (n:\`${DS}_Segment\`) WHERE n.\`${TRICKY}\` = true RETURN count(n);")
        # --format verbose, because the plan's operators are what is read
        # here. With its output piped, cypher-shell defaults to the plain
        # format, which prints an EXPLAIN's summary and no operators -- so
        # this line reported a scan whatever the plan was.
        PLAN=$(${CS} -d "${NEO4J_DB}" --format verbose "EXPLAIN MATCH (n:\`${DS}_Segment\`) WHERE n.\`${TRICKY}\` = true RETURN count(n);" 2>&1)
        if grep -q 'NodeIndexSeek' <<<"${PLAN}"; then
            info "planner uses NodeIndexSeek for ROI '${TRICKY}' (${TRICKY_N} segments)"
        else
            info "planner uses a scan for ROI '${TRICKY}' (${TRICKY_N} of ${SEG_COUNT} segments)"
        fi
    fi
fi

echo
echo "=============================================================="
echo " Index usability"
echo "=============================================================="

# Whether the planner *chooses* an index is a cost decision we must not assert
# on -- a scan is legitimately cheaper for an ROI covering many Segments.
# Whether an index *can* be used is a different question, and it is testable:
# force every ROI index with a hint, so each query has to read through its
# index, and a broken or inapplicable one fails.
#
# Only ROIs that have an index are hinted. A hint naming an index that does
# not exist is not an error while dbms.cypher.hints_error is at its default of
# false: the server drops the hint and scans every Segment instead. Hinting
# every ROI in Meta.roiInfo therefore turned this step, on male-cns, into
# 5,212 scans of 88 million Segments, and the run hit its 8-hour limit inside
# it. A missing index is reported by the ROI section above, from the schema
# alone.
#
# Total index reads are snapshotted around that workload as direct evidence the
# indexes served real reads rather than merely existing.

READS_BEFORE=$(q "SHOW INDEXES YIELD readCount WHERE readCount IS NOT NULL RETURN sum(readCount);")

HINT_TESTED=0
HINT_FAILED=0
HINT_FAILED_NAMES=""

if [[ -n "${INDEXED_ROIS}" ]]; then
    HINT_FILE=$(mktemp)
    while IFS= read -r roi; do
        [[ -z "${roi}" ]] && continue
        printf 'MATCH (n:`%s_Segment`) USING INDEX n:`%s_Segment`(`%s`) WHERE n.`%s` = true RETURN count(n);\n' \
            "${DS}" "${DS}" "${roi}" "${roi}" >> "${HINT_FILE}"
        HINT_TESTED=$((HINT_TESTED+1))
    done <<< "${INDEXED_ROIS}"

    # Fast path: run all of them through a single cypher-shell. Starting a JVM
    # per query would cost a couple of seconds each, which is minutes over ~100
    # ROIs. --fail-at-end runs every statement rather than stopping at the first
    # error, so a clean exit means all hints resolved.
    printf '  ....  exercising %s ROI indexes via index hints...\n' "${HINT_TESTED}"
    if ${CS} -d "${NEO4J_DB}" --fail-at-end -f "${HINT_FILE}" > /dev/null 2>&1; then
        HINT_FAILED=0
    else
        # Something failed (or --fail-at-end is unsupported on this server).
        # Fall back to per-ROI probing to name the offenders. Slow, but only
        # ever runs when there is something to report.
        printf '  ....  a hint failed; probing individually to identify which...\n'
        n=0
        while IFS= read -r roi; do
            [[ -z "${roi}" ]] && continue
            n=$((n+1))
            printf '\r  ....  probing %s/%s' "${n}" "${HINT_TESTED}"
            if ! ${CS} -d "${NEO4J_DB}" \
                    "MATCH (n:\`${DS}_Segment\`)
                     USING INDEX n:\`${DS}_Segment\`(\`${roi}\`)
                     WHERE n.\`${roi}\` = true
                     RETURN count(n);" > /dev/null 2>&1; then
                HINT_FAILED=$((HINT_FAILED+1))
                HINT_FAILED_NAMES="${HINT_FAILED_NAMES}${roi}"$'\n'
            fi
        done <<< "${INDEXED_ROIS}"
        printf '\r                                        \r'
    fi
    rm -f "${HINT_FILE}"
fi

if [[ -n "${UNINDEXED_ROIS}" ]]; then
    info "not exercised: $(echo "${UNINDEXED_ROIS}" | wc -l | tr -d ' ') ROIs with no index to hint"
fi

if [[ "${HINT_TESTED}" -eq 0 ]]; then
    skip "no ROI indexes to exercise"
elif [[ "${HINT_FAILED}" -eq 0 ]]; then
    ok "all ${HINT_TESTED} ROI indexes usable when forced via index hint"
else
    bad "${HINT_FAILED} of ${HINT_TESTED} ROI indexes could not be used"
    echo "${HINT_FAILED_NAMES}" | sed '/^$/d' | head -10 | sed 's/^/          /'
fi

# readCount is sampled telemetry, not a synchronous counter: neo4j flushes
# index usage statistics periodically, so a fast workload can finish before the
# numbers move. Poll briefly to give them a chance to catch up.
READS_AFTER="${READS_BEFORE}"
for _ in $(seq 12); do
    READS_AFTER=$(q "SHOW INDEXES YIELD readCount WHERE readCount IS NOT NULL RETURN sum(readCount);")
    [[ -n "${READS_AFTER}" && "${READS_AFTER}" =~ ^[0-9]+$ && "${READS_AFTER}" -gt "${READS_BEFORE}" ]] && break
    sleep 5
done

info "total index reads: ${READS_BEFORE} before workload, ${READS_AFTER} after"

if [[ "${HINT_TESTED}" -gt 0 ]]; then
    if [[ "${READS_AFTER}" =~ ^[0-9]+$ && "${READS_AFTER}" -gt "${READS_BEFORE}" ]]; then
        ok "indexes served reads during the workload (= ${READS_AFTER})"
    else
        # Not a failure. The index-hint check above already proved every index
        # is usable, and those queries necessarily read them. An unmoved
        # counter here means the statistics had not been flushed yet, which we
        # cannot distinguish from genuine non-use -- so report, don't fail.
        info "readCount did not move within the polling window (statistics flush lag)"
    fi
fi

echo
echo "=============================================================="
echo " Complex query"
echo "=============================================================="

# neuPrintExplorer's search query: a full :Neuron scan with eleven
# toLower(...) CONTAINS predicates, so no index can serve it, followed by an
# unbounded ORDER BY over everything matched. It is the worst case a user can
# trigger from the search box, which makes it the right thing to time.
#
# Two purposes:
#  1. Smoke test -- it exercises the annotation properties the frontend expects
#     (type, instance, hemibrainType, class, entryNerve, ...). Properties a
#     given dataset lacks come back null, and 'null CONTAINS q' is null rather
#     than an error, so this degrades to fewer matches instead of failing. An
#     actual error means a real schema problem.
#  2. Timing -- reported by default. Set MAX_QUERY_MS to turn it into an
#     assertion once you have baselines; a threshold picked without them fails
#     for environmental reasons more often than for real regressions.
#
# Be clear about what the timing measures. On wasp (50,564 neurons) the range
# across search terms was 251 ms for a term matching 702 rows to 635 ms for
# one matching 44,933 -- only 2.5x for 64x the rows. The floor is the label
# scan itself, and the term adds comparatively little. So this tracks scan and
# sort throughput far more than it tracks search selectivity, and no term will
# make it slow on a dataset this size.
#
# Note this deliberately uses the unprefixed :Neuron label, exactly as the
# frontend does, rather than ${DS}_Neuron. Each snapshot database holds a
# single dataset, so the two are equivalent here.

# Timing is measured as wall clock, minus the cost of a trivial query.
#
# cypher-shell prints its own figures ("ready to start consuming query after
# 548 ms, ...") but ONLY when stdout is a terminal; captured through $(...)
# those lines are absent, so they cannot be parsed from a script. And a raw
# wall-clock measurement is dominated by ~1-2s of JVM startup per invocation.
#
# So: time a trivial query to establish the per-invocation overhead, and
# subtract it. What remains is attributable to the query itself.
now_ms() {
    local t
    t=$(date +%s%3N 2>/dev/null)
    if [[ "${t}" =~ ^[0-9]+$ ]]; then
        echo "${t}"
    else
        # date without %N support (not expected on the debian-based image)
        echo $(( $(date +%s) * 1000 ))
    fi
}

# Both inputs can be pinned from the environment for a reproducible
# measurement. Otherwise they are derived deterministically from the data --
# no rand() -- so two runs against the same snapshot are comparable.
#
# The bodyId is nearly free: it contributes one equality test on an indexed
# property plus a branch in the priority CASE. The SEARCH TERM is what costs.
# Every neuron is scanned and tested against eleven toLower(...) CONTAINS
# predicates, and every row that matched is then sorted, so the runtime
# tracks how large a fraction of the label the term matches.
#
# The default is therefore the most expensive realistic term available: the
# two-character type prefix shared by the largest number of neurons. Set
# QUERY_SEARCH_TERM shorter or more common to make it heavier, longer to make
# it lighter. Anything outside [A-Za-z0-9] is stripped, since the term is
# interpolated into the query text rather than passed as a parameter.
# QUERY_SEARCH_TERMS (plural, comma-separated) times several terms in one
# container start, which is the cheap way to hunt for a term heavy enough to
# be worth asserting on. Booting the container and neo4j per term instead
# costs minutes each and swamps what you are trying to measure.
if [[ -n "${QUERY_SEARCH_TERMS:-}" ]]; then
    IFS=',' read -ra RAW_TERMS <<< "${QUERY_SEARCH_TERMS}"
    TERM_SRC="from QUERY_SEARCH_TERMS"
elif [[ -n "${QUERY_SEARCH_TERM:-}" ]]; then
    RAW_TERMS=("${QUERY_SEARCH_TERM}")
    TERM_SRC="from QUERY_SEARCH_TERM"
else
    # The single letter appearing in the most type names. Measured on wasp, a
    # two-character prefix matched ~1% of the label while the commonest single
    # letter matched 89%, so this is materially closer to the worst case a
    # user can trigger -- and typing one letter in the search box is exactly
    # what a user does.
    RAW_TERMS=("$(q "MATCH (n:\`${DS}_Neuron\`) WHERE n.type IS NOT NULL
                     UNWIND range(0, size(n.type) - 1) AS i
                     WITH n, toLower(substring(n.type, i, 1)) AS ch
                     WHERE ch >= 'a' AND ch <= 'z'
                     WITH ch, count(DISTINCT n) AS c
                     RETURN ch ORDER BY c DESC, ch LIMIT 1;" | head -1)")
    TERM_SRC="commonest letter in type names"
fi

# Anything outside [A-Za-z0-9] is dropped, since terms are interpolated into
# the query text rather than passed as parameters.
TERMS=()
for _t in "${RAW_TERMS[@]}"; do
    _t=$(printf '%s' "${_t}" | tr -cd 'A-Za-z0-9')
    [[ -n "${_t}" ]] && TERMS+=("${_t}")
done

if [[ -n "${QUERY_BODY_ID:-}" ]]; then
    SAMPLE_BODY=$(printf '%s' "${QUERY_BODY_ID}" | tr -cd '0-9')
    BODY_SRC="from QUERY_BODY_ID"
    if [[ "${SAMPLE_BODY}" != "${QUERY_BODY_ID}" ]]; then
        bad "QUERY_BODY_ID='${QUERY_BODY_ID}' is not a plain integer"
        SAMPLE_BODY=""
    fi
else
    SAMPLE_BODY=$(q "MATCH (n:\`${DS}_Neuron\`) WHERE n.type IS NOT NULL
                     RETURN min(n.bodyId);" | head -1 | tr -cd '0-9')
    BODY_SRC="lowest bodyId carrying a type"
fi

# Label count store lookup, so this is cheap. Reported alongside the row
# count to show what fraction of the label the term actually matched -- the
# number to look at when a timing comes back suspiciously fast.
NEURON_TOTAL=$(q "MATCH (n:\`${DS}_Neuron\`) RETURN count(n);" | head -1)

if [[ -z "${SAMPLE_BODY}" || "${#TERMS[@]}" -eq 0 ]]; then
    skip "no usable bodyId/search term -- cannot build the query"
else
    info "bodyId ${SAMPLE_BODY} (${BODY_SRC}), ${#TERMS[@]} search term(s) ${TERM_SRC}"

    # How much work the query actually does per neuron, which is what makes a
    # timing interpretable. It tests eleven properties, but toLower(null) is
    # null and 'null CONTAINS q' is null, so a property absent from a dataset
    # costs nothing. A dataset populating three of the eleven does roughly a
    # quarter of the string work of one populating all eleven -- which is the
    # first thing to check before comparing a timing here against a timing
    # from another deployment.
    #
    # count(expr) counts non-null values. One pass over :Neuron, which is tens
    # to hundreds of thousands of nodes, so this is cheap next to the label
    # scans elsewhere in this suite.
    SEARCH_PROPS="type instance hemibrainType flywireType systematicType itoleeHl trumanHl synonyms class entryNerve exitNerve"
    PROP_COUNTS=$(q "MATCH (n:\`${DS}_Neuron\`)
                     RETURN count(n.type), count(n.instance), count(n.hemibrainType),
                            count(n.flywireType), count(n.systematicType), count(n.itoleeHl),
                            count(n.trumanHl), count(n.synonyms), count(n.class),
                            count(n.entryNerve), count(n.exitNerve);" | head -1)

    PROP_POPULATED=0
    PROP_SUMMARY=""
    PROP_EMPTY=""
    PROP_POP_PAIRS=""   # "name=pct name=pct ...", for the fulltext coverage check
    _i=1
    for _p in ${SEARCH_PROPS}; do
        _c=$(awk -F, -v i="${_i}" '{gsub(/[^0-9]/,"",$i); print $i}' <<<"${PROP_COUNTS}")
        if [[ -n "${_c}" && "${_c}" -gt 0 ]]; then
            PROP_POPULATED=$((PROP_POPULATED+1))
            if [[ "${NEURON_TOTAL}" =~ ^[0-9]+$ ]] && [[ "${NEURON_TOTAL}" -gt 0 ]]; then
                # Integer division truncates, and reporting "0%" for a property
                # that is populated -- just thinly -- reads as a contradiction,
                # especially inside a failure message.
                _pct=$(( 100 * _c / NEURON_TOTAL ))
                [[ "${_pct}" -eq 0 ]] && _pct="<1"
                PROP_POP_PAIRS="${PROP_POP_PAIRS}${_p}=${_pct} "
                PROP_SUMMARY="${PROP_SUMMARY}${PROP_SUMMARY:+, }${_p} ${_pct}%"
            else
                PROP_POP_PAIRS="${PROP_POP_PAIRS}${_p}=? "
                PROP_SUMMARY="${PROP_SUMMARY}${PROP_SUMMARY:+, }${_p} ${_c}"
            fi
        else
            PROP_EMPTY="${PROP_EMPTY}${PROP_EMPTY:+, }${_p}"
        fi
        _i=$((_i+1))
    done

    info "annotation properties tested: ${PROP_POPULATED} of 11 populated"
    [[ -n "${PROP_SUMMARY}" ]] && info "  ${PROP_SUMMARY}"
    [[ -n "${PROP_EMPTY}" ]] && info "  null throughout, so no string work: ${PROP_EMPTY}"

    # The fulltext index behind neuPrintExplorer's "fast" search query. Its
    # property list comes from the 'find-neurons-fulltext-index-properties'
    # config setting, whose schema default is only type/instance/synonyms --
    # while the query computes its result ordering from all eleven properties.
    #
    # So the fast query is only equivalent to the slow one when every property
    # a dataset actually populates is in the index. Where it is not, the fast
    # query silently returns fewer rows: it can never see a neuron whose only
    # match is in an unindexed property. That is dataset-dependent, which is
    # the trap -- a dataset populating only indexed properties gives a false
    # all-clear for the ones that do not.
    FT_NAME=$(q "SHOW INDEXES YIELD name, type WHERE type = 'FULLTEXT' RETURN name;" | head -1)
    FT_STATE=$(q "SHOW INDEXES YIELD name, type, state WHERE type = 'FULLTEXT' RETURN state;" | head -1)
    # Return the list and split it here. UNWIND after SHOW INDEXES ... YIELD
    # is not accepted, and q() discards stderr, so that failure looked exactly
    # like an index with no properties -- which made every populated property
    # appear unindexed.
    FT_PROPS=$(q "SHOW INDEXES YIELD name, type, properties WHERE type = 'FULLTEXT' RETURN properties;" \
        | head -1 | tr -d '[]' | tr ',' '\n' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//' | sed '/^$/d' | sort -u)
    FT_PROP_COUNT=$(grep -c . <<<"${FT_PROPS}"); [[ -z "${FT_PROPS}" ]] && FT_PROP_COUNT=0

    FT_OK=0
    if [[ -z "${FT_NAME}" ]]; then
        bad "no FULLTEXT index -- neuPrintExplorer's fast search query cannot run"
        info "expected find_neurons_fulltext_properties_index, from create-indexes.cypher"
    elif [[ "${FT_STATE}" != "ONLINE" ]]; then
        bad "FULLTEXT index ${FT_NAME} is ${FT_STATE:-in an unknown state}, not ONLINE"
    else
        FT_OK=1
        ok "FULLTEXT index ${FT_NAME} is ONLINE (${FT_PROP_COUNT} properties)"
        info "  indexed: $(echo ${FT_PROPS} | tr ' ' ',' | sed 's/,/, /g')"
        # An empty property list means the query failed, not that the index
        # covers nothing. Comparing against it would report every populated
        # property as unindexed and advise a config edit that would not help,
        # so say what actually went wrong and stop there.
        if [[ "${FT_PROP_COUNT}" -eq 0 ]]; then
            bad "could not read the FULLTEXT index's property list"
        else
            # Populated but unindexed: what the fast query would miss.
            FT_MISSING=""
            for _pair in ${PROP_POP_PAIRS}; do
                _p="${_pair%%=*}"; _pct="${_pair##*=}"
                grep -qx -- "${_p}" <<<"${FT_PROPS}" || FT_MISSING="${FT_MISSING}${FT_MISSING:+, }${_p} (${_pct}%)"
            done

            # Indexed but empty: harmless, but it means a slot is doing nothing.
            FT_WASTED=""
            while IFS= read -r _p; do
                [[ -z "${_p}" ]] && continue
                case " ${PROP_POP_PAIRS}" in *" ${_p}="*) ;; *) FT_WASTED="${FT_WASTED}${FT_WASTED:+, }${_p}";; esac
            done <<< "${FT_PROPS}"

            if [[ -z "${FT_MISSING}" ]]; then
                ok "every populated search property is in the FULLTEXT index"
            else
                warn "populated search properties missing from the FULLTEXT index: ${FT_MISSING}"
                info "  the fast search query cannot match on these, so it returns fewer rows"
                info "  this is a config choice, not a broken snapshot: the default indexes"
                info "  type/instance/synonyms, and a dataset that annotates more should list"
                info "  them under 'find-neurons-fulltext-index-properties' in its config"
            fi
            [[ -n "${FT_WASTED}" ]] && info "  indexed but null throughout, so contributing nothing: ${FT_WASTED}"
        fi
    fi

    # Built per term, so a sweep can vary the term without re-booting.
    build_query() {
        local q="$1"
        cat <<QRY
WITH toLower('${q}') as q, ${SAMPLE_BODY} as user_body, '(' + toLower('${q}') as parenQ
MATCH (n:Neuron)
WHERE n.bodyId = user_body
   OR any(prop IN [
       n.type, n.instance, n.hemibrainType, n.flywireType,
       n.systematicType, n.itoleeHl, n.trumanHl, n.synonyms,
       n.class, n.entryNerve, n.exitNerve
   ] WHERE toLower(prop) CONTAINS q)
WITH n, q, parenQ, user_body,
     [toLower(n.type), toLower(n.instance), toLower(n.hemibrainType),
      toLower(n.flywireType), toLower(n.systematicType), toLower(n.itoleeHl),
      toLower(n.trumanHl), toLower(n.synonyms), toLower(n.class),
      toLower(n.entryNerve), toLower(n.exitNerve)] as props
WITH n, q, parenQ, props, user_body,
     CASE
         WHEN n.bodyId = user_body AND user_body <> 0 THEN 0
         WHEN any(p IN props WHERE p = q) THEN 1
         WHEN any(p IN props WHERE p STARTS WITH q) THEN 2
         WHEN any(p IN props WHERE p STARTS WITH parenQ) THEN 3
         WHEN any(p IN props WHERE p CONTAINS q) THEN 4
         ELSE 5
     END as priority,
     CASE
         WHEN toLower(n.type) STARTS WITH q THEN 0
         WHEN toLower(n.type) CONTAINS q THEN 1
         ELSE 2
     END as type_priority
RETURN
    toString(n.bodyId) as bodyId, n.type as type, n.instance as instance,
    n.hemibrainType as hemibrainType, n.flywireType as flywireType,
    n.systematicType as systematicType, n.itoleeHl as itoLeeHl,
    n.trumanHl as trumanHl, n.synonyms as synonyms, n.class as class,
    n.entryNerve as entryNerve, n.exitNerve as exitNerve,
    priority, type_priority
ORDER BY priority, type_priority, n.type, n.instance
QRY
    }

    # neuPrintExplorer's "fast" variant of the same search. Instead of scanning
    # the label it queries the fulltext index, then computes the identical
    # priority ordering. Transcribed from buildFastQuery, including its inlined
    # '(' + q where the slow query uses a parenQ variable, and its lack of a
    # LIMIT.
    #
    # ONE DELIBERATE DEVIATION from the source. buildFastQuery as written does
    # not compile on neo4j 5.x or later (verified on 5.26.30 and 2026.07.1):
    #
    #   WITH textMatches + collect(b) as allMatches, q, user_body
    #
    #   42I18: reference to non-grouping sub-expression. The expression
    #   contains a non-grouping sub-expression `textMatches`. In an
    #   aggregating context only grouping sub-expressions and constants are
    #   allowed.
    #
    # collect(b) makes that WITH aggregating, so its grouping keys are q and
    # user_body; textMatches then appears inside the aggregating expression
    # without being one. Split into two clauses below, so textMatches is a
    # grouping key of the aggregating WITH and the concatenation happens in a
    # separate non-aggregating one. Semantically identical, and the only change.
    #
    # The real fix belongs upstream, in neuPrintExplorer at
    # src/js/plugins/query/shared/NeuronInputField.jsx:41. Until it lands,
    # this measures the fast path rather than only reporting that it errors --
    # so a timing recorded here does NOT reflect what the frontend currently
    # runs, because the frontend's version does not run at all.
    build_fast_query() {
        local q="$1"
        cat <<QRY
WITH toLower('${q}') as q, ${SAMPLE_BODY} as user_body

// Full-text search wrapped in subquery to preserve pipeline when no results
CALL {
  WITH q
  CALL db.index.fulltext.queryNodes('find_neurons_fulltext_properties_index', '*' + q + '*')
  YIELD node as n
  RETURN collect(n) as textMatches
}

// Add bodyId match if specified
OPTIONAL MATCH (b:Neuron) WHERE user_body <> 0 AND b.bodyId = user_body
WITH textMatches, q, user_body, collect(b) as bodyMatches
WITH textMatches + bodyMatches as allMatches, q, user_body
UNWIND allMatches as n

WITH DISTINCT n, q, user_body,
     [toLower(n.type), toLower(n.instance), toLower(n.hemibrainType),
      toLower(n.flywireType), toLower(n.systematicType), toLower(n.itoleeHl),
      toLower(n.trumanHl), toLower(n.synonyms), toLower(n.class),
      toLower(n.entryNerve), toLower(n.exitNerve)] as props
WITH n, q, props, user_body,
     CASE
         WHEN n.bodyId = user_body AND user_body <> 0 THEN 0
         WHEN any(p IN props WHERE p = q) THEN 1
         WHEN any(p IN props WHERE p STARTS WITH q) THEN 2
         WHEN any(p IN props WHERE p STARTS WITH '(' + q) THEN 3
         WHEN any(p IN props WHERE p CONTAINS q) THEN 4
         ELSE 5
     END as priority,
     CASE
         WHEN toLower(n.type) STARTS WITH q THEN 0
         WHEN toLower(n.type) CONTAINS q THEN 1
         ELSE 2
     END as type_priority
RETURN
    toString(n.bodyId) as bodyId, n.type as type, n.instance as instance,
    n.hemibrainType as hemibrainType, n.flywireType as flywireType,
    n.systematicType as systematicType, n.itoleeHl as itoLeeHl,
    n.trumanHl as trumanHl, n.synonyms as synonyms, n.class as class,
    n.entryNerve as entryNerve, n.exitNerve as exitNerve,
    priority, type_priority
ORDER BY priority, type_priority, n.type, n.instance
QRY
    }

    # Per-invocation overhead: JVM startup plus connect, measured once with a
    # query that does no work, then subtracted from every timing below. A
    # single cypher-shell invocation spends 1-2s here, which would otherwise
    # swamp the query itself.
    T0=$(now_ms); ${CS} -d "${NEO4J_DB}" --format plain "RETURN 1;" > /dev/null 2>&1; T1=$(now_ms)
    OVERHEAD_MS=$(( T1 - T0 ))
    info "per-invocation overhead (JVM startup + connect): ${OVERHEAD_MS} ms"

    QUERY_FAILED=0
    SLOWEST_MS=0
    SLOWEST_TERM=""

    # The query runs to ~35 lines, and this suite is otherwise one line per
    # check, so it is not printed on every run. It is printed when something
    # went wrong -- which is when you want to paste it into cypher-shell --
    # or on request via SHOW_QUERY=1. Printed at most once, since a sweep
    # would otherwise repeat it per term.
    SHOWN=0
    show_query() {
        echo "          ----- Cypher, term '$1' -----"
        build_query "$1" | sed 's/^/          /'
        echo "          ----- end -----"
    }

    for TERM in "${TERMS[@]}"; do
        SLOW_QUERY=$(build_query "${TERM}")

        # The first run doubles as the smoke test -- its exit status says
        # whether the query executes, so there is no need to run it again just
        # to find out. It also pays the page-cache misses; the second run is
        # the number worth comparing between runs. Neither holds the result
        # set in a variable, since a short term can match a large fraction of
        # the label. Here stdout is discarded and only stderr kept, which is
        # where an error would appear ('2>&1 >/dev/null' -- order matters:
        # stderr to the pipe, then stdout away).
        T0=$(now_ms)
        COLD_OUT=$(${CS} -d "${NEO4J_DB}" --format plain "${SLOW_QUERY}" 2>&1 >/dev/null)
        COLD_RC=$?
        T1=$(now_ms)
        COLD_MS=$(( T1 - T0 - OVERHEAD_MS )); (( COLD_MS < 0 )) && COLD_MS=0

        if [[ "${COLD_RC}" -ne 0 ]]; then
            bad "search query failed to execute for term '${TERM}'"
            grep -viE '^[[:space:]]*$' <<<"${COLD_OUT}" | tail -5 | sed 's/^/          /'
            if [[ "${SHOWN}" -eq 0 ]]; then show_query "${TERM}"; SHOWN=1; fi
            QUERY_FAILED=1
            continue
        fi

        # Rows counted as they stream past rather than buffered. The timing
        # still covers fetching the whole result set, which is the cost a user
        # actually waits on. --format plain emits a header plus one row each.
        T0=$(now_ms)
        ROWS=$(${CS} -d "${NEO4J_DB}" --format plain "${SLOW_QUERY}" 2>/dev/null | grep -c .)
        T1=$(now_ms)
        WARM_MS=$(( T1 - T0 - OVERHEAD_MS )); (( WARM_MS < 0 )) && WARM_MS=0
        (( ROWS > 0 )) && ROWS=$(( ROWS - 1 ))

        printf "  ....  term %-10s slow: rows %8s / %-10s cold %7s ms   warm %7s ms\n" \
            "'${TERM}'" "${ROWS}" "${NEURON_TOTAL}" "${COLD_MS}" "${WARM_MS}"

        # The fast variant, same term and bodyId, so the two are comparable.
        if [[ "${FT_OK}" -eq 1 ]]; then
            FAST_QUERY=$(build_fast_query "${TERM}")
            T0=$(now_ms)
            FAST_OUT=$(${CS} -d "${NEO4J_DB}" --format plain "${FAST_QUERY}" 2>&1 >/dev/null)
            FAST_RC=$?
            T1=$(now_ms)
            FAST_COLD=$(( T1 - T0 - OVERHEAD_MS )); (( FAST_COLD < 0 )) && FAST_COLD=0

            if [[ "${FAST_RC}" -ne 0 ]]; then
                bad "the fast search query failed to execute for term '${TERM}'"
                grep -viE '^[[:space:]]*$' <<<"${FAST_OUT}" | tail -5 | sed 's/^/          /'
                QUERY_FAILED=1
            else
                T0=$(now_ms)
                FAST_ROWS=$(${CS} -d "${NEO4J_DB}" --format plain "${FAST_QUERY}" 2>/dev/null | grep -c .)
                T1=$(now_ms)
                FAST_WARM=$(( T1 - T0 - OVERHEAD_MS )); (( FAST_WARM < 0 )) && FAST_WARM=0
                (( FAST_ROWS > 0 )) && FAST_ROWS=$(( FAST_ROWS - 1 ))

                printf "  ....  %-15s fast: rows %8s / %-10s cold %7s ms   warm %7s ms\n" \
                    "" "${FAST_ROWS}" "${NEURON_TOTAL}" "${FAST_COLD}" "${FAST_WARM}"

                # Row equality is the empirical form of the index-coverage
                # check above. If that already reported missing properties this
                # difference is its predicted consequence, so report rather
                # than fail twice for one cause. With full coverage a
                # difference is a genuine surprise and does fail.
                if [[ -n "${FT_MISSING:-}" ]]; then
                    info "  rows differ by $(( ROWS - FAST_ROWS )); expected, given the unindexed properties above"
                else
                    expect_eq "fast query returns the same rows as the slow query for '${TERM}'" \
                        "${FAST_ROWS}" "${ROWS}"
                fi
            fi
        fi

        # First successful term always takes the slot, so the slowest term is
        # reported even when every timing clamps to zero.
        if [[ -z "${SLOWEST_TERM}" ]] || (( WARM_MS > SLOWEST_MS )); then
            SLOWEST_MS="${WARM_MS}"
            SLOWEST_TERM="${TERM}"
        fi
    done

    if [[ "${QUERY_FAILED}" -eq 0 ]]; then
        ok "the neuPrintExplorer search query executes (${#TERMS[@]} term(s))"
    fi

    if [[ -z "${SLOWEST_TERM}" ]]; then
        : # every term failed; already reported above
    elif [[ -n "${MAX_QUERY_MS:-}" ]]; then
        # Milliseconds, not seconds: the whole plausible range on a
        # snapshot-sized dataset sits under one second, so an integer-second
        # threshold cannot express anything useful.
        if [[ "${SLOWEST_MS}" -le "${MAX_QUERY_MS}" ]]; then
            ok "slowest term '${SLOWEST_TERM}' within ${MAX_QUERY_MS} ms (${SLOWEST_MS} ms)"
        else
            bad "term '${SLOWEST_TERM}' took ${SLOWEST_MS} ms, over the ${MAX_QUERY_MS} ms threshold"
            if [[ "${SHOWN}" -eq 0 ]]; then show_query "${SLOWEST_TERM}"; SHOWN=1; fi
        fi
    else
        info "slowest: ${SLOWEST_MS} ms (term '${SLOWEST_TERM}'); set MAX_QUERY_MS to assert"
    fi

    if [[ -n "${SHOW_QUERY:-}" && "${SHOWN}" -eq 0 && -n "${SLOWEST_TERM}" ]]; then
        show_query "${SLOWEST_TERM}"
    fi
fi

echo
echo "=============================================================="
echo " Server configuration"
echo "=============================================================="

expect_eq "'${NEO4J_DB}' database is online" \
    "$(q "SHOW DATABASES YIELD name, currentStatus WHERE name = '${NEO4J_DB}' RETURN currentStatus;")" "online"

expect_eq "'${NEO4J_DB}' database is the default" \
    "$(q "SHOW DATABASES YIELD name, default WHERE default = true RETURN name;")" "${NEO4J_DB}"

# Cypher was decoupled from the server in neo4j 2025.06, so this setting does
# not exist on older servers. Absent setting => report it, don't fail: this
# suite is meant to be usable against a pre-upgrade database too.
CYPHER_LANG=$(q "SHOW SETTINGS YIELD name, value WHERE name = 'db.query.default_language' RETURN value;")
if [[ -z "${CYPHER_LANG}" ]]; then
    info "db.query.default_language not present (server predates neo4j 2025.06)"
else
    expect_eq "Cypher default language pinned" "${CYPHER_LANG}" "CYPHER_5"
fi

# dbms.components() can return more than one row; take only the first.
info "neo4j server version: $(q "CALL dbms.components() YIELD name, versions WHERE name = 'Neo4j Kernel' RETURN versions[0];" | head -1)"

# The store format is what makes this upgrade one-way: neo4j has no downgrade
# path, so a store written by a newer server cannot be read by an older one.
# Informational, and tolerant of the column being absent on older servers --
# there is nothing to assert it against.
STORE_FMT=$(q "SHOW DATABASES YIELD name, store WHERE name = '${NEO4J_DB}' RETURN store;" | head -1)
info "store format: ${STORE_FMT:-unknown (server does not report it)}"

# The conf persisted beside the database, which is what inspect- and
# check-neuprint-snapshot read later. The ingest rewrites the memory settings
# in *both* its own copy and this one, precisely so the two cannot disagree --
# if only its own copy were rewritten, the conf shipped with the database would
# still claim 31G/150G and would fail to start on anything smaller than a
# cluster node. Nothing verified that rewrite until now.
#
# Read from /conf, the bind-mounted snapshot copy, not from ${NEO4J_HOME}/conf,
# which this script's own startup may have rewritten.
if [[ -r /conf/neo4j.conf ]]; then
    CONF_HEAP=$(grep -oE '^server\.memory\.heap\.max_size=.*' /conf/neo4j.conf | head -1 | cut -d= -f2)
    CONF_PC=$(grep -oE '^server\.memory\.pagecache\.size=.*' /conf/neo4j.conf | head -1 | cut -d= -f2)
    CONF_LANG=$(grep -oE '^db\.query\.default_language=.*' /conf/neo4j.conf | head -1 | cut -d= -f2)

    # A 4.4-era conf spells these dbms.memory.* and has no language setting at
    # all, since db.query.default_language only exists from 2025.06. Asserting
    # the CalVer names against such a conf reports two failures that say
    # nothing about the snapshot -- which is what happened when this was first
    # pointed at a nightly-built yakuba database. Detect the era and check the
    # names that era actually uses.
    CONF_HEAP_LEGACY=$(grep -oE '^dbms\.memory\.heap\.max_size=.*' /conf/neo4j.conf | head -1 | cut -d= -f2)
    CONF_PC_LEGACY=$(grep -oE '^dbms\.memory\.pagecache\.size=.*' /conf/neo4j.conf | head -1 | cut -d= -f2)
    if [[ -z "${CONF_HEAP}${CONF_PC}" && -n "${CONF_HEAP_LEGACY}${CONF_PC_LEGACY}" ]]; then
        CONF_ERA=legacy
        CONF_HEAP="${CONF_HEAP_LEGACY}"
        CONF_PC="${CONF_PC_LEGACY}"
    else
        CONF_ERA=calver
    fi

    info "persisted conf: heap=${CONF_HEAP:-unset} pagecache=${CONF_PC:-unset} cypher=${CONF_LANG:-unset} (${CONF_ERA} key names)"

    # Both must be present and non-empty, or the snapshot is not portable: a
    # missing value means the server falls back to a default that may not fit
    # the machine reading it.
    if [[ -n "${CONF_HEAP}" && -n "${CONF_PC}" ]]; then
        ok "persisted neo4j.conf carries explicit memory sizing"
    else
        bad "persisted neo4j.conf is missing memory sizing (heap='${CONF_HEAP}' pagecache='${CONF_PC}')"
    fi

    # The language pin has to survive into the persisted copy too, otherwise a
    # future server reading this conf could default to CYPHER_25. Only
    # applicable to a conf written for a server that has the setting.
    if [[ "${CONF_ERA}" == "legacy" ]]; then
        info "no Cypher language pin expected: this conf predates neo4j 2025.06"
    else
        expect_eq "persisted neo4j.conf pins the Cypher language" "${CONF_LANG}" "CYPHER_5"
    fi
else
    skip "no readable /conf/neo4j.conf to check"
fi

echo
echo "=============================================================="
echo " Summary"
echo "=============================================================="
echo "  passed: ${PASSES}"
echo "  failed: ${FAILURES}"
if [[ "${WARNINGS}" -gt 0 ]]; then
    echo "  warnings: ${WARNINGS}"
    printf '%s\n' "${WARNING_LINES}"
fi
echo

# The verdict is written to the bind-mounted work dir as well as returned as
# an exit status. apptainer's own exit code can be perturbed by teardown
# problems that have nothing to do with the checks (fuse-overlayfs cleanup
# failures are common on cluster nodes), and this is used as a pipeline gate,
# so the host reads the verdict from here rather than trusting that code.
if [[ "${FAILURES}" -gt 0 ]]; then
    echo 1 > /checks/verdict
    echo "RESULT: FAILED"
    exit 1
fi
echo 0 > /checks/verdict
echo "RESULT: OK"
exit 0
CHECKS

chmod +x "${WORK}/checks.sh"

export APPTAINER_BIND="${NEO4J_DIR}/conf:/conf,${NEO4J_DIR}/data:/data,${NEO4J_DIR}/logs:/logs,${NEO4J_DIR}/plugins:/plugins,${WORK}:/checks"

# Forward the (optional) memory overrides into the container.
for v in HEAP_SIZE MAX_MEMORY; do
    if [[ -n "${!v:-}" ]]; then
        export APPTAINERENV_${v}="${!v}"
    fi
done

# Always forwarded -- the in-container half needs to know which database to
# open, and it has its own matching default if this were ever missing.
export APPTAINERENV_NEO4J_DB="${NEO4J_DB}"

# The index script the ingest ran is the record of which Segment properties
# were meant to be indexed: neuprint.indexes.exclude-roisets can leave whole
# roi-sets out of it. Hand it to the checks, so an ROI that is unindexed on
# purpose is not reported as a missing index. The ingest reads the script from
# the snapshot's neuprint/ directory and leaves a copy in the database's own
# scripts/ directory. A database deployed on its own has neither, and the
# checks say so rather than guess.
INDEX_SCRIPT_SRC=""
for f in "$(dirname "${NEO4J_DIR}")/neuprint/create-indexes.cypher" \
         "${NEO4J_DIR}/scripts/create-indexes.cypher"; do
    if [[ -f "${f}" && -r "${f}" ]]; then
        INDEX_SCRIPT_SRC="${f}"
        cp "${f}" "${WORK}/create-indexes.cypher"
        export APPTAINERENV_INDEX_SCRIPT=/checks/create-indexes.cypher
        break
    fi
done

# Derive expected counts from the exported CSVs. This is the strongest check
# in the suite: it catches rows the importer skipped as bad entries, which the
# import-log reconciliation cannot see. neo4j-admin creates exactly one node
# per row of a --nodes file, so a node file's row count is the expected label
# count (verified exactly against both wasp and yakuba).
#
# On by default. It reads every exported CSV, which is tens of millions of
# lines on a large dataset, so opt out when you want a quick check:
#
#   CHECK_CSV_COUNTS=0 check-neuprint-snapshot <dir>
#
# Skipped automatically, with a notice, if the snapshot's neuprint/ directory
# is not alongside the neo4j/ directory -- e.g. a database deployed on its own.
CHECK_CSV_COUNTS=${CHECK_CSV_COUNTS:-1}
if [[ "${CHECK_CSV_COUNTS}" != "0" ]]; then
    CSV_DIR="$(dirname "${NEO4J_DIR}")/neuprint"
    if [[ ! -d "${CSV_DIR}" ]]; then
        echo "No CSVs at ${CSV_DIR} -- skipping CSV reconciliation" 1>&2
    else
        # Sum (lines - 1) per file to discount each file's header row.
        csv_rows() {
            local total=0 f l
            for f in "$@"; do
                [[ -f "${f}" ]] || continue
                l=$(wc -l < "${f}")
                total=$(( total + l - 1 ))
            done
            echo "${total}"
        }
        echo "Counting CSV rows (reads every exported CSV; CHECK_CSV_COUNTS=0 to skip)..."
        export APPTAINERENV_CSV_SEGMENTS=$(csv_rows "${CSV_DIR}"/Neuprint_Neurons/*.csv)
        export APPTAINERENV_CSV_SYNAPSES=$(csv_rows "${CSV_DIR}"/Neuprint_Synapses/*.csv)
        export APPTAINERENV_CSV_SYNAPSESETS=$(csv_rows "${CSV_DIR}"/Neuprint_SynapseSet.csv)

        # Relationship totals, grouped exactly as the ingest script feeds them
        # to neo4j-admin: several CSVs can share one relationship type, so the
        # grouping below must track --relationships=<TYPE>=<file> there.
        # ConnectsTo comes from two files, Contains from four. csv_rows skips
        # paths that do not exist, so a glob matching nothing contributes 0.
        export APPTAINERENV_CSV_CONNECTSTO=$(csv_rows \
            "${CSV_DIR}"/Neuprint_Neuron_Connections.csv \
            "${CSV_DIR}"/Neuprint_SynapseSet_to_SynapseSet.csv)
        export APPTAINERENV_CSV_SYNAPSESTO=$(csv_rows \
            "${CSV_DIR}"/Neuprint_Synapse_Connections.csv)
        export APPTAINERENV_CSV_CONTAINS=$(csv_rows \
            "${CSV_DIR}"/Neuprint_Neuron_to_SynapseSet.csv \
            "${CSV_DIR}"/Neuprint_SynapseSet_to_Synapses.csv \
            "${CSV_DIR}"/Neuprint_Neuron_to_ElementSet_*.csv \
            "${CSV_DIR}"/Neuprint_ElementSet_to_Element_*.csv)
        export APPTAINERENV_CSV_CLOSETO=$(csv_rows \
            "${CSV_DIR}"/Neuprint_Elements_CloseTo_*.csv)

        # Neuprint_Neuron_Connections on its own, for the feather comparison
        # below. CSV_CONNECTSTO above is the SUM of two files, so it cannot be
        # compared against a single feather table.
        export APPTAINERENV_CSV_NEURON_CONNECTIONS=$(csv_rows \
            "${CSV_DIR}"/Neuprint_Neuron_Connections.csv)

        echo "  segments=${APPTAINERENV_CSV_SEGMENTS} synapses=${APPTAINERENV_CSV_SYNAPSES} synapsesets=${APPTAINERENV_CSV_SYNAPSESETS}"
        echo "  connectsto=${APPTAINERENV_CSV_CONNECTSTO} synapsesto=${APPTAINERENV_CSV_SYNAPSESTO} contains=${APPTAINERENV_CSV_CONTAINS} closeto=${APPTAINERENV_CSV_CLOSETO}"

        # Two tables are written both as feather and as CSV, from the same
        # in-memory DataFrame (segment.py's _export_neuron_csvs writes the
        # feather first, then sorts and batches the rows into CSVs). So their
        # row counts must agree, and comparing them guards that batching --
        # roiset_hash sorting, the batch_size arithmetic and the singleton-batch
        # adjustment -- against dropping or duplicating rows.
        #
        # Note what this does NOT do: both artifacts come from one DataFrame, so
        # an error upstream of it appears identically in both and passes. It is
        # a weaker check than CSV-vs-graph, which spans a different program.
        #
        # Reading feather needs pyarrow, which lives in the host's pixi env,
        # not in the neo4j container -- hence counted here and forwarded in.
        #
        # Say so when it is unavailable. An earlier version swallowed the
        # ImportError and skipped in silence, so the suite quietly reported
        # three checks fewer with no indication why -- which is the failure
        # mode this script exists to prevent.
        if ! python3 -c "import pyarrow" 2>/dev/null; then
            echo "NOTE: pyarrow is not importable by $(command -v python3 || echo python3)," 1>&2
            echo "      so the feather and annotation reconciliations are skipped." 1>&2
            echo "      Invoke via 'pixi run check-neuprint-snapshot ...' to use the" 1>&2
            echo "      environment's python, which has it." 1>&2
            FEATHER_AVAILABLE=0
        else
            FEATHER_AVAILABLE=1
        fi

        feather_rows() {
            python3 -c "
import sys
import pyarrow.feather as f
print(f.read_feather(sys.argv[1]).shape[0])
" "$1" 2>/dev/null
        }

        if [[ "${FEATHER_AVAILABLE}" == "1" ]]; then
        NEURONS_FEATHER="${CSV_DIR}/Neuprint_Neurons.feather"
        CONNS_FEATHER="${CSV_DIR}/Neuprint_Neuron_Connections.feather"
        if [[ -f "${NEURONS_FEATHER}" ]]; then
            export APPTAINERENV_FEATHER_NEURONS=$(feather_rows "${NEURONS_FEATHER}")
        fi
        if [[ -f "${CONNS_FEATHER}" ]]; then
            export APPTAINERENV_FEATHER_CONNECTIONS=$(feather_rows "${CONNS_FEATHER}")
        fi
        if [[ -n "${APPTAINERENV_FEATHER_NEURONS:-}${APPTAINERENV_FEATHER_CONNECTIONS:-}" ]]; then
            echo "  feather rows: neurons=${APPTAINERENV_FEATHER_NEURONS:-n/a} connections=${APPTAINERENV_FEATHER_CONNECTIONS:-n/a}"
        fi

        # The body annotations as fetched from DVID, before they were merged
        # into neuron_df. Dumped as a sorted bodyId/type table so the container
        # can check the graph's type values against their source -- the one
        # transformation in this pipeline that silently produced a wrong answer
        # in practice (a body losing its type between nodes went unnoticed
        # until a user reported a missing search result).
        ANN_FEATHER=$(ls "$(dirname "${NEO4J_DIR}")"/tables/body-annotations-*.feather 2>/dev/null | head -1)
        if [[ -n "${ANN_FEATHER}" && -f "${ANN_FEATHER}" ]]; then
            python3 -c "
import sys
try:
    import pyarrow.feather as f
    t = f.read_feather(sys.argv[1])
    if 'type' not in t.columns:
        raise SystemExit
    t = t[t['type'].notnull()]
    rows = sorted((str(int(b)), str(v)) for b, v in zip(t['body'], t['type']))
    with open(sys.argv[2], 'w') as out:
        for b, v in rows:
            out.write(b + '\t' + v + '\n')
except Exception:
    pass
" "${ANN_FEATHER}" "${WORK}/annotation-types.tsv" 2>/dev/null
            if [[ -s "${WORK}/annotation-types.tsv" ]]; then
                export APPTAINERENV_ANN_TYPES=/checks/annotation-types.tsv
                echo "  annotation types from $(basename "${ANN_FEATHER}"): $(wc -l < "${WORK}/annotation-types.tsv") bodies"
            fi
        fi
        fi
    fi
fi

echo "Checking database in: ${NEO4J_DIR}"
echo "Database:             ${NEO4J_DB}"
echo "Using image:          ${NEO4J_IMAGE}"
echo "Index script:         ${INDEX_SCRIPT_SRC:-none found}"

apptainer exec --writable-tmpfs "${NEO4J_IMAGE}" /checks/checks.sh
APPTAINER_RC=$?

# Prefer the verdict the checks themselves recorded. A missing file means the
# container never got as far as the summary (image pull failed, neo4j never
# started, OOM kill), which is a failure regardless of what apptainer returned.
if [[ -f "${WORK}/verdict" ]]; then
    VERDICT=$(tr -cd '0-9' < "${WORK}/verdict")
    if [[ "${VERDICT}" != "${APPTAINER_RC}" ]]; then
        echo "NOTE: checks reported ${VERDICT}, apptainer exited ${APPTAINER_RC}" \
             "(container teardown noise); using the checks' own verdict."
    fi
    exit "${VERDICT:-1}"
fi

echo "ERROR: the checks did not run to completion (no verdict recorded)."
exit 1
