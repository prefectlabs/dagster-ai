# Source from the repository root to keep the tutorial separate from the account demo.
export TICKET_HOME="$PWD/example/.state-tickets"
export DAGSTER_HOME="$TICKET_HOME/home"
export PYTHONPATH="$PWD/example:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$DAGSTER_HOME"
if [ ! -f "$DAGSTER_HOME/dagster.yaml" ]; then
    printf 'telemetry:\n  enabled: false\n' > "$DAGSTER_HOME/dagster.yaml"
fi
