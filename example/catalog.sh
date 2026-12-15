# Source this from the repository root before running the Component catalog.
export DAGSTER_HOME="$PWD/example/.state-catalog/home"
export PYTHONPATH="$PWD/src:$PWD/example/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$DAGSTER_HOME"
if [ ! -f "$DAGSTER_HOME/dagster.yaml" ]; then
    printf 'telemetry:\n  enabled: false\n' > "$DAGSTER_HOME/dagster.yaml"
fi
