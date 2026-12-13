# Start a fresh, isolated review queue and Dagster history for this walkthrough.
DAGSTER_HOME="$(mktemp -d)" || return 1
export DAGSTER_HOME
printf 'telemetry:\n  enabled: false\n' > "$DAGSTER_HOME/dagster.yaml"
